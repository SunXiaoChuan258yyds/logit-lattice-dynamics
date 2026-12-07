"""Post-reveal KL chain rule on the purchased qeval IDs. Run with the qeval environment."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from common import BASE, HERE, WORK, frames, read, save, sha
from released_readers import qeval


PREDICTIONS_SHA256 = "eef040ae8318fca9187ecc7dbd78e9ce2c9f2216b24b3d3e93072561f038c9f9"
RECORD = np.dtype([("ids", "<i8", (128,)), ("head", "<f4", (128,)), ("tail", "<f4")])


def signed_parts(teacher, candidates, ids):
    logs = []
    for row in (teacher, *candidates):
        shift = row.astype(np.float64) - float(np.max(row))
        logs.append(shift - math.log(np.sum(np.exp(shift))))
    lp, li, ls = logs
    p = np.exp(lp)
    keep = np.ones(p.size, dtype=bool)
    if len(set(ids)) != 128 or min(ids) < 0 or max(ids) >= p.size:
        raise ValueError("Invalid purchased token IDs")
    keep[ids] = False
    tail = p[keep]
    mass = float(np.sum(tail))
    log_p_mass, log_i_mass, log_s_mass = [math.log(np.sum(np.exp(x[keep]))) for x in logs]
    coarse = np.sum(p[ids] * (ls[ids] - li[ids])) + mass * (log_s_mass - log_i_mass)
    cond = [(lp[keep] - log_p_mass) - (lq[keep] - log_q_mass)
            for lq, log_q_mass in ((li, log_i_mass), (ls, log_s_mass))]
    tail_diff = np.sum(tail * cond[0]) - np.sum(tail * cond[1])
    dense = np.sum(p * (lp - li)) - np.sum(p * (lp - ls))
    return float(coarse), float(tail_diff), float(dense)


def replay_qeval(record, candidates, torch, api):
    inputs = [torch.from_numpy(np.array(record[k], copy=True)).unsqueeze(0) for k in RECORD.names]
    cached = api["CachedPosition"](*inputs)
    return [float(api["topk_kl"](cached, torch.from_numpy(z.copy()).unsqueeze(0).log_softmax(-1))[0].item())
            for z in candidates]


def crossing(q, c, d):
    return [name for name, x, y in (("qeval_to_dense", q, d), ("coarse_to_dense", c, d),
                                    ("qeval_to_coarse", q, c)) if x * y < 0]


def main(work, source):
    if sha(HERE / "predictions.json") != PREDICTIONS_SHA256:
        raise ValueError("A different prediction lock was supplied")
    pred, results = [read(HERE / name) for name in ("predictions.json", "results.json")]
    assert results["predictions_sha256"] == PREDICTIONS_SHA256
    index = read(HERE / "raw-index.json")["files"]

    def bound_bytes(path):
        payload = (work / path).read_bytes()
        entry = index[str(path).replace("\\", "/")]
        assert len(payload) == entry["bytes"] and hashlib.sha256(payload).hexdigest() == entry["sha256"]
        return payload

    cap = json.loads(bound_bytes("capture.json"))["models"]
    docs = read(HERE / "inputs.json")["dataset"]["documents"]
    torch, api = qeval(source)
    output = {}
    oscillations = []
    maximum = dict(chain_row=0., qeval_plus_corrections_row=0., dense_reveal_row=0.,
                   qeval_mean_replay=0., absolute_precision_residual_row=0., absolute_precision_residual_scope=0.)
    checks = 0
    for task, group in pred["tasks"].items():
        assert group["status"] == "ok"
        family = task.split("/")[0]
        scopes = {}
        primary_rows = []
        row_flips = []
        for scope, begin, end in frames():
            sealed = group["scopes"][scope]
            truth = results["tasks"][task]["scopes"][scope]["truth"]
            names = sealed["names"]
            assert "-i1-" in names[0] and "-static-" in names[1]
            packet = np.frombuffer(bound_bytes(f"{family}/packets/{scope}/qeval.bin"), dtype=RECORD)
            teacher = np.load(io.BytesIO(bound_bytes(f"{family}/escrow/{scope}.npy")), allow_pickle=False)
            n = end-begin
            assert len(packet) == n and teacher.shape == (n, sealed["v"])
            rows = []
            for j, (record, z) in enumerate(zip(packet, teacher)):
                i = begin+j
                item = docs[i]["index"]
                cand = []
                for name in names:
                    physical = cap[name]["alias_of"] or name
                    data = bound_bytes(f"{family}/capture/{physical}/{item}.npy")
                    cand.append(np.load(io.BytesIO(data), allow_pickle=False)[0])
                assert all(u.shape == z.shape and u.dtype.str == "<f4" for u in [z, *cand])
                qi, qs = replay_qeval(record, cand, torch, api)
                q = qi-qs
                coarse, tail, dense = signed_parts(z, cand, record["ids"])
                precision = coarse-q
                row = (qi, qs, coarse, tail, precision, dense)
                rows.append(row)
                if scope == "primary":
                    primary_rows.append(row)
                    # Candidate softmax normalizers subtract a constant on the vocabulary.
                    oscillations.append(float(np.ptp(np.subtract(cand[0], cand[1], dtype=np.float64))))
                    if flips := crossing(q, coarse, dense):
                        row_flips.append(dict(index=item, position=i+1, sign_changes=flips,
                                              qeval=q, coarse=coarse, weighted_tail=tail, dense=dense))
                else:
                    assert row == primary_rows[i], "A secondary row differs from its primary counterpart"
                ref = truth["row_kl"][names[0]][j] - truth["row_kl"][names[1]][j]
                maximum["chain_row"] = max(maximum["chain_row"], abs(dense-math.fsum((coarse, tail))))
                maximum["qeval_plus_corrections_row"] = max(maximum["qeval_plus_corrections_row"],
                                                            abs(dense-math.fsum((q, precision, tail))))
                maximum["dense_reveal_row"] = max(maximum["dense_reveal_row"], abs(dense-ref))
                maximum["absolute_precision_residual_row"] = max(maximum["absolute_precision_residual_row"], abs(precision))
                checks += 1
            qi, qs, c, t, e, d = [math.fsum(values)/n for values in zip(*rows)]
            q = qi-qs
            published = sealed["qeval"]["means"]
            for value, name in zip((qi, qs), names):
                maximum["qeval_mean_replay"] = max(maximum["qeval_mean_replay"], abs(value-published[name]))
                assert value == published[name], "qeval replay differs from numerical lock"
            maximum["absolute_precision_residual_scope"] = max(maximum["absolute_precision_residual_scope"], abs(e))
            i1_regret = max(0., d)
            assert abs(i1_regret-truth["regrets"][names[0]]) < 1e-12
            scopes[scope] = dict(n=n, actual_qeval_means=published, actual_qeval_pick=sealed["qeval"]["pick"],
                                 qeval=q, coarse=c, weighted_tail=t, precision_residual=e, dense=d,
                                 constant_i1_pick=names[0], constant_i1_regret=i1_regret,
                                 sign_changes=crossing(q, c, d))
        output[task] = dict(scopes=scopes, unique_primary_row_sign_changes=row_flips)
    assert len(output) == 4 and checks == 768 and len(oscillations) == 384
    pair_oscillation = dict(definition="Vocabulary maximum minus minimum of the i1-minus-static logits, subtracted in float64. This equals the oscillation of the log probability ratio.",
                            rows=len(oscillations), min=min(oscillations), median=float(np.median(oscillations)),
                            max=max(oscillations), greater_than_one=sum(x > 1. for x in oscillations))
    constant_i1 = dict(status="Post-reveal point baseline. The public recipe label alone determines its choice.",
                       teacher_bytes_per_decision=0, candidate_logits_bytes_per_decision=0)
    for label in ("primary", "secondary"):
        cells = [c for item in output.values() for scope,c in item["scopes"].items()
                 if (scope == "primary") == (label == "primary")]
        regrets = [c["constant_i1_regret"] for c in cells]
        constant_i1[label] = dict(decisions=len(cells), strict_wins=sum(c["dense"] < 0 for c in cells),
                                  ties=sum(c["dense"] == 0 for c in cells), max_regret=max(regrets),
                                  mean_regret=math.fsum(regrets)/len(cells))
    assert all(maximum[k] < 1e-12 for k in ("chain_row", "qeval_plus_corrections_row", "dense_reveal_row"))
    return dict(status="Post-reveal diagnostic on preselected scopes", direction="KL(p||i1) minus KL(p||static), in nats",
                identity="dense = exact grouped coarse + teacher-tail-mass weighted conditional gap = actual qeval + precision_residual + weighted_tail",
                precision="Exact grouped coarse minus registered qeval, including packet rounding and the reader's floors and clamps.",
                sign_changes="Signs reverse from exact coarse C to dense when C and weighted_tail T have opposite signs and |T|>|C|. From qeval Q the correction is T+precision_residual. Equality is a tie. Secondary windows partition each primary panel. Row positions are 1-based.",
                unique_pair_rows=384, row_scope_checks=checks, maximum=maximum,
                candidate_log_ratio_oscillation=pair_oscillation, constant_i1=constant_i1,
                predictions_sha256=PREDICTIONS_SHA256, results_sha256=sha(HERE/"results.json"),
                raw_index_sha256=sha(HERE/"raw-index.json"), qeval_source_sha256=sha(source),
                torch_version=str(torch.__version__), torch_threads=torch.get_num_threads(), tasks=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--qeval-source", type=Path, default=BASE/"prospective-corpus/qeval-source.py")
    parser.add_argument("--write", action="store_true", help="Write the post-reveal report. The default checks it.")
    args = parser.parse_args()
    result = main(args.work, args.qeval_source)
    path = HERE/"tail-check.json"
    if args.write:
        save(path, result)
    else:
        assert result == read(path)
    print(json.dumps(result["maximum"]))
    for name, item in result["tasks"].items():
        for scope, row in item["scopes"].items():
            if row["sign_changes"]:
                print(name, scope, row["sign_changes"], row["qeval"], row["weighted_tail"], row["dense"])
