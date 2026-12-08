"""Compare emitted pure files bytewise and bind all nine GGUF loss intervals."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["ATEN_CPU_CAPABILITY"] = "avx2"
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

from native_state import HERE, RAW, STUDY, WORK, agreement, digest_file, read
WITNESS = STUDY / "heldout-layout/real-menu-witness"
sys.path.insert(0, str(WITNESS))
from search import bm, r
from reconstruct import alternative, corpus


def logsoftmax(matrix):
    a = matrix.astype(float)
    a -= a.max(axis=-1, keepdims=True)
    return a - np.log(np.exp(a).sum(axis=-1, keepdims=True))


def run(gated=False):
    matched = read(WITNESS / "verified.json")
    recipes = read(WITNESS / "recipes.json")
    mats, paid = corpus(recipes, WORK)
    reference = np.load(RAW / "native-logits.npy", allow_pickle=False)
    frozen = read(STUDY / "heldout-layout/lfm350-forecast.json")
    meta = read(STUDY / "heldout-layout/lfm350-packets.json")
    objects = STUDY / "heldout-layout/lfm350-objects.json"
    assert digest_file(objects) == frozen["objects_sha256"]
    ids = {}
    candidate_lps = {}
    for name, rec in read(objects)["recipes"].items():
        cap = WORK / (name + "-capture.json")
        assert digest_file(cap) == rec["capture_sha256"]
        data = WORK / (name + ".npy")
        assert digest_file(data) == read(cap)["sha256"] == recipes["source_hashes"][name]
        assert rec["sha256"] == read(cap)["model_sha256"]
        ids[name] = dict(model_sha256=rec["sha256"], logits_sha256=digest_file(data))
        candidate_lps[name] = logsoftmax(np.load(data, allow_pickle=False))
    assert len(ids) == 9
    rt = r.qeval(r.QEV)
    torch = rt[0]
    runtime = meta["torch"]
    assert rt[0].get_num_threads() == 1
    assert runtime["version"] == torch.__version__ and runtime["git"] == torch.version.git_version
    assert runtime["capability"] == torch.backends.cpu.get_cpu_capability() == "AVX2"
    assert digest_file(Path(torch.__file__).parent / "lib/torch_cpu.dll") == runtime["binary"]
    assert digest_file(r.QEV) == runtime["qeval_sha256"]
    source_lp = logsoftmax(reference)
    targets = {name: np.frombuffer(b"".join(alternative(name, recipes["worlds"], mats, paid)), "<f4").reshape(12, -1)
               for name in recipes["worlds"]}
    source_hash = hashlib.sha256(reference[12:].tobytes()).hexdigest()
    assert source_hash == matched["world_sha256"]["source"]
    report = dict(native=read(RAW / "state-receipt.json"), fit=read(RAW / "fit.json"),
                  menus=list(matched["menus"]), candidates=ids, torch=runtime, results={})
    outdir = RAW / "packets"
    outdir.mkdir(exist_ok=True)
    inputs = [("source", "native", reference)]
    types = ("gate-zero", "gate-final") if gated else ("float64", "float32")
    inputs.extend((w, typ, np.load(RAW / (w + "-" + typ + ".npy"), allow_pickle=False))
                  for w in targets for typ in types)
    for name, typ, actual in inputs:
        world = name + "-" + typ
        panel = actual[12:]
        sha = hashlib.sha256(panel.tobytes()).hexdigest()
        rows = agreement(panel, targets[name] if name in targets else reference[12:])
        logp = logsoftmax(actual)
        result = dict(rfc_sha256=sha, versus_target=rows, panels={})
        for panel_name, slc, docs in [("python", slice(0,12), range(6)), ("rfc", slice(12,24), range(6,12))]:
            delta = actual[slc].astype(float) - reference[slc]
            tv = np.abs(np.exp(logp[slc]) - np.exp(source_lp[slc])).sum(axis=1) / 2
            kl = {n:float(np.mean(np.sum(np.exp(logp[slc]) * (logp[slc] - lp[slc]), axis=1)))
                  for n, lp in candidate_lps.items()}
            part = dict(files={}, top1_changed=int((actual[slc].argmax(1) != reference[slc].argmax(1)).sum()),
                rms_logit_change=float(np.sqrt(np.mean(delta**2))),
                original_logit_rms=float(np.sqrt(np.mean(reference[slc].astype(float)**2))),
                max_abs_logit_change=float(np.max(np.abs(delta))), tv_mean=float(tv.mean()), tv_max=float(tv.max()),
                tv_per_row=tv.tolist(), kl_nats_point=kl)
            for i in docs:
                doc = f"doc{i+1:02d}"
                path = outdir / (world + "-" + doc + ".pure")
                written, _ = bm.write_doc(path, "pure", doc, [2*i,2*i+1], 65536, meta["rows_sha256"], actual, None, rt)
                original = WORK / "packets" / (doc + ".pure")
                assert digest_file(original) == meta["files"][doc]["pure"]["sha256"]
                src, produced = original.read_bytes(), path.read_bytes()
                assert len(src) == len(produced) == written["bytes"]
                part["files"][doc] = dict(**written, differing_bytes=sum(a!=b for a,b in zip(src,produced)))
            part["exact_files"] = sum(x["differing_bytes"] == 0 for x in part["files"].values())
            part["menu_winners"] = {menu: min(menu.split("/"),key=kl.get) for menu in matched["menus"]}
            result["panels"][panel_name] = part
        is_exact = sha == matched["world_sha256"][name]
        result["certified_by_row_identity"] = is_exact
        if is_exact:
            assert result["panels"]["rfc"]["exact_files"] == 6
            bounds = matched["intersected_loss_enclosures"][name]
            for n, (lo, hi) in bounds.items():
                assert lo <= result["panels"]["rfc"]["kl_nats_point"][n] <= hi
            result["rfc_certified_kl_intervals"] = bounds
        if gated and name in targets:
            import importlib.util
            spec = importlib.util.spec_from_file_location("real_menu_verifier", WITNESS / "verify.py")
            verifier = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(verifier)
            losses = verifier.losses
            candidates = {n: [np.frombuffer(b, "<f4").astype(float) for b in mats[n]] for n in ids}
            actual_bounds = losses({world: panel.astype(float)}, candidates)[world]
            result["rfc_certified_kl_intervals"] = actual_bounds
            for menu, winner in result["panels"]["rfc"]["menu_winners"].items():
                sep = min(actual_bounds[n][0] - actual_bounds[winner][1] for n in menu.split("/") if n != winner)
                assert sep > 0.0001
        result["rfc_distinct_reversals_from_source"] = sorted({matched["menus"][menu]["worlds"]["source"][0] + " to " + n
            for menu, n in result["panels"]["rfc"]["menu_winners"].items()
            if n != matched["menus"][menu]["worlds"]["source"][0]})
        report["results"][world] = result
        print(world, rows, "RFC, Python identical documents:", *[result["panels"][s]["exact_files"] for s in ("rfc","python")])
    data = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    (RAW / ("gate-audit.json" if gated else "audit.json")).write_bytes(data)
    return data


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gated", action="store_true")
    run(parser.parse_args().gated)
