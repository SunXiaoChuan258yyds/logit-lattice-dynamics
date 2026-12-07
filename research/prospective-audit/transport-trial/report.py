"""Portable verification of the locked service workload, actual ranges and timings."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import statistics

HERE = Path(__file__).resolve().parent
CELLS = ["slow-shared", "fast-shared", "delayed-shared", "fast-private", "fast-warm"]
ARMS = ["progressive", "direct", "qeval", "i1"]


def verify(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def median_range(values):
    return dict(median=statistics.median(values), low=min(values), high=max(values))


def check(data, cell, arm, predictions, sizes):
    tasks = data["tasks"]
    verify(set(tasks) == set(predictions), "task set")
    demand = []
    for task, obs in tasks.items():
        family = task.split("/")[0]
        pred = predictions[task]["scopes"]["primary"]
        verify(0 <= obs["start"] <= obs["end"] <= data["seconds"], "time endpoints")
        verify(obs["pick"] == pred["qeval"]["pick"], "different release")
        if arm == "i1":
            verify("-i1-" in obs["pick"] and obs["candidate_bytes"] == 0, "metadata control")
            continue
        verify(obs["candidate_bytes"] == pred["candidate_bytes"] and obs["candidate_sha256"] == pred["candidate_sha256"], "candidate")
        verify(obs["qeval_means"] == pred["qeval"]["means"], "qeval replay")
        key = family + "/qeval"
        demand.append((key, 0, sizes[key]))
        if arm == "qeval":
            continue
        if arm == "direct":
            cert = pred["direct"]
            key = family + "/native"
            demand.append((key, 0, sizes[key]))
            depth = 16
        else:
            outcome = pred["dual"]
            depth = outcome["first_bits"]
            prior = 0
            for bits in (4, 6, 8, 12, 16):
                upper = outcome["stages"][str(bits)]["bytes"]
                demand.append((family + "/prefix", prior, upper))
                prior = upper
                if bits == depth:
                    break
            cert = outcome["stages"][str(depth)]
        verify(obs["bits"] == depth and obs["interval"] == cert["interval"] and
               obs["pick"] == cert["pick"] and obs["adequate"] == cert["adequate"], "certificate")
    physical = [] if cell == "fast-warm" else (demand if cell == "fast-private" else set(demand))
    logs = data["requests"]
    verify(Counter((x["key"], x["lo"], x["hi"]) for x in logs) == Counter(physical), "range multiset")
    verify(sum(hi-lo for key, lo, hi in physical) == data["body_bytes"], "response body total")
    verify(all(x["start"] >= 0 and x["end"] >= x["start"] for x in logs), "HTTP trace")
    verify(data["reused"] == len(demand)-len(physical) and 0 <= data["inflight"] <= data["reused"], "cache counters")
    return len(logs)


def assemble(raw):
    meta = read(raw / "machine.json")
    forecasts = read(HERE.parent / "external-tasks" / "predictions.json")["tasks"]
    rows = [json.loads(line) for line in (raw / "observations.jsonl").read_bytes().splitlines()]
    rng = random.Random(20261207)
    plan = []
    for block in range(1, 8):
        order = CELLS.copy()
        rng.shuffle(order)
        families = ["danube", "olmo"]
        rng.shuffle(families)
        for cell in order:
            methods = ARMS.copy()
            rng.shuffle(methods)
            for slot, arm in enumerate(["probe", *methods]):
                plan.append((block, cell, arm, slot, families.copy()))
    verify([(r["block"], r["cell"], r["arm"], r["slot"], r["families"]) for r in rows] == plan, "registered run order")
    results = {}
    for cell in CELLS:
        values = {arm: [] for arm in ARMS}
        traffic = {arm: [] for arm in ARMS}
        gets = {arm: [] for arm in ARMS}
        cal_rate, cal_rtt, flags = [], [], 0
        for row in (r for r in rows if r["cell"] == cell):
            arm, data = row["arm"], row["data"]
            if arm == "probe":
                elapsed = data["bulk_seconds"] - data["small_seconds"]
                rate = (4194304-1) / elapsed if elapsed > 0 else None
                verify(data["effective_Bps"] == rate, "calibration")
                configured = 2_000_000 if cell == "slow-shared" else 20_000_000
                verify(data["flagged"] == (rate is None or abs(rate/configured-1) > .25), "calibration flag")
                if rate is not None:
                    cal_rate.append(rate / 1e6)
                flags += data["flagged"]
                cal_rtt.append(data["small_seconds"] * 1000)
                continue
            gets[arm].append(check(data, cell, arm, forecasts, meta["object_bytes"]))
            values[arm].append(data["seconds"])
            traffic[arm].append(data["body_bytes"])
        diffs = [p-d for p, d in zip(values["progressive"], values["direct"])]
        ratios = [p/d for p, d in zip(values["progressive"], values["direct"])]
        results[cell] = dict(differences_seconds=diffs, difference=median_range(diffs), ratio=median_range(ratios),
                             wall_seconds={a: median_range(v) for a,v in values.items()},
                             response_body_bytes={a: sorted(set(v)) for a,v in traffic.items()},
                             get_counts={a: sorted(set(v)) for a,v in gets.items()},
                             calibration=dict(effective_MBps=median_range(cal_rate) if cal_rate else None,
                                              small_ms=median_range(cal_rtt), flagged=flags))
    return dict(blocks=7, timed_batches=140, loopback_calibrations=35, registration=meta["registration"], cells=results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw", type=Path)
    ap.add_argument("--save", type=Path)
    args = ap.parse_args()
    summary = json.dumps(assemble(args.raw), indent=2, allow_nan=False) + "\n"
    if args.save:
        args.save.write_text(summary, encoding="utf8")
    else:
        print(summary, end="")
