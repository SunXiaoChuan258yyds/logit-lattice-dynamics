"""Independent native-table aggregation and optional reconstruction from pinned input arrays."""
import argparse
from collections import defaultdict
from decimal import Decimal, localcontext
from fractions import Fraction as F
from gzip import decompress
from hashlib import sha256
from itertools import chain
import json
from math import exp, fsum, isclose, log
from pathlib import Path
from statistics import median
from struct import iter_unpack

HERE = Path(__file__).resolve().parent
JOINT = HERE.parent
TRIAL = JOINT.parent / "block-holdout"
KL, TOP = F("0.0078"), F("0.005")


def read(path):
    return json.loads(path.read_bytes())


def exact(hexadecimal):
    return F(float.fromhex(hexadecimal))


def close(a, b, atol=2e-13):
    assert isclose(a, b, rel_tol=0, abs_tol=atol), (a, b)


def aggregate(rows, result):
    reveal = read(TRIAL / "reveal.json")
    blob = (TRIAL / "native-fields.f64.gz").read_bytes()
    assert sha256(blob).hexdigest() == reveal["gzip_sha256"]
    payload = decompress(blob)
    assert sha256(payload).hexdigest() == reveal["uncompressed_sha256"]
    fields = iter(iter_unpack("<12d", payload))
    observations = defaultdict(list)
    for block, pos, _ in reveal["rows"]:
        i = len(observations[block])
        row = rows[str(block)][i]
        assert pos == row["pos"]
        native = {name: next(fields) for name in reveal["candidates"]}
        assert all(row["matches"][name] == v[5] for name, v in native.items())
        observations[block].append((row, native))
    assert next(fields, None) is None and len(observations) == 16
    all_items = list(chain.from_iterable(observations.values()))
    prices = sorted(exact(r["kappa"]) for r, _ in all_items)
    assert len(prices) == 512 and float(prices[0]) == result["position_floor"]["min"]
    assert float(prices[-1]) == result["position_floor"]["max"] and prices[0] > 0
    close(float(median(prices)), result["position_floor"]["median"])
    release = read(JOINT / "results.json")
    pairs = {item["pair"] for item in release["decisions"]}
    assert len(pairs) == 6
    for key in ("blocks", "pooled"):
        expected = {(b, p) for b in (observations if key == "blocks" else [None]) for p in pairs}
        stats = []
        for item in result[key]:
            b, pair = item.get("block"), item["pair"]
            expected.remove((b, pair))
            sample = all_items if b is None else observations[b]
            n = len(sample)
            a, ref = pair.split("/")
            e = {m: sum(exact(r["scores"][m]) for r, _ in sample) for m in (a, ref)}
            matches = {m: sum(r["matches"][m] for r, _ in sample) for m in (a, ref)}
            # Smallest integer error count which strictly fails the match gate.
            k = next(j for j in range(n+1) if F(n-j, n) < F(matches[ref], n) - TOP)
            floor = (sum(sorted(exact(r["kappa"]) for r, _ in sample)[:k]) - e[ref])/n
            true = sum(F(v[a][0])-F(v[ref][0]) for _, v in sample)/n
            actual = (e[a] - e[ref])/n
            decline = F(matches[ref]-matches[a], n)
            for value, field in [(floor,"floor"), (true,"native_change"), (actual,"mathematical_change"),
                                 (decline,"agreement_loss"), (e[ref]/n,"reference_excess")]:
                assert float(value) == item[field]
            assert k == item["required_mismatches"] and matches == item["matches"] and item["rows"] == n
            assert (floor > KL, floor > actual) == (item["guarantees_at_allowance"], item["guarantees_at_observed_change"])
            assert (true <= KL, true <= KL and decline <= TOP) == (item["native_kl_pass"],item["native_joint_pass"])
            stats.append((floor, actual, true, decline))
        assert not expected
        summary = result["block_summary" if key == "blocks" else "pooled_summary"]
        assert summary["finite_floors"] == summary["total"] == len(stats)
        assert summary["protected_at_allowance"] == sum(f > KL for f, *_ in stats)
        assert summary["protected_at_actual"] == sum(f > a for f, a, _, _ in stats)
        assert summary["native_kl_pass_joint_fail"] == sum(t <= KL and d > TOP for _, _, t, d in stats)
        for field, value in [("min_floor",min(x[0] for x in stats)), ("max_floor",max(x[0] for x in stats)),
                             ("min_distance_to_allowance",min(abs(f-KL) for f, *_ in stats)),
                             ("min_distance_to_observation",min(abs(f-a) for f,a,_,_ in stats)),
                             ("max_absolute_native_change_error",max(abs(a-t) for _,a,t,_ in stats))]:
            close(float(value), summary[field], 2e-16)
        print(key, len(stats), "agreements checked,", summary["native_kl_pass_joint_fail"], "native KL passes lost")


def raw_check(rows, result):
    import numpy as np
    draw = read(TRIAL / "draw.json")
    names = read(TRIAL / "reveal.json")["candidates"]
    positions = {int(b): {r["pos"]: i for i, r in enumerate(v)} for b, v in rows.items()}
    extremes = sorted((exact(r["kappa"]), int(b), r["pos"]) for b, v in rows.items() for r in v)
    full = {draw["blocks"][0], draw["blocks"][-1]}
    chosen = {(b, pos) for b in full for pos in positions[b]} | {item[1:] for item in (extremes[0], extremes[-1])}
    arrays = {}
    for b in {b for b, _ in chosen}:
        for name in names:
            rec = read(TRIAL / "forwards" / f"{name}.json")
            item, = [v for v in rec["arrays"] if v["chunk"] == b]
            assert item["positions"] == list(positions[b]) and item["shape"] == [32,248320]
            path = TRIAL / "raw/candidates" / name / item["file"]
            assert sha256(path.read_bytes()).hexdigest() == item["sha256"]
            arrays[b, name] = np.load(path, allow_pickle=False, mmap_mode="r")
            assert arrays[b, name].dtype == np.dtype("<f4")
    supports, recovered = [], {}
    largest_error = 0.0
    for seg in read(TRIAL / "teacher.json")["captured"]:
        b = seg["chunk"]
        buf = (TRIAL / "raw/teacher" / seg["file"]).read_bytes()
        assert sha256(buf).hexdigest() == seg["sha256"]
        for j, words in enumerate(np.frombuffer(buf, dtype="<u2").reshape(seg["rows"], 248324)):
            pos = seg["start"]+j
            scale, shift = words[:4].view("<f4")
            decoded = words[4:].astype("<f4") * scale + shift
            active = np.flatnonzero(decoded > -16)
            supports.append(len(active))
            if (b,pos) not in chosen:
                continue
            i = positions[b][pos]
            receipt = rows[str(b)][i]
            logs = np.asarray(decoded[active], dtype="float64")
            first, second = sorted(logs, reverse=True)[:2]
            with localcontext() as ctx:
                ctx.prec = 55
                x, y = [Decimal.from_float(u).exp() for u in (first, second)]
                h = (x+y)/2
                kappa = float(x*(x/h).ln()+y*(y/h).ln())
                close(float(x), float.fromhex(receipt["top"][0]))
                close(float(y), float.fromhex(receipt["top"][1]))
            close(kappa, float.fromhex(receipt["kappa"]))
            weight = list(map(exp, logs))
            mass = fsum(weight)
            close(mass, float.fromhex(receipt["mass"]))
            entropy_term = fsum(w*(ell-log(mass)) for w, ell in zip(weight, logs))
            excess = {}
            for name in names:
                z = arrays[b,name][i].astype("float64")
                pivot = float(z.max())
                delta = z - pivot
                log_z = log(fsum(np.exp(delta)))
                value = entropy_term - fsum(w*v for w,v in zip(weight,delta[active])) + mass*log_z
                largest_error = max(largest_error, abs(value-float.fromhex(receipt["scores"][name])))
                close(value, float.fromhex(receipt["scores"][name]))
                assert int(z.argmax() == decoded.argmax()) == receipt["matches"][name]
                excess[name] = value
            recovered[b,pos] = kappa, excess
    assert set(recovered) == chosen and len(supports) == 512
    assert max(supports) <= 248320-2
    for item in result["blocks"]:
        b = item["block"]
        if b in full:
            _, ref = item["pair"].split("/")
            subset = [recovered[b,pos] for pos in positions[b]]
            k = item["required_mismatches"]
            price = fsum(sorted(v[0] for v in subset)[:k])
            baseline = fsum(v[1][ref] for v in subset)
            close((price-baseline)/len(subset), item["floor"])
    print("input blocks", sorted(full), "extrema", extremes[0][1:], extremes[-1][1:],
          "rows rebuilt", len(chosen), "support range", min(supports), max(supports),
          "max row excess difference", largest_error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", action="store_true", help="recompute from the original local FP32 and u16 arrays")
    args = parser.parse_args()
    saved = read(HERE / "rows.json")
    results = read(HERE / "results.json")
    assert sha256((HERE / "rows.json").read_bytes()).hexdigest() == results["source"]
    aggregate(saved["rows"], results)
    if args.raw:
        raw_check(saved["rows"], results)
