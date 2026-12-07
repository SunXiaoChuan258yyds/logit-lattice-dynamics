"""Lower bounds for deterministic supplementary messages with a later arbitrary KL pair."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
SCALE = 2**40
HEAD = 512
RECORD = struct.Struct("<IQ")
FAMILIES = {"pythia-160m": 50304, "granite-4.0-350m": 100352, "qwen-stress": 248320}


def ceil_div(x, y):
    return -(-x // y)


def ceil_log_ratio(x, y=1):
    """Smallest nonnegative integer n with 2**n * y >= x."""
    return (ceil_div(x, y) - 1).bit_length()


def lower_bits(vocab, ticks_sum, last_tick, randomized):
    """Conservative integer evaluation, gamma=1/10000, B=1, exact head known for free."""
    k = vocab - HEAD
    # Each recorded tick is floor(2**40 * p_i). More precise observables can be granted.
    mass_lo = max(0, SCALE - ticks_sum - HEAD)
    mass_hi = SCALE - ticks_sum
    factor = 4 if randomized else 2
    if last_tick <= 0 or 10000 * mass_lo <= factor * SCALE:
        return 0, 0
    r_hi = ceil_div(mass_hi, last_tick)
    if 2*r_hi > k:
        return 0, 0
    first = ceil_log_ratio(k - 2*r_hi + 2)
    s = k//2
    t = (factor * s * SCALE) // (10000 * mass_lo)
    # The central binomial coefficient is at least 2**k/(k+1).
    # For t <= s/2 the shell ball has at most (t+1) C(s,t) C(k-s,t) members.
    # Use C(n,t) <= (3n/t)**t and round its logarithm upwards with integers.
    if 2*t > s:
        return first, first
    sphere_cost = ceil_log_ratio(t+1)
    if t:
        sphere_cost += t * (ceil_log_ratio(3*s,t) + ceil_log_ratio(3*(k-s),t))
    return first, max(first, k-ceil_log_ratio(k+1)-sphere_cost)


def rows_from_packet(path):
    data = path.read_bytes()
    assert len(data) % (HEAD * RECORD.size) == 0
    result = []
    for row in struct.iter_unpack(f"<{HEAD*RECORD.size}s", data):
        pairs = list(RECORD.iter_unpack(row[0]))
        ticks = [t for _, t in pairs]
        assert len({i for i,_ in pairs}) == HEAD and ticks == sorted(ticks, reverse=True)
        result.append([sum(ticks), ticks[-1]])
    return hashlib.sha256(data).hexdigest(), result


def paper_table(stats):
    result = []
    for family, panel in stats.items():
        for randomized in (False, True):
            rows = [lower_bits(FAMILIES[family], total, last, randomized) for total,last in panel["rows"]]
            ordered = sorted(b for _,b in rows)
            assert ordered
            result.append({"family":family, "randomized":randomized, "rows":len(ordered),
                           "positive_bounds":sum(n>0 for n in ordered),
                           "min_bits":ordered[0], "lower_median_bits":ordered[(len(ordered)-1)//2],
                           "max_bits":ordered[-1], "first_improvement_bit_range":[min(a for a,_ in rows), max(a for a,_ in rows)]})
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root",type=Path,help="Read physical head512.bin files in the release input tree")
    ap.add_argument("--write",type=Path,help="Destination for freshly derived per-row aggregates; requires --raw-root")
    a=ap.parse_args()
    if a.raw_root:
        stats={}
        for family in FAMILIES:
            parent=a.raw_root/"qwen-stress/capture" if family=="qwen-stress" else a.raw_root/"prospective-captures"/family
            digest,rows=rows_from_packet(parent/"head512.bin")
            stats[family]={"packet_sha256":digest,"rows":rows}
        data={"head":HEAD,"ticks_per_unit":SCALE,"gamma":"1/10000","contrast_oscillation":1,
              "stats":stats,"table":paper_table(stats)}
        if a.write:
            a.write.write_bytes((json.dumps(data,indent=2)+"\n").encode())
        else:
            assert data == json.loads((HERE/"row-limits.json").read_bytes())
    else:
        if a.write:
            ap.error("--write requires --raw-root")
        data=json.loads((HERE/"row-limits.json").read_bytes())
        assert data["head"]==HEAD and data["ticks_per_unit"]==SCALE and data["gamma"]=="1/10000"
        assert data["table"]==paper_table(data["stats"])
    study = HERE.parents[1]
    assert list(data["stats"]) == list(FAMILIES) and data["contrast_oscillation"] == 1
    for family, panel in data["stats"].items():
        if family == "qwen-stress":
            sealed = json.loads((study/"qwen-stress/predictions/packet-receipt.json").read_bytes())
            expected, count = sealed["strict_top512_sha256"], 96
        else:
            sealed = json.loads((study/"predictions"/family/"predictions.json").read_bytes())
            expected, count = sealed["input_sha256"]["head512.bin"], 192
        assert panel["packet_sha256"] == expected and len(panel["rows"]) == count
        assert all(0 <= HEAD*last <= total <= SCALE for total,last in panel["rows"])
    for case in data["table"]:
        print(case["family"],"randomized" if case["randomized"] else "deterministic",
              f'{case["positive_bounds"]}/{case["rows"]}',case["min_bits"],case["lower_median_bits"],case["max_bits"])


if __name__=="__main__":
    main()
