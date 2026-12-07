"""Check the compact orbit evidence without writing files. Optional raw replays use a temporary directory."""
import argparse
from collections import defaultdict
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path
import tempfile

from replay import HERE, AUDIT, WIDTHS, DIRECTIONS, GAMMA, digest, read, run


def loaded_rows(p):
    out = defaultdict(dict)
    with gzip.open(p, "rt", encoding="ascii") as f:
        for line in f:
            key,w,side,i,header,codes,proposal,lo,hi = json.loads(line)
            assert side in DIRECTIONS and w in WIDTHS and i in range(96)
            assert header in (0,1) and codes in (0,1) and len(bytes.fromhex(proposal)) == 32
            assert i not in out[key,w,side]
            lower, upper = map(float.fromhex,(lo,hi))
            assert math.isfinite(lower) and math.isfinite(upper) and lower <= upper
            out[key,w,side][i] = (header,codes,lower,upper,proposal)
    return out


def check(market):
    folder = HERE/"evidence"
    data = read(folder/(market+".json"))
    rowfile = folder/data["row_record"]
    assert data["protocol_sha256"] == digest(HERE/"PROTOCOL.md")
    assert digest(rowfile) == data["row_record_sha256"]
    rows = loaded_rows(rowfile)
    qp = market == "qwen-stress"
    sealed = AUDIT/market/("predictions/predictions.json" if qp else "predictions.json")
    assert digest(sealed) == data["inputs"]["locked_prediction"]
    baseline = read(sealed)
    if qp:
        path = AUDIT/market/"predictions/maximum-predictions.json"
        assert digest(path) == data["inputs"]["locked_maximum"]
        maximum = read(path)
        assert maximum["base_prediction_sha256"] == digest(sealed)
        outer = {w:maximum["maximum_pair_bounds_by_bits"][str(w)]["physical_pair_intervals"] for w in WIDTHS}
        uncond = {w:baseline["native"][f"prefix-{w}"]["pair_intervals"] for w in WIDTHS}
        assert data["inputs"]["packet_manifest"] == baseline["inputs_sha256"]["native_manifest"]
        assert data["inputs"]["candidate_npy"] == baseline["inputs_sha256"]["candidates"]
    else:
        assert baseline["orientation"] == "layer26 minus layer08"
        outer = {w:{"layer26/layer08":baseline["native"][str(w)]["maximum-conditioned"]["signed_interval"]} for w in WIDTHS}
        uncond = {w:{"layer26/layer08":baseline["native"][str(w)]["prefix"]["signed_interval"]} for w in WIDTHS}
        assert data["inputs"]["packet_manifest"] == baseline["native_manifest_sha256"]
        assert data["inputs"]["candidate_npy"] == baseline["row_sha256"]
    assert set(data["pair_stage_witnesses"]) == set(outer[4])
    source = data["source_teacher_row_sha256"]
    assert len(source) == 96 and all(len(bytes.fromhex(h)) == 32 for h in source)
    accepted = 0
    for pair, stages in data["pair_stage_witnesses"].items():
        assert set(stages) == set(map(str,WIDTHS))
        for w in WIDTHS:
            q = stages[str(w)]
            lo,hi = q["sealed_maximum_conditioned_outer"]
            assert [lo,hi] == outer[w][pair] and q["sealed_original_box_outer"] == uncond[w][pair]
            for side in DIRECTIONS:
                r = rows[pair,w,side]
                assert set(r) == set(range(96))
                item = q[side]
                assert item["header_matches"] == sum(e[0] for e in r.values())
                assert item["high_code_matches"] == sum(e[1] for e in r.values())
                assert item["accepted_rows"] == sum(bool(e[0] and e[1]) for e in r.values())
                assert item["effective_matched_rows"] == item["accepted_rows"]+item["fallback_rows"] == 96
                accepted += item["accepted_rows"]
                avg = [sum(Fraction.from_float(e[j]) for e in r.values())/96 for j in (2,3)]
                a,b = item["interval"]
                assert lo <= a <= avg[0] <= avg[1] <= b <= hi
                assert max(abs(float(avg[0])-a),abs(float(avg[1])-b)) < 1e-12
                for k in ("proposed_teacher_rows_sha256","attained_teacher_rows_sha256"):
                    assert len(bytes.fromhex(item[k])) == 32
                ph = hashlib.sha256(b"".join(bytes.fromhex(r[i][4]) for i in range(96))).hexdigest()
                ah = hashlib.sha256(b"".join(bytes.fromhex(r[i][4] if r[i][0] and r[i][1] else source[i])
                                            for i in range(96))).hexdigest()
                assert ph == item["proposed_ordered_row_hashes_sha256"]
                assert ah == item["attained_ordered_row_hashes_sha256"]
                row_bytes = 8 + data["vocab"] * w // 8
                assert item["proposed_complete_matching_row_bytes"] == item["accepted_rows"] * row_bytes
                assert item["effective_matching_row_bytes"] == 96 * row_bytes
                if item["accepted_rows"] == 96:
                    assert item["proposed_teacher_rows_sha256"] == item["attained_teacher_rows_sha256"]
            mn, mx = q["min"]["interval"][1], q["max"]["interval"][0]
            assert q["strict_order_can_reverse"] == (mn < 0 < mx)
            assert q["both_actions_can_exceed_tolerance"] == (mn < -GAMMA and mx > GAMMA)
            strict = ("negative_guaranteed" if hi < 0 else "positive_guaranteed" if lo > 0
                      else "both_signs_attained" if mn < 0 < mx else "open")
            assert q["strict_observation_status"] == strict
    assert len(rows) == (100 if qp else 10)
    for level in data["budgets"]:
        names = level["feasible"]
        for width, actions in level["actions_by_width"].items():
            assert set(actions) == set(names)
            for a in names:
                lower = upper = original = 0.
                for p, level_data in data["pair_stage_witnesses"].items():
                    left,right = p.split("/")
                    if left not in names or right not in names or a not in (left,right):
                        continue
                    q = level_data[width]
                    l,h = q["sealed_maximum_conditioned_outer"]
                    ol,oh = q["sealed_original_box_outer"]
                    made = q["max"]["interval"][0] if a == left else -q["min"]["interval"][1]
                    lower = max(lower,made)
                    upper = max(upper,h if a==left else -l)
                    original = max(original,oh if a==left else -ol)
                got = actions[a]
                assert lower == got["attained_lower"] <= got["maximum_reader_upper"] == upper
                assert original == got["original_box_upper"]
                status = "guaranteed" if upper <= GAMMA else ("impossible_on_observation" if lower>GAMMA else "open")
                assert got["status"] == status
    print(market,len(rows),"direction/width/pairs;",accepted,"accepted of",len(rows)*96,"same-observation rows")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--market",choices=("both","smol-pair","qwen-stress"),default="both")
    p.add_argument("--work-root",type=Path,help="Optional parent of smol-pair and qwen-stress to regenerate hashes from raw caches")
    args = p.parse_args()
    for m in (("smol-pair","qwen-stress") if args.market == "both" else (args.market,)):
        result = check(m)
        if args.work_root:
            with tempfile.TemporaryDirectory(prefix="orbit-replay-") as tmp:
                run(m,args.work_root/m,Path(tmp))
                assert read(Path(tmp)/(m+".json")) == result
                assert digest(Path(tmp)/result["row_record"]) == result["row_record_sha256"]
