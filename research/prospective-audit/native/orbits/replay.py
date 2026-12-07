"""Offline within-prefix permutations of the released binary32 teacher rows."""
import argparse
import gzip
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
NATIVE, AUDIT = HERE.parent, HERE.parents[1]
sys.path[:0] = [str(NATIVE), str(NATIVE / "max_condition")]
from panel_io import WIRE, digest, lower_mean
from panel_reader import prefix_rows
from native_intervals import WIDTHS, encode_source_row
from peak_support import contrast_with_partitions
from market_score import certified_softmax
from verified_storage import pair_sum

GAMMA = 1e-4
DIRECTIONS = ("min", "max")


def read(path):
    return json.loads(path.read_bytes())


def setup(market, folder):
    is_qwen = market == "qwen-stress"
    capture = folder / "capture" if is_qwen else folder
    prediction = AUDIT / market / ("predictions/predictions.json" if is_qwen else "predictions.json")
    pred = read(prediction)
    if is_qwen:
        extra = AUDIT / market / "predictions/maximum-predictions.json"
        peak = read(extra)
        assert peak["base_prediction_sha256"] == digest(prediction)
        expect = pred["inputs_sha256"]["candidates"]
        manifest_sha = pred["inputs_sha256"]["native_manifest"]
        pairs = list(combinations(sorted(expect), 2))
        pairs.remove(("rom","static"))
        pairs.insert(0, ("rom","static"))
        outer = {w:peak["maximum_pair_bounds_by_bits"][str(w)]["physical_pair_intervals"] for w in WIDTHS}
        original = {w:pred["native"][f"prefix-{w}"]["pair_intervals"] for w in WIDTHS}
        budgets = [(r["gguf_budget_bytes"], r["feasible"]) for r in peak["download_thresholds"]]
    else:
        expect = pred["row_sha256"]
        manifest_sha = pred["native_manifest_sha256"]
        pairs = [("layer26","layer08")]
        key = "/".join(pairs[0])
        outer = {w:{key:pred["native"][str(w)]["maximum-conditioned"]["signed_interval"]} for w in WIDTHS}
        original = {w:{key:pred["native"][str(w)]["prefix"]["signed_interval"]} for w in WIDTHS}
        budgets = [(None,list(pairs[0]))]
    packed = folder/"native"
    manifest_path = packed/"packet-manifest.json"
    assert digest(manifest_path) == manifest_sha
    manifest = read(manifest_path)
    cell = manifest["cells"]["simplewiki"]
    assert cell["absolute_rows"] == list(range(96)) and digest(capture/"meta.json") == manifest["meta_sha256"]
    assert digest(capture/"teacher.npy") == manifest["teacher_sha256"]
    zs = np.load(capture/"teacher.npy", mmap_mode="r", allow_pickle=False)
    assert zs.dtype.str == "<f4" and zs.shape == (96,manifest["vocab"])
    arr = {}
    for name, h in expect.items():
        path = capture/(name+".npy")
        assert digest(path) == h
        arr[name] = np.load(path, mmap_mode="r", allow_pickle=False)
        assert arr[name].dtype.str == "<f4" and arr[name].shape == zs.shape
    v = manifest["vocab"]
    path = packed / cell["native_file"]
    assert digest(path) == cell["native_sha256"]
    with path.open("rb") as f:
        assert WIRE.unpack(f.read(WIRE.size)) == (b"R16A",len(zs),v,bytes.fromhex(manifest["meta_sha256"]))
    stride = 8+2*(v+v%2)
    native = np.memmap(path,"u1","r",offset=WIRE.size,shape=(len(zs),stride))
    all_words = native[:,8:8+2*v].view("<u2")
    for i,z in enumerate(zs):
        raw = encode_source_row(z)
        assert raw == native[i].tobytes() and hashlib.sha256(raw).hexdigest() == cell["row_sha256"][i]
    for w in WIDTHS:
        decoded, count = prefix_rows(packed/cell["progressive_file"],cell,v,w,manifest["meta_sha256"])
        for i,(header,codes) in decoded.items():
            assert np.asarray(header,"<f4").tobytes() == native[i,:8].tobytes()
            assert np.array_equal(codes,all_words[i] >> (16-w))
        assert count == cell["prefix_bytes"][str(w)]
    inputs = {"teacher_npy":manifest["teacher_sha256"],"candidate_npy":expect,"meta":manifest["meta_sha256"],
              "packet_manifest":manifest_sha,"native_packet":cell["native_sha256"],"prefixes":cell["prefix_sha256"],
              "locked_prediction":digest(prediction),"locked_maximum":digest(extra) if is_qwen else digest(prediction)}
    return zs, arr, native, all_words, pairs, outer, original, budgets, inputs


def enclosed_projection(weights, relative, ordered_d, offset):
    # There are no clipped exponential terms on these two finite teacher panels.
    # A balanced binary64 reduction traverses at most 24 additions per term.
    mid = pair_sum(weights*ordered_d)
    radius = (2*relative + 2**-44)*(float(np.max(np.abs(ordered_d)))+1)
    lo = math.nextafter(mid-radius, -math.inf)
    hi = math.nextafter(mid+radius, math.inf)
    return (math.nextafter(lo+offset[0], -math.inf), math.nextafter(hi+offset[1], math.inf))


def permute_pair(a, b, zs, za, zb, native, all_words, emit):
    accum = {(w,side):{"rows":[], "proposals":hashlib.sha256(), "selected":hashlib.sha256(),
                        "matched":0,"header_matches":0,"code_matches":0} for w in WIDTHS for side in DIRECTIONS}
    for i, z in enumerate(zs):
        x, y = np.asarray(za[i], dtype=np.float64), np.asarray(zb[i], dtype=np.float64)
        assert np.isfinite(z).all() and float(z.max())-float(z.min()) < 511
        p, rel, _ = certified_softmax(z)
        d, offset = contrast_with_partitions(x,y,certified_softmax(x)[2],certified_softmax(y)[2])
        # Exact error of binary64 y + (-x). It only affects the ordering of tied rounded contrasts.
        bprime = d-y
        rem = (y-(d-bprime))+(-x-bprime)
        exact_diff = not np.any(rem)
        zorder = np.argsort(z, kind="stable")
        sorted_z, sorted_p = z[zorder], p[zorder]
        words = all_words[i]
        assert np.all(words[zorder][1:] >= words[zorder][:-1])
        source_header = native[i,:8].tobytes()
        original_score = enclosed_projection(p,rel,d,offset)
        for w in WIDTHS:
            high = words >> (16-w)
            visible_bytes = high.tobytes()
            for side in DIRECTIONS:
                sign = 1 if side == "max" else -1
                keys = (sign*d,high) if exact_diff else (sign*rem,sign*d,high)
                order = np.lexsort(keys)
                alt = np.empty_like(z)
                alt[order] = sorted_z
                encoded = encode_source_row(alt)
                hdr = encoded[:8] == source_header
                c = np.frombuffer(encoded,"<u2",count=len(z),offset=8)
                codes = (c >> (16-w)).tobytes() == visible_bytes
                ok = hdr and codes
                raw = alt.tobytes()
                actual = raw if ok else z.tobytes()
                score = enclosed_projection(sorted_p,rel,d[order],offset) if ok else original_score
                record = accum[w,side]
                record["proposals"].update(raw)
                record["selected"].update(actual)
                record["header_matches"] += int(hdr)
                record["code_matches"] += int(codes)
                record["matched"] += int(ok)
                record["rows"].append(score)
                # The chosen row is recovered from the proposal or from the original teacher.
                emit([a+"/"+b,w,side,i,int(hdr),int(codes),
                      hashlib.sha256(raw).hexdigest(),score[0].hex(),score[1].hex()])
    stages = {}
    for w in WIDTHS:
        stages[str(w)] = {}
        for side in DIRECTIONS:
            item = accum[w,side]
            stages[str(w)][side] = {"interval":[lower_mean([x[0] for x in item["rows"]], False),
                                                    lower_mean([x[1] for x in item["rows"]], True)],
                                     "proposed_teacher_rows_sha256":item["proposals"].hexdigest(),
                                     "attained_teacher_rows_sha256":item["selected"].hexdigest(),
                                     "header_matches":item["header_matches"],"high_code_matches":item["code_matches"],
                                     "accepted_rows":item["matched"],"fallback_rows":len(zs)-item["matched"],
                                     "effective_matched_rows":len(zs)}
    return stages


def decision(outer, inner):
    if outer <= GAMMA:
        return "guaranteed"
    if inner > GAMMA:
        return "impossible_on_observation"
    return "open"


def summarize(stages, outer, baseline, budgets):
    report = []
    for budget, eligible in budgets:
        rows = {}
        for w in WIDTHS:
            actions = {}
            for a in eligible:
                upper = old_upper = inner = 0.
                for b in eligible:
                    if b == a:
                        continue
                    k = a+"/"+b
                    direct = k in stages
                    if not direct:
                        k = b+"/"+a
                    stage = stages[k][str(w)]
                    lo, hi = outer[w][k]
                    lower, higher = baseline[w][k]
                    inner = max(inner,stage["max"]["interval"][0] if direct else -stage["min"]["interval"][1])
                    upper = max(upper, hi if direct else -lo)
                    old_upper = max(old_upper, higher if direct else -lower)
                actions[a] = {"attained_lower":inner,"maximum_reader_upper":upper,"original_box_upper":old_upper,
                              "status":decision(upper,inner)}
            rows[str(w)] = actions
        report.append({"gguf_budget_bytes":budget,"feasible":eligible,"actions_by_width":rows})
    return report


def commit_rows(report, rowfile, teacher):
    source = [hashlib.sha256(z.tobytes()).hexdigest() for z in teacher]
    report["source_teacher_row_sha256"] = source
    proposed, selected = {}, {}
    with gzip.open(rowfile, "rt", encoding="ascii") as stream:
        for line in stream:
            pair, width, side, i, hdr, codes, sha, _, _ = json.loads(line)
            key = pair, str(width), side
            proposed.setdefault(key, []).append((i, bytes.fromhex(sha)))
            actual = sha if hdr and codes else source[i]
            selected.setdefault(key, []).append((i, bytes.fromhex(actual)))
    for key in proposed:
        pair, width, side = key
        item = report["pair_stage_witnesses"][pair][width][side]
        for label, values in (("proposed", proposed[key]), ("attained", selected[key])):
            assert [i for i,_ in values] == list(range(len(teacher)))
            item[label+"_ordered_row_hashes_sha256"] = hashlib.sha256(b"".join(h for _,h in values)).hexdigest()
        n = item["accepted_rows"]
        bits = int(width)
        # Both held-out vocabularies are aligned to eight; header and code-plane
        # byte counts exclude the shared, unchanged RBP1 file-level header.
        assert teacher.shape[1] % 8 == 0
        code_bytes = teacher.shape[1] * bits // 8
        item["proposed_complete_matching_row_bytes"] = n * (8 + code_bytes)
        item["effective_matching_row_bytes"] = len(teacher) * (8 + code_bytes)
    for stages in report["pair_stage_witnesses"].values():
        for w in WIDTHS:
            q = stages[str(w)]
            lo, hi = q["sealed_maximum_conditioned_outer"]
            if hi < 0:
                status = "negative_guaranteed"
            elif lo > 0:
                status = "positive_guaranteed"
            elif q["strict_order_can_reverse"]:
                status = "both_signs_attained"
            else:
                status = "open"
            q["strict_observation_status"] = status


def run(market, folder, output):
    zs, arrays, native, words, pairs, outer, old, budgets, inputs = setup(market,folder)
    output.mkdir(parents=True,exist_ok=True)
    rowfile = output/(market+"-rows.jsonl.gz")
    stages = {}
    with rowfile.open("wb") as physical, gzip.GzipFile(filename="",mode="wb",compresslevel=6,fileobj=physical,mtime=0) as stream:
        def emit(row):
            stream.write((json.dumps(row,separators=(",",":"))+"\n").encode("ascii"))
        for a,b in pairs:
            key = a+"/"+b
            levels = permute_pair(a,b,zs,arrays[a],arrays[b],native,words,emit)
            stages[key] = levels
            for w in WIDTHS:
                q = levels[str(w)]
                mi, ma = q["min"]["interval"], q["max"]["interval"]
                lo, hi = outer[w][key]
                assert lo <= mi[0] <= mi[1] <= hi and lo <= ma[0] <= ma[1] <= hi
                q["sealed_maximum_conditioned_outer"] = [lo,hi]
                q["sealed_original_box_outer"] = old[w][key]
                q["strict_order_can_reverse"] = mi[1] < 0 < ma[0]
                q["both_actions_can_exceed_tolerance"] = mi[1] < -GAMMA and ma[0] > GAMMA
            print(market,key,"16-bit min/max:",levels["16"]["min"]["interval"],levels["16"]["max"]["interval"],
                  "all-stage accepted rows",sum(q[s]["accepted_rows"] for q in levels.values() for s in DIRECTIONS),flush=True)
    report = {"market":market,"protocol_sha256":digest(HERE/"PROTOCOL.md"),"inputs":inputs,
              "rows":len(zs),"vocab":zs.shape[1],"gamma":GAMMA,"pair_stage_witnesses":stages,
              "budgets":summarize(stages,outer,old,budgets),"row_record":rowfile.name,"row_record_sha256":digest(rowfile),
              "row_columns":["A/B","bits","direction","row","header_match","paid_code_match",
                             "proposal_float32_sha256","score_lower_hex","score_upper_hex"]}
    commit_rows(report, rowfile, zs)
    (output/(market+".json")).write_bytes((json.dumps(report,indent=2,sort_keys=True)+"\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market",choices=("smol-pair","qwen-stress"),required=True)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=HERE/"evidence")
    args = parser.parse_args()
    run(args.market,args.work,args.output)
