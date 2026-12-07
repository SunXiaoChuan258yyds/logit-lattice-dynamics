"""Construct actual FP32 teacher rows matching the entire Qwen native observation."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"orbits"))
import replay
from check_cpp_writer import compiled_writer

GAMMA = 1e-4


def order_key(value):
    raw = np.float32(value).view("u4")
    return int(~raw if raw >> np.uint32(31) else raw ^ np.uint32(0x80000000))


def as_float(keys):
    u = np.asarray(keys,dtype="u4")
    return np.where(u >> np.uint32(31),u ^ np.uint32(0x80000000),~u).view("f4")


def code_edges(scale, floor, peak, bottom):
    # Monotone binary search on the *ordered binary32 representation*. The
    # first float producing each positive code and its predecessor flank a bin.
    goal = np.arange(1,65536,dtype="u4")
    lo = np.full(goal.shape,order_key(bottom),dtype="u4")
    hi = np.full(goal.shape,order_key(peak),dtype="u4")
    reciprocal = np.float32(1)/np.float32(scale)
    for _ in range(32):
        mid = lo + ((hi-lo) >> np.uint32(1))
        z = as_float(mid)
        encoded = np.rint(np.maximum(z-floor,np.float32(0))*reciprocal).astype("u4")
        mask = encoded >= goal
        hi[mask] = mid[mask]
        lo[~mask] = mid[~mask]
    assert np.all(hi-lo<=1)
    lower = np.r_[np.float32(bottom),as_float(hi)]
    upper = np.r_[as_float(hi-np.uint32(1)),np.float32(peak)]
    return lower, upper


def waterfill(lower, upper, order, peak, target, relative=0.):
    low = np.exp(lower.astype("f8")-float(peak))
    high = np.exp(upper.astype("f8")-float(peak))
    capacity = (high-low)[order]
    cumulative = np.cumsum(capacity)
    amount = target * (1+relative)-float(low.sum())
    if not 0 <= amount <= cumulative[-1]:
        return None
    k = int(np.searchsorted(cumulative,amount))
    if k==len(order):
        return upper.copy()
    pos = order[k]
    mid = low[pos] + (amount - (cumulative[k-1] if k else 0.))
    value = np.float32(float(peak)+math.log(mid)) if mid>0 else lower[pos]
    out = lower.copy()
    out[order[:k]]=upper[order[:k]]
    out[pos] = np.clip(value,lower[pos],upper[pos])
    return out


def row_score(z,d,offset):
    p,rel,part = replay.certified_softmax(z)
    return replay.enclosed_projection(p,rel,d,offset),part


def part_change(a,b):
    return [math.nextafter(a[0]-b[1],-math.inf),math.nextafter(a[1]-b[0],math.inf)]


def run(work, source, zig, selected=None):
    zs, arr, native, codes, _, _, _, _, inputs = replay.setup("qwen-stress",work)
    h = hashlib.sha256
    names = ("zero_mass_fill","all_code_bins")
    rows = {k:[] for k in names}
    hashes = {k:h() for k in names}
    with compiled_writer(source,zig) as (cpp,build):
        for i,z in enumerate(zs):
            raw = native[i].tobytes()
            assert cpp(z).tobytes()==raw
            words = codes[i]
            scale = np.frombuffer(raw,"<f4")[0]
            peak = z.max()
            floor = peak - np.float32(16)
            assert z.min() <= floor and np.any(words==0)
            zero = np.flatnonzero(words==0)
            zero_part = replay.certified_softmax(z[zero])[2]
            x,y = arr["rom"][i].astype("f8"),arr["static"][i].astype("f8")
            d,offset = replay.contrast_with_partitions(x,y,replay.certified_softmax(x)[2],replay.certified_softmax(y)[2])
            order = np.argsort(d,kind="stable")
            baseline = np.empty_like(z)
            baseline[np.lexsort((-d,words))] = np.sort(z,kind="stable")
            assert replay.encode_source_row(baseline)==raw and cpp(baseline).tobytes()==raw
            tgt = np.exp(z.astype("f8")-float(peak)).sum()
            bottom = np.float32(peak-100)
            zsorted = zero[np.argsort(d[zero],kind="stable")]
            cap = math.exp(float(floor)-float(peak))
            mass = np.exp(z[zero].astype("f8")-float(peak)).sum()
            count = int(mass/cap)
            trial = baseline.copy()
            trial[zsorted] = bottom
            trial[zsorted[:count]]=floor
            if count<len(zero):
                rem = mass-count*cap
                trial[zsorted[count]] = np.float32(float(peak)+math.log(rem)) if rem>0 else bottom
            l,hival = code_edges(scale,floor,peak,bottom)
            lower,upper = l[words],hival[words]
            can_peak = np.flatnonzero(words==65535)
            anchor = can_peak[np.argmin(d[can_peak])]
            lower[anchor]=upper[anchor]=peak
            assert lower.min() <= floor
            original_part = replay.certified_softmax(z)[2]
            for label in names:
                previous = baseline if label==names[0] else best_zero
                best = previous
                best_score, best_part = row_score(best,d,offset)
                chosen = "orbit" if label==names[0] else "zero_mass_fill"
                attempts = matches = 0
                py_matches = cpp_matches = 0
                # Real mass is the target. Small shifts also test the rounding
                # room in the stored FP32 header. Every proposal must match both writers.
                changes = [0.] if label==names[0] else [0.,-2**-26,2**-26,-2**-23,2**-23,-2**-21,2**-21,-2**-20,2**-20]
                if selected is not None:
                    pick = selected["constructions"][label]["rows"][i]["selected"]
                    changes = [pick] if isinstance(pick,(int,float)) else []
                for rho in changes:
                    alt = trial if label==names[0] else waterfill(lower,upper,order,peak,tgt,rho)
                    if alt is None:
                        continue
                    attempts += 1
                    py_ok = replay.encode_source_row(alt)==raw
                    cpp_ok = cpp(alt).tobytes()==raw
                    py_matches += int(py_ok); cpp_matches += int(cpp_ok)
                    if not (py_ok and cpp_ok):
                        continue
                    matches += 1
                    quick = float(np.sum(np.exp(alt.astype("f8")-float(peak))*d)/np.sum(np.exp(alt.astype("f8")-float(peak))))
                    if quick + (offset[0]+offset[1])/2 > best_score[1] + 1e-9:
                        continue
                    score,part = row_score(alt,d,offset)
                    if score[1] < best_score[1]:
                        best, best_score, best_part = alt,score,part
                        chosen = rho
                assert replay.encode_source_row(best)==raw and cpp(best).tobytes()==raw
                data = best.tobytes()
                hashes[label].update(data)
                rows[label].append({"row":i,"selected":chosen,"nominal_offset_proposals":attempts,
                    "same_python_bytes":py_matches,"same_cpp_bytes":cpp_matches,"same_both_bytes":matches,
                    "teacher_row_sha256":h(data).hexdigest(),"observed_native_row_sha256":h(raw).hexdigest(),
                    "code_zero_count":len(zero),"signed_gap":list(best_score),
                    "total_real_log_mass_change":part_change(best_part,original_part),
                    "zero_group_real_log_mass_change":part_change(replay.certified_softmax(best[zero])[2],zero_part)})
                if label==names[0]:
                    best_zero=best
    result = {}
    for label in names:
        rr = rows[label]
        score = [replay.lower_mean([r["signed_gap"][j] for r in rr],j==1) for j in (0,1)]
        result[label] = {"interval":score,"attained_sha256":hashes[label].hexdigest(),
                         "rows_matching_all_native_bytes_in_both_writers":len(rr),
                         "selected_row_commitment":h(b"".join(bytes.fromhex(r["teacher_row_sha256"]) for r in rr)).hexdigest(),
                         "proves_static_can_lose_strictly":score[1]<0,"proves_static_can_exceed_gamma":score[1]<-GAMMA,
                         "maximum_abs_total_log_mass_change":max(abs(x) for r in rr for x in r["total_real_log_mass_change"]),
                         "rows":rr}
    return {"market":"qwen-stress","orientation":"Rom minus static","vocab":zs.shape[1],"nrows":len(zs),
            "zero_code_floor_shift":100,"gamma":GAMMA,"input_sha256":inputs,"cpp_writer":build,"constructions":result}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("work","source","zig"):
        p.add_argument("--"+key,type=Path,required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output",type=Path)
    mode.add_argument("--verify-rows",type=Path,help="Rebuild both final teachers from the recorded choices without writing any files")
    a=p.parse_args()
    existing=json.loads(a.verify_rows.read_bytes()) if a.verify_rows else None
    report=run(a.work,a.source,a.zig.resolve(),existing)
    if existing is not None:
        assert report["input_sha256"]==existing["input_sha256"] and report["cpp_writer"]==existing["cpp_writer"]
        for label,witness in report["constructions"].items():
            expected=existing["constructions"][label]
            for key in ("interval","attained_sha256","selected_row_commitment","rows_matching_all_native_bytes_in_both_writers"):
                assert witness[key]==expected[key]
            for row, saved in zip(witness["rows"],expected["rows"],strict=True):
                for key in ("row","selected","teacher_row_sha256","observed_native_row_sha256","signed_gap",
                            "total_real_log_mass_change","zero_group_real_log_mass_change"):
                    assert row[key]==saved[key]
    else:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_bytes((json.dumps(report,indent=2,sort_keys=True)+"\n").encode())
    for label,v in report["constructions"].items():
        print(label,v["interval"],v["attained_sha256"],"all matched",v["rows_matching_all_native_bytes_in_both_writers"])
