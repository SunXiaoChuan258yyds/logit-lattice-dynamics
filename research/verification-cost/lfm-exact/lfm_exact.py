"""Integer covering certificate and verified same-cache finite-FP32 completions."""
import argparse
import csv
import math
import sys
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict
from io import BytesIO

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
from market_cross_family import (ARCHIVE_SHA, DENOMINATOR, as_ticks, metadata, point_packet,
                                 sha, write_csv, write_json)
from market_score import certificate_packet, certified_softmax, opened_bounds
from market_sensitivity import coefficient_order, difference
from rank_native_gguf import digest_file

SOURCE = ROOT / "results/market_cross_family"
WIN, RIVAL = "upgrade-01", "upgrade-00"
GAPS = (0.002,0.001,0.003,0.0005,0.006,0.012,0.025,0.05,0.1)
FIELDS = ["article","position","kind","cap_gap","real_lo","real_hi","alt_lo","alt_hi",
          "same_point","alternative_f32_sha256","certificate_sha256","point_ids_sha256","point_bf16_sha256"]


def rows(path):
    with path.open(encoding="utf8", newline="") as handle:
        return list(csv.DictReader(handle))


def input_arrays(archive, manifest):
    if digest_file(archive) != ARCHIVE_SHA:
        raise ValueError("Archive digest mismatch")
    result = {}
    # Reading one member at a time holds the three requested arrays in RAM.
    with ZipFile(archive) as zipped:
        for name in ("teacher", WIN, RIVAL):
            spec = manifest["variants"][name]["logits"]
            member = "build/lfm-transfer-cpu/" + spec["file"]
            raw = zipped.read(member)
            if len(raw) != spec["bytes"] or sha(raw) != spec["sha256"]:
                raise ValueError(f"Member check failed for {member}")
            array = np.load(BytesIO(raw), allow_pickle=False)
            if (array.dtype.str != "<f4" or array.shape != (192,65536) or
                    sha(memoryview(array).cast("B")) != spec["payload_sha256"]):
                raise ValueError("Invalid array payload")
            result[name] = array
    return result


def concentrate(z, eligible, priority, gap):
    """Approximate the tail-cap allocation and round its residual down in logit space."""
    peak = float(z.max())
    cap_value = np.float32(float(z[eligible].max()) - gap)
    # Rescaling to the cap keeps the total and each saturated cell well conditioned.
    anchor = float(cap_value)
    weights = np.exp(z[eligible].astype(float) - anchor)
    capacity_units = math.fsum(weights)
    integral = int(math.floor(capacity_units))
    if not 0 < integral < len(priority)-8:
        return None
    floor = np.float32(peak-150.0)
    alt = z.copy()
    alt[eligible] = floor
    alt[priority[:integral]] = cap_value
    remaining = capacity_units - integral
    for token in priority[integral:integral+8]:
        if remaining <= 1e-20:
            break
        value = np.float32(anchor + math.log(remaining))
        while math.exp(float(value)-anchor) >= remaining:
            value = np.nextafter(value, np.float32(-np.inf))
        if value < floor:
            break
        alt[token] = value
        remaining -= math.exp(float(value)-anchor)
    return alt


def capture(archive):
    manifest,panel,_ = metadata()
    arrays = input_arrays(archive,manifest)
    source = rows(SOURCE/"permutation.csv")
    old = {(r["article"],int(r["position"])):r for r in source}
    expanded = []
    for i,item in enumerate(panel):
        doc,position = item["doc"],item["position"]
        r = old[doc,position]
        z = arrays["teacher"][i]
        a,b = (arrays[n][i].astype(float) for n in (WIN,RIVAL))
        za,zb = (certified_softmax(x)[2] for x in (a,b))
        ids = np.argsort(-z,kind="stable")[:512]
        eligible = np.flatnonzero(z < z[ids[-1]])
        d,low = difference(a,b)
        order = coefficient_order(-d[eligible], None if low is None else -low[eligible])
        priority = eligible[order]
        _,_,original_ids,original_bf16 = point_packet(z)
        best_strict,best_both = None,None
        for gap in GAPS:
            alt = concentrate(z,eligible,priority,gap)
            if alt is None:
                continue
            _,_,aid,abf = point_packet(alt)
            same = (aid,abf) == (original_ids,original_bf16)
            if best_strict is not None and not same:
                continue
            soft = certified_softmax(alt)
            pkt = certificate_packet(alt,512,soft)
            if sha(pkt.tobytes()) != r["certificate_packet_sha256"]:
                continue
            lo,hi = as_ticks(*opened_bounds(soft,a,b,za,zb))
            record = dict(article=doc,position=position,kind="concentrated",cap_gap=gap,
                          real_lo=int(r["real_lo"]),real_hi=int(r["real_hi"]),
                          alt_lo=lo,alt_hi=hi,same_point=int(same),
                          alternative_f32_sha256=sha(alt.tobytes()),
                          certificate_sha256=sha(pkt.tobytes()),point_ids_sha256=sha(aid),point_bf16_sha256=sha(abf))
            if best_strict is None or lo > best_strict["alt_lo"]:
                best_strict=record
            if same:
                best_both=record
                break
        if best_strict is not None:
            expanded.append(best_strict)
        if best_both is not None and best_both is not best_strict:
            expanded.append(best_both)
        if (i+1)%32==0:
            print(f"Verified alternatives for {i+1}/192 rows",flush=True)
    write_csv(HERE/"concentrated.csv",FIELDS,([r[k] for k in FIELDS] for r in expanded))


def evaluate():
    """Rebuild the full covering and attainable bounds without writing a file."""
    original = rows(SOURCE/"permutation.csv")
    archived = rows(SOURCE/"article-bounds.csv")
    extras = rows(HERE/"concentrated.csv")
    by_rival = defaultdict(dict)
    for r in archived:
        by_rival[r["rival"]][r["article"]] = int(r["unopened_hi"]),int(r["opened_hi"])
    cases=sorted(by_rival[RIVAL])
    if len(cases)!=48 or len(by_rival)!=15 or len(original)!=192:
        raise ValueError("Unexpected frozen panel")
    def sum_after(rival,ordered,q):
        opened = set(ordered[:q])
        return sum(pair[int(c in opened)] for c,pair in by_rival[rival].items())
    best = sorted(cases,key=lambda c:(by_rival[RIVAL][c][1]-by_rival[RIVAL][c][0],c))
    optimum_q = next(q for q in range(49)
                     if 10000*max(sum_after(n,best,q) for n in by_rival)<=DENOMINATOR)
    outer_lb = sum_after(RIVAL,best,optimum_q-1)
    if outer_lb*10000<=DENOMINATOR:
        raise ArithmeticError("Single-rival necessary constraint does not certify the covering optimum")
    opened = {n:sum_after(n,best,optimum_q) for n in by_rival}
    unique_action=all(-sum_after(n,best,48)*10000>DENOMINATOR for n in by_rival)
    old={(r["article"],int(r["position"])):r for r in original}
    choices=defaultdict(list)
    for r in extras:
        key=r["article"],int(r["position"])
        if old[key]["certificate_packet_sha256"]!=r["certificate_sha256"]:
            raise ValueError("Physical head packet digest conflict")
        choices[key].append(r)
    results = {}
    for both,label in [(False,"strict_packet"),(True,"both_packets")]:
        actual = defaultdict(int)
        upper_witness = defaultdict(int)
        chosen = defaultdict(int)
        for key,r in old.items():
            c,_ = key
            baseline=int(r["real_lo"])
            options=[(baseline,"original")]
            if not both or int(r["same_point_packet"]):
                options.append((int(r["alt_lo"]),"permutation"))
            options.extend((int(t["alt_lo"]),"concentrated") for t in choices[key] if not both or int(t["same_point"]))
            val,kind=max(options)
            actual[c]+=baseline
            upper_witness[c]+=val
            chosen[kind]+=1
        descending=sorted(cases,key=lambda c:(actual[c]-upper_witness[c],c))
        bounds=[sum(upper_witness.values())]
        for c in descending:
            bounds.append(bounds[-1]-(upper_witness[c]-actual[c]))
        lower=next(q for q,n in enumerate(bounds) if n*10000<=DENOMINATOR)
        if lower>optimum_q:
            raise ArithmeticError("Attainable lower bound exceeds sufficient subset size")
        results[label]=dict(necessary_reads=lower,upper_reads=optimum_q,lower_at_34=bounds[34],
                            proof_margin_at_34=10000*bounds[34]-DENOMINATOR,
                            selected_rows=dict(chosen),worst_excess_lower_by_budget=bounds,
                            order_of_largest_opening_reductions=descending)
    result=dict(choice=WIN,rival=RIVAL,all_others_excluded_on_actual=unique_action,
                denominator=DENOMINATOR,gamma="1/10000",cases=48,rows=192,
                outer_cover_optimum=optimum_q,best_single_rival_upper_previous=outer_lb,
                covering_open_articles=best[:optimum_q],all_rival_upper_at_sufficient=opened,
                witness=results,archive_sha256=ARCHIVE_SHA,
                input_sha256={n:digest_file(SOURCE/n) for n in ("order.json","permutation.csv","article-bounds.csv")})
    result["witness_rows_sha256"]=digest_file(HERE/"concentrated.csv")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,help="Reconstruct and re-encode finite-FP32 witness rows")
    parser.add_argument("--out",type=Path,default=HERE/"exact.json",help="Output integer certificate")
    args=parser.parse_args()
    if args.archive:
        capture(args.archive)
    result=evaluate()
    write_json(args.out,result)
    for name,w in result["witness"].items():
        print(f"{name}: {w['necessary_reads']} necessary and {w['upper_reads']} sufficient")
