"""Verify the registered LFM2 CPU replay forecast, or rebuild its costs from article bounds."""
import argparse
import csv
import hashlib
import json
import math
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from market_score import certificate_packet, certified_softmax, opened_bounds, pair_bounds
from market_sensitivity import difference, integer_bound, permutable, rearranged_teacher
from paired_reference import normalized
from rank_consumer import encode_teacher
from rank_native_gguf import digest_file


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"results/lfm-transfer-cpu"
RESULT = ROOT/"results/market_cross_family"
PROTOCOL = "e8e9eb760e6f8c32e3e501bcfd9a2efa78dea316"
ARCHIVE_SHA = "37b92520be531f0d5f3348475969cedabec9d983b087cac58393c0e1fa1bdae8"
NAMES = [f"upgrade-{i:02}" for i in range(16)]
POSITIONS = [128, 256, 384, 512]
GRID = 1 << 40
DENOMINATOR = 192*GRID
SEED = 20261208
COLUMNS = ["article", "rival", "unopened_lo", "unopened_hi", "opened_lo", "opened_hi"]


def load(path):
    return json.loads(path.read_bytes())


def write_json(path, obj):
    partial = path.with_name(path.name+".tmp")
    partial.write_bytes((json.dumps(obj, indent=2, allow_nan=False)+"\n").encode())
    partial.replace(path)


def write_csv(path, header, rows):
    partial = path.with_name(path.name+".tmp")
    with partial.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    partial.replace(path)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def metadata():
    m, panel = load(SOURCE/"manifest.json"), load(SOURCE/"panel.json")
    if (m["backend"] != "b13032 CPU" or m["logit_shape"] != [192,65536] or
            m["panel_sha256"] != digest_file(SOURCE/"panel.json") or
            len(panel) != 192 or m["positions"] != POSITIONS):
        raise ValueError("Unexpected archived CPU experiment")
    articles = sorted({r["doc"] for r in panel})
    if len(articles) != 48 or [(r["doc"],r["position"]) for r in panel] != [
            (doc,p) for doc in articles for p in POSITIONS]:
        raise ValueError("Archived row and article order differs")
    return m, panel, articles


def extract_arrays(archive, temp, m, stack):
    if digest_file(archive) != ARCHIVE_SHA:
        raise ValueError("Unexpected source ZIP SHA-256")
    arrays, sources = {}, {}
    with ZipFile(archive) as z:
        for name in ["teacher", *NAMES]:
            spec = m["variants"][name]["logits"]
            member = "build/lfm-transfer-cpu/"+spec["file"]
            path = temp/(name+".npy")
            chunk_hash = hashlib.sha256()
            with z.open(member) as raw, path.open("wb") as out:
                for chunk in iter(lambda:raw.read(1<<20),b""):
                    chunk_hash.update(chunk)
                    out.write(chunk)
            if chunk_hash.hexdigest() != spec["sha256"] or path.stat().st_size != spec["bytes"]:
                raise ValueError(f"Archive checksum mismatch: {member}")
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            stack.callback(arr._mmap.close)
            if (arr.shape != tuple(m["logit_shape"]) or arr.dtype.str != "<f4" or
                    sha(memoryview(arr).cast("B")) != spec["payload_sha256"]):
                raise ValueError(f"FP32 payload mismatch: {member}")
            arrays[name] = arr
            sources[name] = dict(member=member, **spec)
    return arrays, sources


def point_packet(z):
    ids, head = encode_teacher(z, 512)
    short_ids = ids.astype("<u2")
    bf16 = (head.view(np.uint32)>>16).astype("<u2")
    return ids, head, short_ids.tobytes(), bf16.tobytes()


def uniform_scores(ids, head, candidates):
    log_q = normalized(candidates)
    h = np.exp(head.astype(float))
    tail = max(-np.expm1(-1.e-7), 1-h.sum())
    total = h.sum()+tail
    h,tail = h/total,tail/total
    mask = np.ones(candidates.shape[1], dtype=bool)
    mask[ids] = False
    return ((h*(np.log(h)-log_q[:,ids])).sum(axis=1)
            + tail*(np.log(tail/int(mask.sum()))-log_q[:,mask].mean(axis=1)))


def as_ticks(lo, hi):
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ArithmeticError("Invalid numeric enclosure")
    return integer_bound(lo,False), integer_bound(hi,True)


def ranking_and_packets(arrays):
    scores = np.empty((192,16))
    packets, point_bytes = [], []
    ordered_ids, ordered_heads, strict = (hashlib.sha256() for _ in range(3))
    for i,z in enumerate(arrays["teacher"]):
        q = np.stack([arrays[n][i] for n in NAMES]).astype(float)
        ids,head,id_bytes,head_bytes = point_packet(z)
        scores[i] = uniform_scores(ids,head,q)
        pkt = certificate_packet(z,512)
        packets.append(pkt)
        point_bytes.append((id_bytes,head_bytes))
        ordered_ids.update(id_bytes)
        ordered_heads.update(head_bytes)
        strict.update(pkt.tobytes())
        if (i + 1) % 32 == 0:
            print(f"Visible packets: {i+1}/192 rows", flush=True)
    old = load(SOURCE/"teacher-topk.json")["512"]
    point_match = (ordered_ids.hexdigest()==old["ids_u16le_sha256"] and
                   ordered_heads.hexdigest()==old["head_bf16le_sha256"])
    # The Qwen encoder is the registered reader even if a NumPy implementation
    # orders a boundary tie differently from a historical release.
    means = {n: math.fsum(scores[:,i])/192 for i,n in enumerate(NAMES)}
    order = sorted(NAMES,key=lambda n:(means[n],n))
    evidence = dict(mean_uniform512=means,point_ranking=order,certificate_packet_sha256=strict.hexdigest(),
                    point_ids_sha256=ordered_ids.hexdigest(),point_bf16_sha256=ordered_heads.hexdigest(),
                    historical_point_fields_match=point_match,
                    historical_point_ids_sha256=old["ids_u16le_sha256"],
                    historical_point_bf16_sha256=old["head_bf16le_sha256"])
    return packets,point_bytes,order,evidence


def visible_bounds(arrays, packets, choice, rivals):
    bounds = np.empty((192,len(rivals),2),dtype=np.int64)
    log_partition = np.empty((192,len(NAMES),2))
    for i,pkt in enumerate(packets):
        a = arrays[choice][i].astype(float)
        za = certified_softmax(a)[2]
        log_partition[i,NAMES.index(choice)]=za
        for j,name in enumerate(rivals):
            b=arrays[name][i].astype(float)
            zb=certified_softmax(b)[2]
            log_partition[i,NAMES.index(name)]=zb
            bounds[i,j]=as_ticks(*pair_bounds(pkt,a,b,za,zb))
        if (i+1)%32==0:
            print(f"Unopened bounds: {i+1}/192 rows",flush=True)
    return bounds,log_partition


def fixed_order(cases, case_outer, runner_column):
    widths=[int(case_outer[i,runner_column,1])-int(case_outer[i,runner_column,0]) for i in range(len(cases))]
    ordered=sorted(range(len(cases)),key=lambda i:(-widths[i],cases[i]))
    return [cases[i] for i in ordered]


def revealed(arrays, packets, point_bytes, partitions, outer, choice, runner, rivals, panel):
    bounds = np.empty_like(outer)
    witnesses = []
    old = {}
    with (SOURCE/"measurements.csv").open(encoding="utf8",newline="") as inp:
        for r in csv.DictReader(inp):
            if r["variant"] in NAMES:
                old[r["doc"],int(r["position"]),r["variant"]]=float(r["true_kl"])
    if len(old) != 192*16:
        raise ValueError("Missing previously published dense observations")
    for i,z in enumerate(arrays["teacher"]):
        a=arrays[choice][i].astype(float)
        pa=partitions[i,NAMES.index(choice)]
        soft=certified_softmax(z)
        doc,pos=panel[i]["doc"],panel[i]["position"]
        for j,name in enumerate(rivals):
            b=arrays[name][i].astype(float)
            pb=partitions[i,NAMES.index(name)]
            lo,hi=opened_bounds(soft,a,b,pa,pb)
            gap=old[doc,pos,choice]-old[doc,pos,name]
            if not lo-1.e-12 <= gap <= hi+1.e-12:
                raise ArithmeticError(f"Archived original dense gap disagrees at {doc}/{pos}/{name}")
            low,high=as_ticks(lo,hi)
            bounds[i,j] = max(low,int(outer[i,j,0])),min(high,int(outer[i,j,1]))
            if bounds[i,j,0]>bounds[i,j,1]:
                raise ArithmeticError("Opened and unobserved enclosures conflict")
            if name!=runner:
                continue
            scheme=permutable(z,soft[0],packets[i])
            d,rest=difference(a,b)
            alt=rearranged_teacher(z,scheme,d,rest)
            alt_soft=certified_softmax(alt)
            if certificate_packet(alt,512,alt_soft).tobytes()!=packets[i].tobytes():
                raise ArithmeticError("Tail permutation changes the strict packet")
            _,_,alt_ids,alt_head=point_packet(alt)
            same_point=(alt_ids,alt_head)==point_bytes[i]
            alt_lo,alt_hi=as_ticks(*opened_bounds(alt_soft,a,b,pa,pb))
            if alt_lo>outer[i,j,1] or alt_hi<outer[i,j,0]:
                raise ArithmeticError("Attainable teacher outside the packet bound")
            witnesses.append((doc,pos,int(bounds[i,j,0]),int(bounds[i,j,1]),alt_lo,alt_hi,
                              int(same_point),sha(alt.tobytes()),sha(packets[i].tobytes())))
        if (i+1)%48==0:
            print(f"Replayed bounds and permuted-teacher checks: {i+1}/192 rows",flush=True)
    return bounds,witnesses


def measure(archive, out):
    m,panel,cases=metadata()
    out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix="market_cross_family-") as scratch, ExitStack() as stack:
        arrays,sources=extract_arrays(archive,Path(scratch),m,stack)
        packets,point_bytes,ranking,evidence=ranking_and_packets(arrays)
        choice,runner=ranking[:2]
        rivals=[n for n in NAMES if n!=choice]
        row_outer,partitions=visible_bounds(arrays,packets,choice,rivals)
        case_outer=row_outer.reshape(48,4,15,2).sum(axis=1)
        order=fixed_order(cases,case_outer,rivals.index(runner))
        lock=dict(protocol_commit=PROTOCOL,point_winner=choice,point_runner_up=runner,articles=cases,
                  static_order=order,point_packet_bytes_per_row=512*4,certificate_packet_bytes_per_row=512*12,
                  raw_bytes_per_case=4*65536*4,source_archive_sha256=ARCHIVE_SHA,arrays=sources,
                  source_manifest_sha256=digest_file(SOURCE/"manifest.json"),
                  source_panel_sha256=m["panel_sha256"],**evidence)
        write_json(out/"order.json",lock)
        print("Fixed the complete article order using visible packets and candidate logits",flush=True)
        row_open,witnesses=revealed(arrays,packets,point_bytes,partitions,row_outer,choice,runner,rivals,panel)
        case_open=row_open.reshape(48,4,15,2).sum(axis=1)
        write_csv(out/"article-bounds.csv",COLUMNS,(
            (c,n,*case_outer[i,j],*case_open[i,j]) for i,c in enumerate(cases) for j,n in enumerate(rivals)))
        write_csv(out/"permutation.csv",["article","position","real_lo","real_hi","alt_lo","alt_hi",
                  "same_point_packet","alternative_f32_sha256","certificate_packet_sha256"],witnesses)
    return replay(out)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def within_gamma(numerator):
    return 10000 * int(numerator) <= DENOMINATOR


def stop_counts(outer, opened, indices):
    upper = outer[:, :, 1]
    deltas = opened[:, :, 1] - upper
    # Include the zero-read row and the action's zero excess against itself.
    trace = np.vstack([upper.sum(axis=0), upper.sum(axis=0) + np.cumsum(deltas[indices], axis=0)])
    rival_maximum = trace.max(axis=1)
    if np.any(np.diff(rival_maximum) > 0):
        raise ArithmeticError("Opening a case increased the upper bound")
    first = next((i for i,x in enumerate(rival_maximum) if within_gamma(x)), None)
    strict = next((i for i,x in enumerate(rival_maximum) if x < 0), None)
    return first, strict, np.maximum(0,rival_maximum).tolist()


def lower_profile(cases, witnesses, require_both):
    real, viable = dict.fromkeys(cases,0), dict.fromkeys(cases,0)
    for row in witnesses:
        article=row["article"]
        actual,alternative=int(row["real_lo"]),int(row["alt_lo"])
        if require_both and row["same_point_packet"] != "1":
            alternative=actual
        real[article]+=actual
        viable[article]+=max(actual,alternative)
    reductions=sorted((viable[c]-real[c] for c in cases),reverse=True)
    lower=[sum(viable.values())]
    for reduction in reductions:
        lower.append(lower[-1]-reduction)
    first_possible=next((q for q,x in enumerate(lower) if within_gamma(x)),None)
    return dict(necessary_articles=first_possible,
                every_subset_lower_numerator=lower)


def replay(out):
    lock=load(out/"order.json")
    manifest,panel,cases=metadata()
    expected_sources={}
    for name in ["teacher", *NAMES]:
        spec=manifest["variants"][name]["logits"]
        expected_sources[name]=dict(member="build/lfm-transfer-cpu/"+spec["file"],**spec)
    if (lock["source_archive_sha256"] != ARCHIVE_SHA or lock["arrays"] != expected_sources
            or lock["source_manifest_sha256"] != digest_file(SOURCE/"manifest.json")
            or lock["source_panel_sha256"] != manifest["panel_sha256"]):
        raise ValueError("Compact source identity conflicts with the frozen experiment")
    choice,runner=lock["point_winner"],lock["point_runner_up"]
    rivals=[name for name in NAMES if name != choice]
    ranking=sorted(NAMES,key=lambda n:(lock["mean_uniform512"][n],n))
    if (lock["protocol_commit"]!=PROTOCOL or lock["articles"]!=cases or
            lock["point_ranking"]!=ranking or ranking[:2]!=[choice,runner]):
        raise ValueError("Point decision or article list conflicts with protocol")
    rows=read_csv(out/"article-bounds.csv")
    if [(r["article"],r["rival"]) for r in rows] != [(c,n) for c in cases for n in rivals]:
        raise ValueError("Unexpected article/rival rows")
    values=[[int(r[k]) for k in COLUMNS[2:]] for r in rows]
    if max(abs(x) for line in values for x in line)*48*4 >= 2**63:
        raise OverflowError("Integer accumulation would overflow")
    bounds=np.array(values,dtype=np.int64).reshape(48,15,4)
    outer,opened=bounds[:,:,:2],bounds[:,:,2:]
    if not np.all((outer[:,:,0]<=opened[:,:,0]) & (opened[:,:,0]<=opened[:,:,1])
                  & (opened[:,:,1]<=outer[:,:,1])):
        raise ValueError("Malformed bound nesting")
    order=fixed_order(cases,outer,rivals.index(runner))
    if order != lock["static_order"]:
        raise ValueError("Static article order conflicts with visible widths")
    sufficient,strict,trace=stop_counts(outer,opened,[cases.index(c) for c in order])
    rng=np.random.default_rng(SEED)
    random_counts=[stop_counts(outer,opened,rng.permutation(48))[0] for _ in range(1000)]
    if any((q is None)!=(sufficient is None) for q in random_counts):
        raise ArithmeticError("Order-dependent full-replay feasibility")
    quantiles=(np.quantile(random_counts,[.025,.5,.975]).tolist() if sufficient is not None
               else [None,None,None])
    witnesses=read_csv(out/"permutation.csv")
    if [(r["article"],int(r["position"])) for r in witnesses] != [
            (r["doc"],r["position"]) for r in panel]:
        raise ValueError("Unexpected permutation article/position rows")
    if any(r["same_point_packet"] not in {"0","1"} or int(r["real_lo"])>int(r["real_hi"])
           or int(r["alt_lo"])>int(r["alt_hi"]) for r in witnesses):
        raise ValueError("Invalid attainable witness")
    witness_real=np.array([[int(r["real_lo"]),int(r["real_hi"])] for r in witnesses],
                          dtype=np.int64).reshape(48,4,2).sum(axis=1)
    if not np.array_equal(witness_real,opened[:,rivals.index(runner),:]):
        raise ValueError("Single-pair and all-library opened bounds differ")
    upper_at_full=opened[:,:,1].sum(axis=0)
    actual_excluded=[n for n,x in zip(rivals,upper_at_full) if not within_gamma(-int(x))]
    profiles={scheme:lower_profile(cases,witnesses,both) for scheme,both in
              [("certificate_packet",False),("both_packets",True)]}
    for profile in profiles.values():
        needed=profile["necessary_articles"]
        if sufficient is not None and (needed is None or needed>sufficient):
            raise ArithmeticError("Attainable lower exceeds guaranteed upper cost")
    def gap(prefix):
        ticks=[sum(int(r[prefix+s]) for r in witnesses) for s in ("_lo","_hi")]
        return dict(numerators=ticks,mean_nats=[v/DENOMINATOR for v in ticks])
    return dict(protocol_commit=PROTOCOL,candidates=16,articles=48,rows=192,
                point_winner=choice,point_runner_up=runner,mean_denominator=DENOMINATOR,
                gamma_numerator=1,gamma_denominator=10000,
                point_packet_bytes_per_article=4*lock["point_packet_bytes_per_row"],
                certificate_packet_bytes_per_article=4*lock["certificate_packet_bytes_per_row"],
                raw_bytes_per_article=lock["raw_bytes_per_case"],full_articles=48,
                fixed_first_gamma=sufficient,fixed_first_strict=strict,
                fixed_raw_bytes=None if sufficient is None else sufficient*lock["raw_bytes_per_case"],
                full_raw_bytes=48*lock["raw_bytes_per_case"],upper_regret_numerators=trace,
                seed=SEED,random_percentiles_2_5_50_97_5=quantiles,random_first_gamma=random_counts,
                prediction_within_24=(sufficient is not None and sufficient<=24),
                prediction_beats_random_median=(sufficient is not None and sufficient<quantiles[1]),
                full_replay_excludes_at_gamma=actual_excluded,
                lower_transfers_to_any_action=(len(actual_excluded)==15),
                same_certificate_rows=192,
                same_companion_point_rows=sum(int(r["same_point_packet"]) for r in witnesses),
                real_choice_minus_runner=gap("real"),permuted_choice_minus_runner=gap("alt"),
                lower_bounds=profiles,
                source_measurements_sha256=digest_file(SOURCE/"measurements.csv"),
                compact_sha256={n:digest_file(out/n) for n in
                                ["order.json","article-bounds.csv","permutation.csv"]})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,help="Original transfer-research.zip for full raw rebuild")
    parser.add_argument("--out",type=Path,default=RESULT,help="Directory of compact sufficient statistics")
    args=parser.parse_args()
    summary=measure(args.archive,args.out) if args.archive else replay(args.out)
    write_json(args.out/"summary.json",summary)
    print(json.dumps({k:summary[k] for k in ("fixed_first_gamma","random_percentiles_2_5_50_97_5",
                     "prediction_within_24","prediction_beats_random_median","same_companion_point_rows")}))
