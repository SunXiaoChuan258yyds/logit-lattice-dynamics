"""Price the sealed decisions against complete independent native-restoration measurements."""
import csv
import gzip
import json
from pathlib import Path
from input import DATA,HERE,OBJ,put,sha
from decision import outcomes,value,choose


def load(path):
    return json.loads(path.read_bytes())


def policies():
    new=load(HERE/"census.json")
    prior=load(HERE.parent/"whole-archive/result.json")["all"]
    source={
        "devvexus":(new["A"],new["F"],new["E"]),
        "ttindall":(prior["native_bytes"],prior["full_bytes"],prior["effective_bytes"]),
    }
    full=[]
    for name in ("raw-seal","devvexus-indexed-seal","ttindall-indexed-seal"):
        for trial in load(HERE/(name+".json"))["trials"]:
            label=trial["label"]
            a,f,e=source[label]
            q=trial["Q"]
            k=trial["K"]
            assert q==(a if trial["stock"]=="native" else f)
            dec=trial["decision"]
            actual=outcomes(dec,q,e,k)
            assert q*k-actual["net_saved"]==q*k-value(dec["action"],q,e,k)+dec["bill"]
            full.append(dict(source=label,stock=trial["stock"],K=k,method=trial["method"],
                             action=dec["action"],rows=dec["rows"],**actual,
                             F=f,E=e,Q=q,early_saved=value("convert",q,e,k),
                             transferred_3_scan_saved=value("convert" if k>=3 else "retain",q,e,k),
                             zero_probe_keep_saving=0,actual_reference_traffic=k*q-actual["net_saved"],
                             physical_pilot_cpu_s=trial["cpu_s"],pilot_elapsed_s=trial["wall_s"],
                             index_construction_cpu_extra_s=(trial.get("index_build") or {}).get("cpu_s",0)))
    return source,full


def verify_seals(source):
    new=load(HERE/"census.json")
    assert new["index_seal_sha256"]==sha(HERE/"devvexus-indexed-seal.json")
    assert new["raw_seal_sha256"]==sha(HERE/"raw-seal.json")
    assert new["row_sizes_sha256"]==sha(HERE/"row-sizes.csv.gz")
    old=HERE.parent/"whole-archive/rows.csv.gz"
    with gzip.open(HERE/"row-sizes.csv.gz","rt",encoding="ascii") as f:
        dev=[(int(x["full"]),int(x["effective"])) for x in csv.DictReader(f)]
    with gzip.open(old,"rt",encoding="ascii") as f:
        tt=[(int(x["lossless_bytes"]),int(x["effective_bytes"])) for x in csv.DictReader(f)]
    for fname,data in (("raw-seal",dev),("devvexus-indexed-seal",dev),("ttindall-indexed-seal",tt)):
        for t in load(HERE/(fname+".json"))["trials"]:
            framing=(262164 if "devvexus"==t["label"] else 204820)+113
            replay=choose(((x[2],x[1]) for x in t["records"]),t["Q"],len(data),framing,496653,
                          t["K"],t["setup_bytes"],t["method"])
            assert replay==t["decision"]
            for i,read,e in t["records"]:
                assert data[i][1]==e
                assert (496648 if t["stock"] in ("native","full-with-native-probes") else data[i][0])==read
    assert len(dev)==32640 and len(tt)==25500
    pf,pe=new["charged_scans"]["full"],new["charged_scans"]["effective"]
    assert len(pf)==14 and all(x[1]==new["F"] for x in pf)
    assert len(pe)==13 and all(x[1]==new["E"] for x in pe)
    assert new["conversion"]["source_bytes"]==new["F"] and new["conversion"]["bytes_written"]==new["E"]
    assert new["count_only"]["bytes_processed"]==new["E"] and new["count_only"]["bytes_written"]==0
    assert new["network"]["zero_overlap_complete_file"] and sum(new["network"]["received"].values())==new["A"]
    assert new["full_verify"]["restored_sha256"]==OBJ["sha256"]
    return new


def generate():
    source,metrics=policies()
    new=verify_seals(source)
    for r in metrics:
        if r["source"]!="devvexus" or r["stock"]=="native":
            continue
        k=r["K"]
        f_cpu=[s[2] for s in new["charged_scans"]["full"]]
        e_cpu=[s[2] for s in new["charged_scans"]["effective"]]
        def bounds(record):
            if record.get("cpu_s") is not None:return [record["cpu_s"]]*2
            return record["cpu_bounds_s"]
        counted=bounds(new["count_only"])
        converted=bounds(new["conversion"])
        if r["action"]=="convert":
            service=[v+sum(e_cpu[:k-1]) for v in converted]
        elif r["action"]=="wait":
            service=[counted[j]+(converted[j]+sum(e_cpu[:k-2]) if r["wait_saved"]>0 else sum(f_cpu[:k-1])) for j in (0,1)]
        else:
            service=[sum(f_cpu[:k])]*2
        r["composed_service_and_audit_cpu_bounds_s"]=[s+r["physical_pilot_cpu_s"]+r["index_construction_cpu_extra_s"] for s in service]
        r["composed_service_cpu_bounds_s"]=service
    primary=next(r for r in metrics if (r["source"],r["stock"],r["K"],r["method"])==
                 ("devvexus","indexed",14,"certificate"))
    hit=(primary["action"]=="convert" and primary["rows"]<256 and primary["net_over_wait"]>0)
    if new["count_only"].get("cpu_s") is None:
        timer_sentence=("The first count-only and canonical-writer timers were lost after validation when receipt "
            "assembly failed. The surviving process observations give CPU ranges of 1,300–2,900 and 1,500–2,500 "
            "seconds respectively, including validation in the writer. Both physical restores were repeated. "
            "[Timer observations and bounds](recovery-timing.json).")
    else:
        timer_sentence=(f"The count-only pass used {new['count_only']['cpu_s']:.2f} CPU seconds and the "
                        f"canonical write including validation used {new['conversion']['cpu_s']:.2f} CPU seconds.")
    lines=["# A paid pilot before fourteen separate reference requests","",
           f"On the new devvexus web reference, the existing-directory certificate chose **{primary['action']}** "
           f"after {primary['rows']} full packets. The pilot cost **{primary['pilot_bill']:,} bytes**. "
           f"The sealed decision changed total traffic by **{primary['net_over_wait']:+,} bytes saved** versus "
           f"waiting for the first required scan to reveal the exact canonical size. The registered primary prediction "
           f"was **{'met' if hit else 'missed'}**. The charge relative to a free oracle was {primary['oracle_regret']:,} bytes. "
           f"The zero-pilot three-scan threshold chose conversion and saved {primary['transferred_3_scan_saved']:,} bytes. "
           f"[Registered design](PROTOCOL.md), [pre-census compressed-stock decisions](devvexus-indexed-seal.json).","",
           f"The original, complete lossless and canonical files measured {new['A']:,}, {new['F']:,} and {new['E']:,} "
           f"bytes respectively. Two complete physical restores matched their independent SHA-256 targets. All "
           f"{new['N']:,} positions and every prior pilot observation were checked against the census. "
           f"[Census and physical serving bytes](census.json), [public workload evidence](SOURCES.md).","",
           "| Archive | Starting stock | Reads | Method | Action | Rows | Pilot bytes | Net versus waiting | Regret to oracle |",
           "|---|---|---:|---|---|---:|---:|---:|---:|"]
    for r in metrics:
        lines.append(f"| {r['source']} | {r['stock']} | {r['K']} | {r['method']} | {r['action']} | "
                     f"{r['rows']} | {r['pilot_bill']:,} | {r['net_over_wait']:+,} | {r['oracle_regret']:,} |")
    controls=[]
    lines.extend(["","| Archive / inventory | K | Always retain | Early conversion | Exact wait | Transferred threshold |",
                  "|---|---:|---:|---:|---:|---:|"])
    for label,(a,f,e) in source.items():
        for stock,q in (("full",f),("native",a)):
            if label=="ttindall" and stock=="native":continue
            for k in ((1,3,14) if label=="devvexus" else (1,2,3)):
                v=value("convert",q,e,k)
                lag=value("wait",q,e,k)
                tr=v if k>=3 else 0
                other=k*(q-e)-q-e
                controls.append(dict(source=label,stock=stock,K=k,retain=0,early=v,waiting=lag,
                    prior_fused_threshold=tr,separate_conversion_saving=other,
                    prior_separate_threshold=(other if k>=4 else 0),
                    raw_to_full_on_first_required_scan_saving=(k*(a-f)-a if stock=="native" else None)))
                lines.append(f"| {label} / {stock} | {k} | 0 | {v:+,} | {lag:+,} | {tr:+,} |")
    lines.extend(["",f"An existing index has {new['index']['bytes_written']:,} bytes. Building it from the physical "
        f"seekable full stock took {new['index']['bytes_read']:,} bytes of length and signature reads, "
        f"{new['index']['seeks']:,} seeks and a {new['index']['bytes_written']:,}-byte write. The built-index pilot "
        "also reads the resulting directory. Its row reads access the complete packet body and prefix. With an "
        "unseekable stream, an additional full traversal to locate packets would consume more traffic than the "
        "maximum saving from early conversion compared with waiting.","",
        f"The experiment fetched {new['A']:,} disjoint native-response bytes and SHA-verified their order. "
        f"The research prefetch comprised all 256 registered positions ({new['network']['received']['pilot']:,} raw bytes) "
        "and the common prefix, later reused when creating the full stock. The production pilot bill charges the "
        "rows actually consumed by each decision. File totals and byte counts are application-level. A SHA-256 "
        "reference reader physically scanned the entire full file fourteen times and the canonical file thirteen times. "
        "The scans provide I/O service evidence. The published fourteen web results establish the count of named "
        "quality evaluations, with no observed physical cold reads or buyer spending. [Pilot response receipts](raw-seal.json).","",
        f"On one pinned low-priority logical CPU, creating and immediately checking the full packets took "
        f"{new['creation_cpu_s']:.2f} CPU seconds across the chunks. {timer_sentence} "
        "All charged serving sweeps have separately saved point timings. The JSON reports measured CPU and elapsed "
        "per pilot and per reference scan. "
        "The compressed-inventory JSON also sums the measured pilot, index work, first-pass action and needed "
        "subsequent scans as a CPU comparison. Separate cold conditions and CPU prices were unobserved. For the raw "
        "inventory, repeated native reads have exact logical sizes; the raw object was never retained or read fourteen "
        "times from disk. No repeated-raw-service CPU total is inferred. [Policy losses and all controls](policy-results.json).",""])
    put(HERE/"policy-results.json",dict(primary_met=hit,cases=metrics,controls=controls,source_sizes=source,
                                      raw_to_full_zero_probe_note="First required native pass writes F, remaining K-1 read F."))
    (HERE/"RESULTS.md").write_bytes(("\n".join(lines)).encode())
    print(lines[2])


if __name__=="__main__":
    generate()
