"""Reduce the 100 verified chunk receipts, retain individual row checks, release duplicates."""
import csv
import gzip
import io
import json

from acquire_whole import SOURCE, STORE, digest, message
from predict import HERE, OID


FIELDS=("position","target","lossless_bytes","effective_bytes","unfused_active","fma_active",
        "surrogate_active","unfused_top","fma_top","surrogate_top")


def write_json(path, value):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_bytes((json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n").encode())
    tmp.replace(path)


def metrics(f,e,a):
    delta=f-e
    def threshold(charge):
        return charge//delta+1 if delta>0 else None
    return dict(full_bytes=f,effective_bytes=e,native_bytes=a,delta=delta,saved_fraction=delta/f,
                compressed_conversion_threshold=threshold(f+e),raw_conversion_threshold=threshold(a+e),
                at_K={str(k):dict(compressed_conversion=k*delta-f-e,
                                  raw_conversion=k*delta-a-e,both_fresh=(k+1)*delta) for k in (1,2,3,4)})


def reduce_receipts(recs,archives):
    pred=json.loads((HERE/"prediction.json").read_bytes())
    old={(r["chunk"],r["position"]) for r in pred["row_predictions"]}
    width=8+2*(pred["vocab"]+pred["vocab"]%2)
    all_rows=[(c["chunk"],r) for c in recs for r in c["rows"]]
    assert len(all_rows)==25500 and len({(c,r[0]) for c,r in all_rows})==25500
    unseen=[r for c,r in all_rows if (c,r[0]) not in old]
    assert len(unseen)==25484
    f,e=[archives[k]["archive_bytes"] for k in ("lossless","effective")]
    assert all(sum(r[i] for _,r in all_rows)+pred["overhead"]==n for i,n in [(2,f),(3,e)])
    full=metrics(f,e,pred["source_bytes"])
    fp,ep=sum(r[2] for r in unseen),sum(r[3] for r in unseen)
    excluded=metrics(fp+pred["overhead"],ep+pred["overhead"],
                     20+4*pred["context"]*pred["chunks"]+len(unseen)*width)
    errors={}
    for name,estimate in pred["pooled"].items():
        errors[name]={"saving_absolute_error_pp":abs(estimate["saved_fraction"]-full["saved_fraction"])*100,
                      "compressed_threshold_error":estimate["compressed_conversion_threshold"]-full["compressed_conversion_threshold"],
                      "raw_threshold_error":estimate["raw_conversion_threshold"]-full["raw_conversion_threshold"]}
    singles=[]
    for old_row in pred["row_predictions"]:
        estimate=old_row["prediction"]
        singles.append(dict(chunk=old_row["chunk"],position=old_row["position"],
                            saved_fraction_predicted=estimate["saved_fraction"],
                            saving_error_pp=100*(estimate["saved_fraction"]-full["saved_fraction"]),
                            threshold_error={name:estimate[name]-full[name] for name in
                            ("compressed_conversion_threshold","raw_conversion_threshold")},
                            compressed_conversion_error_bytes={k:cost["compressed_conversion"]-
                            full["at_K"][k]["compressed_conversion"] for k,cost in estimate["at_K"].items()}))
    chunks=[]
    for c in recs:
        rows=c["rows"]
        chunks.append({**{k:v for k,v in c.items() if k!="rows"},
                       "rows":len(rows),"previously_seen":sum((c["chunk"],r[0]) in old for r in rows),
                       "unfused_active":sum(r[4] for r in rows),"fma_active":sum(r[5] for r in rows),
                       "surrogate_active":sum(r[6] for r in rows),
                       "minimum_active":min(r[4] for r in rows),"maximum_active":max(r[4] for r in rows),
                       "complete_lossless_row_checks":len(rows),"effective_target_header_pad_checks":len(rows),
                       "effective_active_code_and_first_maximum_checks_per_arithmetic":len(rows)})
    row_file=HERE/"rows.csv.gz"
    with row_file.open("wb") as fobj, gzip.GzipFile(filename="",mode="wb",fileobj=fobj,mtime=0) as compressed:
        with io.TextIOWrapper(compressed,encoding="ascii",newline="") as text:
            table=csv.writer(text,lineterminator="\n")
            table.writerow(["chunk",*FIELDS,"previously_seen","lossless_ok","effective_ok_all_three_arithmetics"])
            for c,r in all_rows:
                table.writerow([c,*r,int((c,r[0]) in old),1,1])
    write_json(HERE/"chunks.json",chunks)
    return dict(all=full,excluding_prior16=excluded,
                unseen_packet_only=dict(rows=len(unseen),full=fp,effective=ep,saved_fraction=(fp-ep)/fp),
                active=dict(total_unfused=sum(r[4] for _,r in all_rows),total_true_fma=sum(r[5] for _,r in all_rows),
                            total_surrogate=sum(r[6] for _,r in all_rows),
                            minimum=min(r[4] for _,r in all_rows),maximum=max(r[4] for _,r in all_rows)),
                forecasts=errors,single_row_forecast_errors=singles,
                primary_within_five_pp=errors["all16"]["saving_absolute_error_pp"]<=5,
                row_manifest_sha256=digest(row_file))


def render(data):
    a,u=data["all"],data["excluding_prior16"]
    p=json.loads((HERE/"prediction.json").read_bytes())["pooled"]
    rows=[]
    for key in ("pilot","holdout","all16"):
        err=data["forecasts"][key]
        rows.append(f"| {key} | {p[key]['saved_fraction']:.3%} | {err['saving_absolute_error_pp']:.3f} | "
                    f"{p[key]['compressed_conversion_threshold']} / {p[key]['raw_conversion_threshold']} |")
    costs=[]
    for k,c in a["at_K"].items():
        costs.append(f"| {k} | {c['compressed_conversion']:+,} | {c['raw_conversion']:+,} | {c['both_fresh']:+,} |")
    verdict="met" if data["primary_within_five_pp"] else "missed"
    status=f"""# A complete external native archive

The 12,664,728,820-byte ttindall reference produced a {a['full_bytes']:,}-byte lossless archive and a {a['effective_bytes']:,}-byte score-preserving archive. The difference was **{a['delta']:,} bytes ({a['saved_fraction']:.3%})**. The forecast from 16 previously seen positions {verdict} its registered five-percentage-point tolerance. The 25,484 newly observed positions saved {data['unseen_packet_only']['saved_fraction']:.3%} on packets alone and {u['saved_fraction']:.3%} with the same header, token table and trailer included once. [Registration](PROTOCOL.md), [original teacher object](https://huggingface.co/datasets/ttindall/qwen4-35b-a3b-kld-study/blob/bce5604dd0ed3a2199de1e563f7e2e6dff117a06/qwen4-35b-a3b-bf16-base.kld).

| Old-row forecast | Predicted saving | Absolute error (percentage points) | Predicted threshold, compressed / raw |
|---|---:|---:|---:|
{chr(10).join(rows)}

The observed strict payback thresholds are **{a['compressed_conversion_threshold']}** scans from an existing complete compressed file and **{a['raw_conversion_threshold']}** with a separate raw-input read. Two distinct public candidate results motivate the two-scan scenario. If both evaluations share a single cold read the one-scan line applies. The three-scan line is an additional retrospective sensitivity for the three published executions, including the repeated Q6 run. The source does not report realized disk traffic or spending. [Evaluation records and run counts](../DEMAND.md).

| Charged candidate scans | Convert existing lossless file | Charge separate raw-input conversion | Both written once from a common input |
|---:|---:|---:|---:|
{chr(10).join(costs)}

Both physical archives were reopened. The v1.1 production restore function decoded every row into a separate per-chunk and whole-file SHA-256 sink. The restored lossless SHA-256 matched the published `{OID}`. The effective native restoration has SHA-256 `{data['archives']['effective']['restored_sha256']}`. All 25,500 positions passed byte-exact lossless reconstruction and the effective checks of row header, labeled target, padding, active IDs/values and first decoded maximum under separate FP32 operations, true FP32 FMA and the encoder's widened surrogate. The reference contained {data['active']['minimum']:,} to {data['active']['maximum']:,} unfused active coordinates per row. The row ledger reports all three active counts and first maxima. The test used the historical candidates only for the published demand count. [Physical file receipts](result.json), [100 chunk receipts](chunks.json), [all row checks](rows.csv.gz).

Encoding and immediate row verification used {data['timing']['encode_cpu_s']:.1f} CPU seconds on one logical CPU, with {data['timing']['encode_wall_s']:.1f} seconds inside the chunk operations. These timings include both encoders and the extra decodes and sufficient-information checks. Verification and acquisition are outside the modeled serving-byte totals. [Reproduction code](whole.py).
"""
    (HERE/"RESULTS.md").write_bytes(status.encode())


def report(recs,archives,cpu,kernel_sha):
    data=reduce_receipts(recs,archives)
    events=[json.loads(l) for l in (STORE/"progress.ndjson").read_bytes().splitlines() if l]
    data.update(archives=archives,source_sha256=OID,logical_cpu=cpu,verification_kernel_sha256=kernel_sha,
                tool_sha256=json.loads((HERE/"prediction.json").read_bytes())["tool_sha256"],
                timing=dict(encode_cpu_s=sum(r["encode_cpu"] for r in recs),encode_wall_s=sum(r["encode_wall"] for r in recs),
                            transfer=next(r for r in reversed(events) if r["event"]=="original_verified")))
    if (STORE/"migration.json").is_file():
        data["ingestion"]=dict(migration=json.loads((STORE/"migration.json").read_bytes()),
                               full_ingress=next(e for e in events if e["event"]=="ingress_complete"),
                               consumed_chunk_duplicate_bytes=sum(e["bytes"] for e in events if e["event"]=="raw_chunk_released"),
                               maximum_complete_raw_chunks_waiting=2)
    write_json(HERE/"result.json",data)
    render(data)
    finish_cleanup(recs,data)


def finish_cleanup(recs,data):
    # Only these exact reproducible copies are released, after official restore
    # and independent disk hashes. The two complete verified archives remain.
    copied=0
    before=0
    if data["archives"]["lossless"]["restored_sha256"]!=OID or SOURCE.parent.resolve()!=STORE.resolve():
        raise ValueError("Original duplicate cannot be released")
    if SOURCE.exists():
        if digest(SOURCE)!=OID:
            raise ValueError("Current source differs from the verified duplicate")
        before=SOURCE.stat().st_size
        SOURCE.unlink()
    missing=0
    for r in recs:
        for mode in ("lossless","effective"):
            path=STORE/"parts"/(f"chunk-{r['chunk']:03d}."+mode)
            if not path.exists():
                missing+=r[mode+"_bytes"]
                continue
            if path.parent.resolve()!=(STORE/"parts").resolve() or digest(path)!=r[mode+"_packet_sha256"]:
                raise ValueError("Fragment deletion identity mismatch")
            size=path.stat().st_size
            path.unlink()
            copied+=size
    data["cleanup"]={"reconstructible_source_bytes_released_this_pass":before,
                     "assembled_packet_fragment_bytes_released_this_pass":copied,
                     "already_absent_fragment_bytes":missing,
                     "retained_files":["lossless.nka","effective.nka"]}
    write_json(HERE/"result.json",data)
    message("complete",saving=data["all"]["saved_fraction"],source_bytes_released=before,fragments_released=copied)
