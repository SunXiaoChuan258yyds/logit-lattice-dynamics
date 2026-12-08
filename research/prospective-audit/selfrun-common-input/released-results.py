"""Additional main tables with live Git snapshots and standard-library arithmetic."""
import json
from pathlib import Path


def show(folder, table, load):
    native=load("shared_head_receipts","shared-head/check_receipts.py")
    native.check()
    data=json.loads((folder/"shared-head/linear-results.json").read_bytes())
    ranks=json.loads((folder/"shared-head/rank-check.json").read_bytes())
    rows=[]
    for key,r in data["results"].items():
        if not key.endswith("-float64"):
            continue
        name=key.removesuffix("-float64")
        a,b=r["panels"]["rfc"],r["panels"]["python"]
        rows.append([name,ranks[name]["rank"],a["exact_files"],b["exact_files"],
                    f"{a['tv_mean']:.6f}",f"{b['tv_mean']:.6f}",int(r["versus_target"]["unequal_fp32_bits"])])
    table("Fitted shared output heads on the LFM trunk",
          ["Change","Rank","Matching RFC docs/6","Matching off-fit docs/6","RFC TV","Off-fit TV","Unequal target FP32 words"],rows)
    test=load("paired_purchases","publisher-forecast/replay.py")
    stats=test.replay()
    assert stats==json.loads((folder/"publisher-forecast/summary.json").read_bytes())
    rows=[]
    for n,study in stats["families"].items():
        c=study["coverage"]
        o=study["classification"]["teacher"]
        rows.append([n,c["always_pure"],c["always_mixed"],c["teacher"],c["chronological"],o["TP"],o["FP"],o["FN"],o["TN"]])
    table("Registered acquisition forecast, 12 documents and 48 pairs per library",
          ["Reference","Pure","Mixed","Selected","Chronological","TP","FP","FN","TN"],rows)
    table("Live four-pair services, sums of twelve per-document median seconds",
          ["Reference","Direct","Pure","Selected","Mixed","Pure calls","Selected calls"],
          [[n,*(f"{v['seconds'][k]:.4f}" for k in ("direct","pure","teacher","mixed")),
            v["teacher_calls"]["pure"],v["teacher_calls"]["teacher"]] for n,v in stats["cost"].items()])
    blocks=load("sharp_paired_batches","single-probe-rosters/replay.py")
    output=blocks.calculate()
    saved=json.loads((folder/"single-probe-rosters/endpoints.json").read_bytes())
    assert json.loads(json.dumps(output))==saved
    blocks.report(output)
    wall=load("decision_only_service","batch-reader/replay.py").replay()
    table("Decision-only Gemma: median of three actual end-to-end timings (s)",
          ["Panel/job","Direct","Pure/screen","Mixed/screen","Native/screen","Pure/full","Mixed/full","Native/full"],
          [[key,*(f"{group[m]['elapsed_s']:.3f}" for m in ("direct","pure/screen","mixed/screen","native/screen",
                                                             "pure/full","mixed/full","native/full"))]
           for key,group in wall.items()])
