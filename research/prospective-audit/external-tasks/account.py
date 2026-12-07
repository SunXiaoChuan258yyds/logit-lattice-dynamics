"""Index actual replay files and time receipts, keeping literary source text at its publisher."""
import argparse
import platform
from statistics import median
from common import *


def run(work):
    inv=read(HERE/"inputs.json");cap=read(work/"capture.json");pre=read(HERE/"preflight.json")
    pred=read(HERE/"predictions.json");res=read(HERE/"results.json");prod=read(work/"production.json")
    transport=read(work/"transport.json");items=selected(); files={}
    def add(p,expected=None):
        key=p.relative_to(work).as_posix()
        if key in files:return
        h=sha(p)
        if expected is not None and h!=expected:raise ValueError("Verified file changed "+str(p))
        files[key]={"bytes":p.stat().st_size,"sha256":h}
    last=[]; totals={"weights":0,"model_arrays":0,"public_packets":0,"premium_arrays":0}
    for name,v in items.items():
        path=work/"weights"/(name+".gguf")
        if path.exists():
            add(path,v["sha256"]);totals["weights"]+=path.stat().st_size;last.append(path.stat().st_mtime)
    docs=inv["dataset"]["documents"];boundary={}
    for name,m in cap["models"].items():
        if m["alias_of"]:continue
        fam=items[name]["family"];seq=read(work/fam/"tokens.json")
        boundary[fam]={"aligned":sum(d["aligned"] for d in seq),"min_context_tokens":min(len(d["context"]) for d in seq),
                      "max_context_tokens":max(len(d["context"]) for d in seq),"target_tokens":sum(len(d["full"])-len(d["context"]) for d in seq if d["aligned"]),
                      "context_tokens":sum(len(d["context"]) for d in seq),"full_forward_tokens":sum(len(d["full"]) if d["aligned"] else len(d["context"]) for d in seq)}
        for doc,h in zip(docs,m["array_sha256"]):
            path=work/fam/"capture"/name/(str(doc["index"])+".npy");add(path,h);totals["model_arrays"]+=path.stat().st_size
    family_cost={}
    for fam,tr in prod["families"].items():
        by_scope={}
        for sid,_,_ in frames():
            folder=work/fam/"packets"/sid;scope=tr["scopes"][sid];m=read(folder/"manifest.json")
            add(folder/"manifest.json",scope["manifest_sha256"]);add(folder/"meta.json",m["meta"])
            for fname,k in (("native.bin","native_sha256"),("qeval.bin","qeval_sha256"),("prefix.bin",None)):
                path=folder/fname;add(path,m.get(k));totals["public_packets"]+=path.stat().st_size
            path=work/fam/"escrow"/(sid+".npy");add(path,scope["escrow_sha256"]);totals["premium_arrays"]+=path.stat().st_size
            by_scope[sid]={"qeval":(folder/"qeval.bin").stat().st_size,"native":(folder/"native.bin").stat().st_size,
                           "prefix_file":(folder/"prefix.bin").stat().st_size,"premium":path.stat().st_size}
        family_cost[fam]=by_scope
    for name in ("forward-attempts.jsonl","capture.json","capture-binding.json","production.json","transport.json","download.log"):
        if (work/name).exists():add(work/name)
    save(HERE/"raw-index.json",{"files":files,"total_bytes":sum(v["bytes"] for v in files.values()),
          "omitted_source_text":{"url":inv["dataset"]["url"],"sha256":inv["dataset"]["sha256"],"bytes":(work/"lambada.parquet").stat().st_size,
                 "regenerate":"inventory.py retrieves the public source file. capture.py audit recreates each private native token sequence without inference."}})
    scenario={}
    for sid in ("primary","secondary"):
        rows=[v for t in res["tasks"].values() if t["status"]=="ok" for key,v in t["scopes"].items() if (key=="primary")== (sid=="primary")]
        scenario[sid]={"complete":len(rows),"policy_totals":res["summary"][sid],
                       "median_seconds":{k:median([r["outcomes"]["seconds"][k] for r in rows]) for k in ("qeval_only","primary","maximum","direct","stock_only")} if rows else {}}
    attempts=[__import__("json").loads(x) for x in (work/"forward-attempts.jsonl").read_text().splitlines()]
    assert len(attempts)==len({tuple(x) for x in attempts})==cap["total_attempts"]<=960
    save(HERE/"costs.json",{"platform":platform.platform(),"processor":platform.processor(),"cpu_threads_native":4,
        "model_capture_seconds":{n:m["seconds"] for n,m in cap["models"].items()},"physical_capture_wall_sum":sum(x["seconds"] for x in cap["models"].values()),
        "acquisition_window_seconds":max(last)-transport["started_unix"] if last else None,"attempted_model_documents":len(attempts),
        "family_token_counts":boundary,"model_forward_tokens":sum(boundary[items[n]["family"]]["full_forward_tokens"] for n,m in cap["models"].items() if not m["alias_of"] and n not in cap["failures"]),
        "stored_volumes":totals,"family_packet_production":prod["families"],"cpp_writer":prod["writer"],
        "family_packet_objects":family_cost,"scenarios":scenario,
        "shared_binaries":{k:sha(work.parent/"native-cache/bin"/k) for k in ("llama.dll","ggml.dll","ggml-base.dll","ggml-cpu-alderlake.dll","ggml-rpc.dll")},
        "qeval_source":sha(work.parent/"prospective-corpus/qeval-source.py")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--work",type=Path,default=WORK)
    run(p.parse_args().work)

