"""Publish small cost receipts and a digest index of the exact offline replay payload."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
from platform import platform,processor
from statistics import median


HERE=Path(__file__).resolve().parent
BASE=HERE.parents[3]


def read(p):return json.loads(p.read_bytes())


def save(p,obj):p.write_bytes((json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode())


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()


def date(sec):return datetime.fromtimestamp(sec,timezone.utc).isoformat()


def main(work):
    model_times=read(work/"capture-times.json")
    packs=read(work/"packet-production.json")
    indices=read(HERE/"inputs.json"); pred=read(HERE/"predictions.json"); res=read(HERE/"results.json")
    pre=read(HERE/"preflight.json");names=pre["names"]
    records={}
    def track(p,expected=None):
        h=sha(p);key=p.relative_to(work).as_posix()
        if expected and h!=expected:raise ValueError(key+" changed")
        records[key]={"bytes":p.stat().st_size,"sha256":h}
    track(work/"tokens.npy",pre["tokens_sha256"])
    weight_time=[];wbytes=0
    for x in indices["catalog"]:
        if x["role"] in ("candidate","reference"):
            p=work/"weights"/(x["id"]+".gguf");track(p,x["sha256"])
            stat=p.stat();weight_time.append((stat.st_ctime,stat.st_mtime))
            wbytes+=stat.st_size
    for panel,v in pred["panels"].items():
        p=work/panel;man=read(p/"native/packet-manifest.json");cell=man["cells"]["simplewiki"]
        track(p/"meta.json",v["meta_sha256"]);track(p/"qeval.bin",v["qeval"]["packet_sha256"])
        track(p/"native/packet-manifest.json",v["native_manifest_sha256"])
        for k in ("native","progressive"):track(p/"native"/cell[k+"_file"],cell[k+"_sha256"])
        track(p/"teacher.npy",man["teacher_sha256"])
        for n,h in v["candidate_sha256"].items():track(p/(n+".npy"),h)
    for fn in ("forward-attempts.jsonl","capture-times.json","packet-production.json",
               "full-audit-wall-seconds.txt","fetch_teacher_ranges.py","fetch-teacher-ranges.json","fetch.log","fetch-ranges.log"):
        track(work/fn)
    t=[json.loads(x) for x in (work/"forward-attempts.jsonl").read_text().splitlines()]
    distinct=len(set(tuple(x) for x in t))
    if not (distinct==96*(len(names)+1)<=len(t)<=672):raise ValueError("Forward journal does not match the registration")
    start=min(x[0] for x in weight_time);stop=max(x[1] for x in weight_time)
    shared=work.parent
    dependencies=["prospective-corpus/simple.parquet","prospective-corpus/qeval-source.py"]+[
        "native-cache/bin/"+k for k in ("llama.dll","ggml.dll","ggml-base.dll","ggml-cpu-alderlake.dll","ggml-rpc.dll")]
    disk={x["id"]:x["bytes"] for x in indices["catalog"] if x["role"]=="candidate"}
    runtime={"platform":platform(),"processor":processor(),"cpu_threads_native":4,
             "shared_external_dependencies":{k:{"bytes":(shared/k).stat().st_size,"sha256":sha(shared/k)} for k in dependencies},
             "model_files_bytes":wbytes,"model_download_first_local_file_utc":date(start),
             "model_last_write_utc":date(stop),"model_acquisition_elapsed_seconds":stop-start,
             "acquisition_clock":"Filesystem timestamp span; includes network pauses and resumed requests. Network retransmitted bytes unmeasured.",
             "attempted_forwards":len(t),"unique_model_documents":distinct,"tokens":128*len(t),
             "full_audit_seconds":float((work/"full-audit-wall-seconds.txt").read_text()),
             "capture_seconds":{n:v["seconds"] for n,v in model_times["models"].items()},
             "capture_peak_process_bytes":model_times["process_peak_bytes"],"production":packs,
             "online_totals":res["total_seconds"],"deployed_files":{k:{"choice":q["outcomes"]["primary_pick"],
                         "model_bytes":disk.get(q["outcomes"]["primary_pick"]),
                         "free_default_tmp_bytes":536870912-disk[q["outcomes"]["primary_pick"]] if q["outcomes"]["primary_pick"] else None}
                         for k,q in res["panels"].items()},
             "rates_are_descriptive":"Eight contiguous panels from one fixed corpus. Positions share articles; all panels share teacher and candidates.",
             "median_panel_seconds":{k:median([q["outcomes"]["seconds"][k] for q in res["panels"].values()]) for k in res["total_seconds"]}}
    save(HERE/"costs.json",runtime)
    save(HERE/"raw-index.json",{"files":records,"total_bytes":sum(r["bytes"] for r in records.values())})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--work",type=Path,default=BASE/"tiny-deployment")
    main(p.parse_args().work)

