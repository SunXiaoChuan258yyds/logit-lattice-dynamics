"""Recompute end-to-end prices of all seven certified policies."""
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def summarize(raw):
    assert raw["complete"] and len(raw["jobs"])==12
    groups = defaultdict(list)
    seen=set()
    for job in raw["jobs"]:
        key=(job["panel"],job["request"],job["repeat"])
        assert key not in seen
        seen.add(key)
        candidates=math.fsum(job["common"][n]["wall_s"] for n in job["names"])
        parts=job["common"]["partitions"]["wall_s"]
        for name,service in job["methods"].items():
            stages=service["stages"]
            calls=int("teacher" in stages)+int("fallback_teacher" in stages)
            assert calls==int(name=="direct" or bool(service["unresolved"]))
            assert ("fallback_score" in stages)==bool(service["unresolved"])
            reader_only=math.fsum(v["wall_s"] for v in stages.values())
            row=dict(candidate_s=candidates,partition_s=parts,reader_s=reader_only,
                     elapsed_s=candidates+parts+reader_only,calls=calls,
                     unresolved=len(service["unresolved"]))
            if "screened" in service:
                row.update(screened=service["screened"],refined_pairs=service["refined_pairs"])
            groups[(key[0]+"/"+key[1],name)].append(row)
    out={}
    for (cell,name),runs in sorted(groups.items()):
        assert len(runs)==3
        out.setdefault(cell,{})[name]={k:median([r[k] for r in runs]) for k in runs[0]}
        out[cell][name]["range_s"]=[min(r["elapsed_s"] for r in runs),max(r["elapsed_s"] for r in runs)]
    return out


def replay():
    return summarize(json.loads((HERE/"measured.json").read_bytes()))


if __name__=="__main__":
    for cell,methods in replay().items():
        for name,v in methods.items():
            print(cell,name,f"{v['elapsed_s']:.4f}",f"{v['reader_s']:.4f}",v["calls"],v.get("screened","-"))
