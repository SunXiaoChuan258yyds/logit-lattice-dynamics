"""Run two actually separate local menu services over identical signed arrays; report all four paired repetitions."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
import os
import platform
import statistics
import sys
from time import perf_counter,process_time,time

from plan import HERE,RAW,CROSS,MENUS,read,freeze,file_hash
from predict import indexes,candidates,count_session,meter,kernel
from native_reveal import locked_predictions,oracle

def hostload():
    try:
        import psutil
    except ImportError:return dict(load="unavailable")
    return dict(cpu_percent=psutil.cpu_percent(.2),available_memory=psutil.virtual_memory().available)

def stage(blocks,plan):
    source=read(HERE/"teacher.json")["captured"];out=RAW/"staged-literal";out.mkdir(exist_ok=True)
    manifest={};cost=dict(read_bytes=0,write_bytes=0,read_calls=0,write_calls=0)
    start=perf_counter();cpu=process_time()
    for c in blocks:
        js=plan["frames"][str(c)]["positions"];data=bytearray();items=[]
        for s in sorted((s for s in source if s["chunk"]==c),key=lambda s:s["start"]):
            blob=(RAW/"teacher"/s["file"]).read_bytes();assert sha256(blob).hexdigest()==s["sha256"]
            cost["read_bytes"]+=len(blob);cost["read_calls"]+=1;data.extend(blob);items.extend(range(s["start"],s["start"]+4))
        assert items==js and len(data)==32*496648
        dest=out/f"{c}.native"
        if dest.exists():assert file_hash(dest)==sha256(data).hexdigest()
        else:
            with dest.open("xb") as fp:fp.write(data)
            cost["write_bytes"]+=len(data);cost["write_calls"]+=1
        manifest[c]=dict(path=dest,sha=sha256(data).hexdigest())
    cost.update(wall=perf_counter()-start,cpu=process_time()-cpu)
    return manifest,cost

def execute(mode,session,blocks,plan,public,signed,raw,targets,machine,norm):
    charge=meter();answers={};menu_indices=(0,1,2) if session=="april" else (3,)
    names=list(dict.fromkeys(n for i in menu_indices for n in MENUS[i]))
    start=perf_counter();cpu=process_time()
    for c in blocks:
        js=plan["frames"][str(c)]["positions"];a=candidates(names,c,signed,charge)
        if mode=="A":
            data=count_session(c,js,plan["teacher"]["sha256"],menu_indices,public,a,norm,charge)
            answers[str(c)]={i:item["operational"] for i,item in data.items()}
        else:
            blob=raw[c]["path"].read_bytes();assert sha256(blob).hexdigest()==raw[c]["sha"]
            charge["teacher_bytes"]+=len(blob);charge["teacher_opens"]+=1
            loss={name:F(0) for name in names}
            for i,j in enumerate(js):
                row=memoryview(blob)[i*496648:(i+1)*496648];t=targets[c,j]
                for name in names:loss[name]+=F(machine.score(a[name][i],row,t)["kld"])
            answers[str(c)]={str(i):min(MENUS[i],key=lambda n:(loss[n],n)) for i in menu_indices}
    # Both services return the same payload type. Full intervals from the count service also stay in the formal predictions.
    output=json.dumps(answers,sort_keys=True,separators=(",",":")).encode()
    (RAW/"session-response.json").write_bytes(output)
    charge.update(response_bytes=len(output),response_writes=1)
    return dict(session=session,mode=mode,wall=perf_counter()-start,cpu=process_time()-cpu,charge=charge,
                answers=answers,response_sha256=sha256(output).hexdigest())

def main():
    dest=HERE/"timing.json"
    if dest.exists():print("First timed crossover preserved.");return
    revision=locked_predictions();revealed=read(HERE/"results.json");meta=read(HERE/"reveal.json")
    plan,public,signed=indexes();blocks=plan["blocks"][:4]
    targets={(c,j):t for c,j,t in meta["rows"] if c in blocks}
    staged,staging=stage(blocks,plan)
    trials=[];machine_setup=perf_counter();machine_cpu=process_time()
    with oracle.compiled_oracle() as machine,kernel() as (_,norm,_):
        setup=dict(wall=perf_counter()-machine_setup,cpu=process_time()-machine_cpu)
        def measure(mode):
            return [execute(mode,session,blocks,plan,public,signed,staged,targets,machine,norm) for session in ("april","october")]
        warm={m:measure(m) for m in ("A","B")}
        for rep,order in enumerate(plan["timing_order"]):
            load=hostload();started=time();runs={}
            for m in order:runs[m]=measure(m)
            trials.append(dict(repetition=rep+1,order=order,start_unix=started,host_before=load,host_after=hostload(),runs=runs))
    # Check both system's answers on every repetition, even where the exact and cautious decisions differ.
    lookup={b["chunk"]:b for b in revealed["blocks"]}
    for runs in [warm]+[t["runs"] for t in trials]:
        for mode,sessions in runs.items():
            for s in sessions:
                for c,choices in s["answers"].items():
                    for i,choice in choices.items():
                        row=lookup[int(c)]["menus"][int(i)]
                        assert choice==(row["policies"]["operational"] if mode=="A" else row["optimum"])
                other=next(x for x in runs["A" if mode=="B" else "B"] if x["session"]==s["session"])
                assert s["charge"]["candidate_bytes"]==other["charge"]["candidate_bytes"]
    excess={}
    for metric in ("wall","cpu"):
        excess[metric]=[sum(s[metric] for s in t["runs"]["B"])-sum(s[metric] for s in t["runs"]["A"]) for t in trials]
    out=dict(meaning=dict(A="certified count buyer",B="exact native"),prediction_commit=revision,blocks=blocks,
             native_input="One contiguous 32-row literal native input per block, consolidated from eight original ranges. Both systems use the prebound token table and target IDs. Candidate arrays are hashed and fully read once per block/candidate/session by both systems.",
             charges="Logical file payloads of actual Python reads/writes; warm operating-system caches. A positive difference B minus A is a saving by A.",
             environment=read(CROSS/"environment.json"),current_python=sys.version,current_platform=platform.platform(),
             setup=setup,staging=staging,warmup=warm,trials=trials,paired_differences=excess,
             median_difference={k:statistics.median(v) for k,v in excess.items()})
    freeze(dest,out);print(out["median_difference"],flush=True)
if __name__=="__main__":main()
