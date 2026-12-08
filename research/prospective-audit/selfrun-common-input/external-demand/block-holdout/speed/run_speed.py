"""Development checks and a once-only, six-order local service comparison on the registered held-out timing blocks."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
from statistics import median
import struct
import sys
from time import perf_counter,process_time,time

from compiled import HERE,np,load_kernel
from score import STUDY,RAW,MENUS,unpack_count,calculate,sparse_record,active_rows,native
from plan import read,freeze
from predict import indexes,filename
from analyze import scores
from block_benchmark import hostload

def load_candidates(c,names,signed,charge):
    out={}
    for name in names:
        blob=filename(name,c).read_bytes();charge["candidate_bytes"]+=len(blob);charge["candidate_opens"]+=1
        r=signed[name,c];assert sha256(blob).hexdigest()==r["sha256"] and len(blob)==r["bytes"]
        stream=io.BytesIO(blob);v=np.lib.format.read_magic(stream)
        if v==(1,0):shape,fort,dtype=np.lib.format.read_array_header_1_0(stream)
        else:raise ValueError("Unexpected NPY version")
        if shape!=(32,248320) or fort or dtype!="<f4" or stream.tell()+32*248320*4!=len(blob):raise ValueError("Unexpected candidate frame")
        out[name]=np.frombuffer(blob,"<f4",offset=stream.tell()).reshape(shape)
    return out

def stage(blocks,plan,targets,dll,crt):
    teacher=read(STUDY/"teacher.json")["captured"];directory=RAW/"speed-inputs";directory.mkdir(exist_ok=True)
    stages={};cost={}
    for c in blocks:
        js=plan["frames"][str(c)]["positions"];ys=[targets[c,j] for j in js]
        nativepath=directory/f"{c}.native";compact=directory/f"{c}.sparse"
        # Each formal subset is prepared once before the crossover. A persisted file is checked on a repeated development call.
        rawrows=[];order=[];t0=perf_counter();p0=process_time();read_bytes=0
        for s in sorted((x for x in teacher if x["chunk"]==c),key=lambda x:x["start"]):
            data=(RAW/"teacher"/s["file"]).read_bytes();read_bytes+=len(data)
            assert sha256(data).hexdigest()==s["sha256"]
            rawrows.append(data);order.extend(range(s["start"],s["start"]+4))
        assert js==order
        literal=b"".join(rawrows)
        if nativepath.exists():assert nativepath.read_bytes()==literal
        else:nativepath.write_bytes(literal)
        prepare=dict(source_read_bytes=read_bytes,source_read_opens=len(rawrows),bytes=len(literal),wall=perf_counter()-t0,cpu=process_time()-p0)
        t0=perf_counter();p0=process_time()
        # Actually open the paid literal on disk for each compact build, once per block.
        source=nativepath.read_bytes();sp=sparse_record(source,c,js,ys,plan["teacher"]["sha256"],dll,crt)
        if compact.exists():assert compact.read_bytes()==sp
        else:compact.write_bytes(sp)
        cost[str(c)]=dict(staging=prepare,compact_build=dict(source_read_bytes=len(source),output_bytes=len(sp),wall=perf_counter()-t0,cpu=process_time()-p0))
        stages[c]=(nativepath,sha256(literal).hexdigest(),compact,sha256(sp).hexdigest())
    return stages,cost

def execute(mode,session,blocks,plan,public,signed,targets,stages,dll,crt):
    charge=Counter();out={};proof={};actual={};fall=0
    menus=(0,1,2) if session=="april" else (3,)
    names=list(dict.fromkeys(a for i in menus for a in MENUS[i]))
    t0=perf_counter();p0=process_time()
    for c in blocks:
        js=plan["frames"][str(c)]["positions"];ys=[targets[c,j] for j in js];source=plan["teacher"]["sha256"]
        arrays=load_candidates(c,names,signed,charge)
        if mode=="A":
            blob=(STUDY/"messages"/f"{c}.qcert").read_bytes()
            rows,top=unpack_count(blob,c,js,source,dll)
            chosen,pairs,ff=calculate(rows,top,arrays,js,menus,public,len(blob),dll,crt);proof[c]=pairs;fall+=ff
        else:
            offset=0 if mode=="B" else 2
            path,sha=stages[c][offset:offset+2];blob=path.read_bytes()
            if sha256(blob).hexdigest()!=sha:raise ValueError("Existing model-independent native file changed")
            rows=active_rows(blob,mode,c,js,ys,source,dll,crt)
            chosen,kld=native(rows,arrays,menus,dll,crt);actual[c]=kld
        charge["teacher_bytes"]+=len(blob);charge["teacher_opens"]+=1
        out[str(c)]=chosen
    response=json.dumps(out,sort_keys=True,separators=(",",":")).encode()
    (RAW/"speed-response.json").write_bytes(response);charge["response_bytes"]+=len(response);charge["response_writes"]+=1
    measured=dict(session=session,wall=perf_counter()-t0,cpu=process_time()-p0,charge=dict(charge),output_sha256=sha256(response).hexdigest(),integer_fallbacks=fall)
    return measured,out,proof,actual

def verify(mode,session,blocks,plan,outputs,pred,truth):
    measured,choices,proof,values=outputs
    menus=(0,1,2) if session=="april" else (3,)
    count=0
    for c in blocks:
        if mode=="A":
            for idx in menus:
                record=pred[str(c)][str(idx)]
                assert choices[str(c)][str(idx)]==record["operational"]
                for k,p in record["pairs"].items():
                    assert proof[c][k]==[p[z] for z in ("point","lo","hi","machine")],(c,k,proof[c][k],p)
                    count+=1
        else:
            js=plan["frames"][str(c)]["positions"]
            for name,vals in values[c].items():
                assert all(struct.pack("<d",v)==struct.pack("<d",float(truth[c,j][name])) for j,v in zip(js,vals))
                count+=len(vals)
            for idx in menus:
                assert choices[str(c)][str(idx)]==min(MENUS[idx],key=lambda a:(sum(truth[c,j][a] for j in js),a))
    return count

def run(development):
    path=HERE/("development.json" if development else "timing.json")
    if path.exists():print("First receipt retained",path.name);return
    plan,public,signed=indexes()
    blocks=plan["blocks"][:4] if development else plan["blocks"][-4:]
    pred=read(STUDY/"predictions.json")["blocks"];truth=scores()
    targets={(c,j):t for c,j,t in read(STUDY/"reveal.json")["rows"] if c in blocks}
    trials=[];checks=Counter();checksums={};response_hashes={}
    with load_kernel() as (dll,crt,meta):
        stages,cost=stage(blocks,plan,targets,dll,crt)
        for c,(pa,sa,pb,sb) in stages.items():checksums[c]=dict(literal=sa,compact=sb)
        for rep,order in enumerate(["ABC"] if development else ["ABC","ABC","BCA","CAB","ACB","CBA","BAC"]):
            runs={};load=hostload()
            retained={}
            # Runtime ends inside execute, prior to all native-score/previous-interval verification traversals.
            for mode in order:
                outcomes=[execute(mode,s,blocks,plan,public,signed,targets,stages,dll,crt) for s in ("april","october")]
                runs[mode]=[v[0] for v in outcomes];retained[mode]=outcomes
            for mode,outcomes in retained.items():
                for session,outputs in zip(("april","october"),outcomes):
                    checks[mode]+=verify(mode,session,blocks,plan,outputs,pred,truth)
                    for q in order:
                        other=next(s for s in runs[q] if s["session"]==session)
                        assert outputs[0]["charge"]["candidate_bytes"]==other["charge"]["candidate_bytes"]
            trials.append(dict(index=rep,order=order,host_before=load,host_after=hostload(),runs=runs))
            print("checked",rep,order,flush=True)
    freeze(path,dict(registration="12447f5",stage="development" if development else "post-disclosure timing",blocks=blocks,
                     first_trial_is_warmup=not development,compiler=meta,charges_before_service=cost,inputs=checksums,
                     checks=dict(checks),charge_scope="Actual logical file payloads. Common model and token metadata bound outside timed requests. Windows warm cache.",
                     trials=trials,platform=platform.platform()))
if __name__=="__main__":
    if sys.argv[1:] not in (["dev"],["timing"]):raise SystemExit("Use dev or timing")
    run(sys.argv[1]=="dev")
