"""Replay both measured scoring implementations on both frozen panels in a single exclusive window."""
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import textwrap

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import compare as new
import benchmark as old
import numpy as np

OLD_SHA="6d8212b7c467c99d786a5f9210a74614730b287ae173508df58abf4e682c4f3a"
NEW_SHA="7b421feb4f939e21a54706f08ce79681eb8ddfe8c543eb95887742dece9b99e1"
REGISTRATION="de0878046e5b6fc37e06a7a69c8fd1095743f9be"
SEED=28470148


def legacy_scorer():
    data=(new.CROSS/"benchmark.py").read_bytes()
    assert sha256(data).hexdigest()==OLD_SHA
    source=data.decode("utf8")
    begin=source.index("                        start,cs=perf_counter(),process_time()")
    end=source.index("                        for n,j,found in ran:",begin)
    snippet=textwrap.dedent(source[begin:end])
    code="def call(mode,reuse,paths,jj,targets,zs,names,oracle,v):\n"+textwrap.indent(snippet,"    ")
    code+="    return ran,wall,cpu,single_client_s\n"
    globals_=dict(vars(old))
    exec(compile(code,"<original benchmark.py timed reader loop>","exec"),globals_)
    return globals_["call"],new.digest(snippet.encode())


def legacy_run(call,oracle,scope,c,pp,targets,arrays,truth,v,outdir,rng,history):
    # The writer and scorer both receive the original row layout and original byte contents.
    real=old.RAW
    old.RAW=scope
    result=[]
    try:
        modes=["raw","service"]
        rng.shuffle(modes)
        for mode in modes:
            writer=old.writer_bench(outdir,c,pp,targets,v,mode)
            paths=[scope/"packets"/str(c)/f"{p}.{mode}" for p in pp]
            for path in paths:path.read_bytes()
            readers=["separate","shared"]
            rng.shuffle(readers)
            for reuse in readers:
                ran,wall,cpu,clients=call(mode,reuse,paths,pp,targets,arrays,new.NAMES6,oracle,v)
                values=np.array([[z[k] for k in new.NAMES] for _,_,z in ran],dtype="<f8")
                assert values.tobytes()==truth
                history.append(["legacy",mode,reuse])
                result.append(dict(mode=mode,reuse=reuse,writer_wall_s=writer["wall_s"],writer_cpu_s=writer["cpu_s"],
                                   reader_wall_s=wall,reader_cpu_s=cpu,client_wall_s=clients))
    finally:
        old.RAW=real
    return result


def measure():
    assert __debug__ and new.digest((HERE.parent/"compare.py").read_bytes())==NEW_SHA
    cpu=new.affinity()
    frame=new.read("ranges.json")
    c0=147
    pp1=new.panel(frame)
    frames={"distributed":[(c,frame["sample"][str(c)]) for c in frame["chunks"]],
            "within":[(c0,pp) for pp in pp1]}
    native={(r["chunk"],r["position"]):r["native_sha256"] for r in new.read("encoded.json")["selected_rows"]}
    wires={(r["chunk"],r["position"]):r["sha256"] for r in new.read("service-records.json")["rows"]}
    models={n:new.read(f"forwards/{n}.json") for n in new.NAMES6}
    scores={n:{(r["chunk"],r["position"]):r for r in new.read(f"scores/{n}.json")["rows"]} for n in new.NAMES6}
    header=(new.RAW/"header.bin").read_bytes()
    assert new.digest(header)==frame["header_sha256"]
    tokens=np.frombuffer(header,dtype="<i4",offset=20).reshape(frame["total_chunks"],frame["context"])
    v,stride=frame["vocabulary"],frame["row_bytes"]
    score_old,snippet_sha=legacy_scorer()
    rng=random.Random(SEED)
    histories=[]
    metadata={}
    newer=[]
    older=[]
    with new.exclusive(),new.compiled_oracle() as oracle,TemporaryDirectory(prefix="crossover-",dir=new.RAW) as scratch:
        tmp=Path(scratch)
        output=tmp/"legacy-out";output.mkdir()
        busy0=new.system_cpu()
        for rep in range(3):
            panels=[(name,i) for name in ("distributed","within") for i in range(16)]
            rng.shuffle(panels)
            for name,i in panels:
                cp,pp=frames[name][i]
                key=f"{name}/{i}"
                alias=f"{name}-{i}"
                # The stable reader takes an explicit list of physical spans. Only the shard lookup changes by chunk.
                addresses_frame=dict(frame,segments=[dict(s,chunk=147) for s in frame["segments"] if s["chunk"]==cp])
                spans=new.spans(pp,addresses_frame)
                raw=new.raw_read(spans,stride)
                assert [new.digest(x) for x in raw]==[native[cp,p] for p in pp]
                targets=[int(tokens[cp,p+1]) for p in pp]
                original_dir=new.RAW/"packets"/str(cp)
                packets=[(original_dir/f"{p}.service").read_bytes() for p in pp]
                assert [new.digest(x) for x in packets]==[wires[cp,p] for p in pp]
                assert packets==[new.service_pack(x,t,v) for x,t in zip(raw,targets)]
                physical=new.RAW
                if not all((original_dir/f"{p}.raw").is_file() for p in pp):
                    physical=tmp/"legacy-source"/alias
                    subset=physical/"packets"/str(cp)
                    if rep==0:
                        subset.mkdir(parents=True)
                        for p,x,w in zip(pp,raw,packets):
                            (subset/f"{p}.raw").write_bytes(x)
                            (subset/f"{p}.service").write_bytes(w)
                source_dir=physical/"packets"/str(cp)
                assert [(source_dir/f"{p}.raw").read_bytes() for p in pp]==raw
                assert [(source_dir/f"{p}.service").read_bytes() for p in pp]==packets
                arr={}
                fingerprints={}
                for n in new.NAMES6:
                    rec,=[x for x in models[n]["arrays"] if x["chunk"]==cp]
                    a=np.load(new.RAW/"candidate-rows"/n/rec["file"],allow_pickle=False,mmap_mode="r")
                    assert list(a.shape)==rec["shape"] and a.dtype==np.dtype("<f4")
                    arr[n]=[a[rec["positions"].index(p)].copy() for p in pp]
                    assert all(np.isfinite(z).all() for z in arr[n])
                    fingerprints[n]=dict(array_sha256_from_frozen_forward=rec["sha256"],rows=[new.digest(z.tobytes()) for z in arr[n]])
                truth=np.array([[[scores[n][cp,p][k] for k in new.NAMES] for p in pp] for n in new.NAMES6],dtype="<f8").tobytes()
                service=new.container(packets)
                paid=tmp/f"paid-{alias}.bin"
                if rep==0:
                    paid.write_bytes(service)
                    metadata[key]=dict(chunk=cp,positions=pp,shards=len(spans),service_bytes=len(service),
                        candidate_fingerprints=fingerprints,expected_scores_sha256=new.digest(truth),
                        raw_source="existing row files" if physical==new.RAW else "verified temporary per-row layout")
                assert paid.read_bytes()==service
                block=(spans,[[a.ctypes.data for a in arr[n]] for n in new.NAMES6],targets,len(service),truth)
                implementations=["legacy","new"]
                rng.shuffle(implementations)
                history=[]
                for impl in implementations:
                    if impl=="legacy":
                        records=legacy_run(score_old,oracle,physical,cp,pp,targets,arr,truth,v,output,rng,history)
                        older.extend(dict(panel=key,repeat=rep,**x) for x in records)
                    else:
                        patterns=list(new.PATTERNS)
                        rng.shuffle(patterns)
                        for pattern in patterns:
                            modes=list(new.MODES)
                            rng.shuffle(modes)
                            for mode in modes:
                                new.raw_read(spans,stride)
                                assert paid.read_bytes()==service
                                bought=tmp/f"fresh-{rep}-{alias}-{pattern}.bin"
                                times=new.measure(mode,pattern,block,oracle,v,stride,(bought,paid))
                                if mode=="purchase":
                                    assert bought.read_bytes()==service
                                    bought.unlink()
                                history.append(["new",pattern,mode])
                                newer.append(dict(panel=key,repeat=rep,pattern=pattern,method=mode,batches=times))
                histories.append(dict(panel=key,repeat=rep,order=history))
            print("crossover repetition",rep+1,"of 3 completed",flush=True)
        busy1=new.system_cpu()
        busy=(busy1[0]-busy0[0])/(busy1[1]-busy0[1])
        return dict(registration=REGISTRATION,seed=SEED,logical_cpu=cpu,host_busy_fraction=busy,oracle=oracle.metadata,
              implementations={"legacy_sha256":OLD_SHA,"legacy_reader_loop_sha256":snippet_sha,"new_sha256":NEW_SHA},
              candidate_order=new.NAMES6,panel_bindings=metadata,schedule=histories,legacy=older,new=newer)


if __name__=="__main__":
    result=measure()
    with (HERE/"measured.json").open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,separators=(",",":"),allow_nan=False)
        f.write("\n")
