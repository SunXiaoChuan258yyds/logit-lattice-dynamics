"""Measure already-owned native rows, transient conversion, and paid persistent service."""
from contextlib import contextmanager
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import struct
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns, sleep

for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
CROSS=HERE.parent
sys.path.insert(0,str(CROSS))
from acquire import RAW, PAIRS
from benchmark import system_cpu
from serving import service_pack, service_read, compiled_oracle
from native_oracle import NAMES

NAMES6=[n for pair in PAIRS for n in pair]
MODES=("direct_view","direct_copy","transient","purchase","paid")
PATTERNS={"one_batch":[list(range(6))],"three_pairs":[[0,1],[2,3],[4,5]],"six_singletons":[[i] for i in range(6)]}
SEED=28470147
REGISTERED="2dba12c4277f38c0735b1ca3492ec22cd09a1334"


def read(rel):
    return json.loads((CROSS/rel).read_bytes())


def digest(data):
    return sha256(data).hexdigest()


def affinity():
    k=C.windll.kernel32
    k.GetCurrentProcess.restype=C.c_void_p
    handle=C.c_void_p(k.GetCurrentProcess())
    mask,sysmask=C.c_size_t(),C.c_size_t()
    assert k.GetProcessAffinityMask(handle,C.byref(mask),C.byref(sysmask))
    cpu=(mask.value & -mask.value).bit_length()-1
    assert k.SetProcessAffinityMask(handle,C.c_size_t(1<<cpu))
    return cpu


@contextmanager
def exclusive():
    path=RAW/"benchmark-active.flag"
    try:
        f=path.open("x",encoding="ascii")
    except FileExistsError:
        raise RuntimeError("Another study timing flag is active: "+str(path))
    token=f"ephemeral {os.getpid()}"
    try:
        with f:f.write(token)
        sleep(8)
        yield
    finally:
        if path.read_text(encoding="ascii")==token:
            path.unlink()


def panel(frame):
    original=set(frame["sample"]["147"])
    assert original=={659,678,749,751}
    remaining=[p for p in range(384,767) if p not in original]
    assert len(remaining)==379
    blocks=[remaining[i:i+4] for i in range(0,376,4)]
    return sorted(blocks,key=lambda b:(sha256(f"ephemeral-native-qwen-v1/{b[0]}".encode()).digest(),b[0]))[:16]


def spans(positions,frame):
    groups=[]
    stride=frame["row_bytes"]
    for p in positions:
        seg,=[s for s in frame["segments"] if s["chunk"]==147 and s["first"]<=p<s["stop"]]
        path=RAW/"ranges"/seg["file"]
        offset=(p-seg["first"])*stride
        if groups and groups[-1][0]==path and groups[-1][1]+groups[-1][2]*stride==offset:
            groups[-1][2]+=1
        else:
            groups.append([path,offset,1])
    return groups


def raw_read(groups,stride):
    rows=[]
    for path,start,n in groups:
        with path.open("rb") as f:
            f.seek(start)
            data=f.read(n*stride)
        if len(data)!=n*stride:
            raise EOFError(path)
        buf=memoryview(data)
        rows.extend(buf[i:i+stride] for i in range(0,len(buf),stride))
    return rows


def container(packets):
    return struct.pack("<4I",*(len(x) for x in packets))+b"".join(packets)


def unpack_file(path,v):
    packet=path.read_bytes()
    lengths=struct.unpack_from("<4I",packet)
    offset=16
    opened=[]
    for n in lengths:
        opened.append(open_service(memoryview(packet)[offset:offset+n],v))
        offset+=n
    assert offset==len(packet)
    return opened


def open_service(payload,v):
    literal,record=service_read(payload,v)
    if literal:
        return (np.frombuffer(record,dtype="<u2"),)
    return record


def score_batch(oracle,records,candidates,targets,v,client_ids,out):
    for i in client_ids:
        for j,rec in enumerate(records):
            z=candidates[i][j]
            if len(rec)==1:
                oracle.dll.reference_score(v,z,rec[0].ctypes.data,targets[j],oracle.crt.expf,oracle.crt.log,out[i,j].ctypes.data)
            else:
                ids,lp,t,top=rec
                oracle.dll.sparse_score(v,z,len(ids),ids.ctypes.data,lp.ctypes.data,targets[j],t,top,
                                        oracle.crt.expf,oracle.crt.log,out[i,j].ctypes.data)


def measure(mode,pattern,block,oracle,v,stride,paths):
    groups,candidates,targets,wire_len,truth=block
    bought,paid=paths
    outputs=np.empty((2,6,4,12),dtype="<f8")
    timings=[]
    for visit in range(2):
        t0,c0=perf_counter_ns(),process_time_ns()
        setup_ns=setup_cpu_ns=0
        rbytes=wbytes=0
        n_raw=n_wire=0
        if mode=="purchase" and visit==0:
            raw=raw_read(groups,stride)
            # service_pack builds a bytes literal internally; supply bytes views with the registered layout.
            wire=container([service_pack(x,t,v) for x,t in zip(raw,targets)])
            with bought.open("xb") as f:
                if f.write(wire)!=wire_len: raise IOError("short service write")
            n_raw+=1
            rbytes+=4*stride
            wbytes+=len(wire)
            setup_ns,setup_cpu_ns=perf_counter_ns()-t0,process_time_ns()-c0
        for ids in PATTERNS[pattern]:
            if mode in ("purchase","paid"):
                records=unpack_file(bought if mode=="purchase" else paid,v)
                n_wire+=1
                rbytes+=wire_len
            else:
                raw=raw_read(groups,stride)
                n_raw+=1
                rbytes+=4*stride
                if mode=="transient":
                    records=[open_service(service_pack(row,t,v),v) for row,t in zip(raw,targets)]
                else:
                    views=[np.frombuffer(row,dtype="<u2") for row in raw]
                    records=[(x.copy() if mode=="direct_copy" else x,) for x in views]
            score_batch(oracle,records,candidates,targets,v,ids,outputs[visit])
        wall,cpu=perf_counter_ns()-t0,process_time_ns()-c0
        timings.append(dict(wall_ns=wall,cpu_ns=cpu,build_write_ns=setup_ns,build_write_cpu_ns=setup_cpu_ns,
                            raw_passes=n_raw,service_passes=n_wire,reference_read_bytes=rbytes,reference_write_bytes=wbytes))
    if outputs[0].tobytes()!=truth or outputs[1].tobytes()!=truth:
        raise ValueError(f"score bits differ in {mode}/{pattern}")
    return timings


def run():
    assert __debug__
    cpu=affinity()
    frame=read("ranges.json")
    v=frame["vocabulary"]
    stride=frame["row_bytes"]
    positions=panel(frame)
    header=(RAW/"header.bin").read_bytes()
    assert digest(header)==frame["header_sha256"]
    tokens=np.frombuffer(header,dtype="<i4",offset=20).reshape(frame["total_chunks"],frame["context"])[147]
    gold,models={},{}
    for name in NAMES6:
        cap=read(f"forwards/{name}.json")
        m,=[r for r in cap["arrays"] if r["chunk"]==147]
        assert m["positions"]==list(range(384,767)) and m["shape"]==[383,v]
        a=np.load(RAW/"candidate-rows"/name/m["file"],allow_pickle=False,mmap_mode="r")
        assert a.shape==(383,v) and a.dtype==np.dtype("<f4")
        models[name]=(a,m["sha256"],cap["weight"]["sha256"])
        gold[name]={r["position"]:r for r in read(f"scores/{name}.json")["rows"] if r["chunk"]==147}
    wires={r["position"]:r for r in read("service-records.json")["rows"] if r["chunk"]==147}
    native={r["position"]:r["native_sha256"] for r in read("encoded.json")["selected_rows"] if r["chunk"]==147}
    rng=random.Random(SEED)
    runs=[]
    setup={}
    with exclusive(), compiled_oracle() as oracle, TemporaryDirectory(prefix="ephemeral-",dir=RAW) as path:
        tmp=Path(path)
        busy0=system_cpu()
        for rep in range(3):
            order=list(range(len(positions)))
            rng.shuffle(order)
            for bi in order:
                pp=positions[bi]
                groups=spans(pp,frame)
                targets=[int(tokens[p+1]) for p in pp]
                # Candidate transfer is identical for every arm and outside the clocks.
                arrays=[[models[n][0][p-384].copy() for p in pp] for n in NAMES6]
                assert all(np.isfinite(z).all() for a in arrays for z in a)
                addresses=[[z.ctypes.data for z in a] for a in arrays]
                truth=np.array([[[gold[n][p][f] for f in NAMES] for p in pp] for n in NAMES6],dtype="<f8").tobytes()
                raw=raw_read(groups,stride)
                assert [digest(x) for x in raw]==[native[p] for p in pp]
                packets=[service_pack(x,t,v) for x,t in zip(raw,targets)]
                assert [digest(x) for x in packets]==[wires[p]["sha256"] for p in pp]
                registered=[(RAW/"packets"/"147"/f"{p}.service").read_bytes() for p in pp]
                assert packets==registered
                fixture=container(registered)
                paid=tmp/f"prepaid-{bi}.bin"
                if rep==0:
                    paid.write_bytes(fixture)
                    setup[str(bi)]=dict(positions=pp,raw_shard_reads=len(groups),service_container_bytes=len(fixture),
                        native_sha256=[native[p] for p in pp],wire_sha256=[wires[p]["sha256"] for p in pp],
                        candidate_row_sha256={n:[digest(z.tobytes()) for z in a] for n,a in zip(NAMES6,arrays)},
                        output_binary64_sha256=digest(truth))
                block=(groups,addresses,targets,len(fixture),truth)
                patterns=list(PATTERNS)
                rng.shuffle(patterns)
                for pattern in patterns:
                    modes=list(MODES)
                    rng.shuffle(modes)
                    for mode in modes:
                        raw_read(groups,stride)
                        assert paid.read_bytes()==fixture
                        bought=tmp/f"fresh-{rep}-{bi}-{pattern}.bin"
                        times=measure(mode,pattern,block,oracle,v,stride,(bought,paid))
                        if mode=="purchase":
                            assert bought.read_bytes()==fixture
                            bought.unlink()
                        runs.append(dict(order=len(runs),repeat=rep,block=bi,pattern=pattern,method=mode,batches=times))
            print("completed repetition",rep+1,flush=True)
        busy1=system_cpu()
        busy=(busy1[0]-busy0[0])/(busy1[1]-busy0[1])
        return dict(protocol_commit=REGISTERED,protocol_sha256=digest((HERE/"PROTOCOL.md").read_bytes()),
                    seed=SEED,affinity_logical_cpu=cpu,host_busy_fraction=busy,oracle=oracle.metadata,
                    candidate_order=NAMES6,candidate_sources={n:{"qwen_weight_sha256":x[2],"original_array_sha256_from_forward":x[1]} for n,x in models.items()},
                    fields=list(NAMES),original_chunk=147,original_rows=383,previous_timing_positions=frame["sample"]["147"],
                    blocks=setup,registered_writer_sha256=digest((CROSS/"serving.py").read_bytes()),runs=runs)


if __name__=="__main__":
    result=run()
    with (HERE/"measured.json").open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,separators=(",",":"),allow_nan=False)
        f.write("\n")
