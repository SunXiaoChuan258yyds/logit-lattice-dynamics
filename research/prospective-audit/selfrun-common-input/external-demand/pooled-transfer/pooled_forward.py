"""Evaluate each pinned GGUF one model/context at a time, keeping only row hashes and native scored fields."""
from hashlib import sha256
import ctypes as C
import gzip
import json
import os
from pathlib import Path
import struct
import sys
from time import perf_counter,process_time,time,sleep

from draw_panel import HERE,BLOCK,ROOT,CROSS,DEPOT,OCT,NAMES,V,read,freeze,file_hash
from pooled_fetch import RAW,STORE,W,restore
sys.path.insert(0,str(CROSS))
from forward import Batch,Model,Runtime,np,load_frame
sys.path.insert(0,str(CROSS.parent/"native-sufficiency"))
import native_oracle as oracle

def sample_load():
    try:
        import psutil
        return dict(load_percent=psutil.cpu_percent(.2),memory_available=psutil.virtual_memory().available,
                    logical_processors=psutil.cpu_count(),timestamp=time())
    except ImportError:
        k=C.windll.kernel32
        def cpu_times():
            values=[C.c_ulonglong() for _ in range(3)]
            if not k.GetSystemTimes(*(C.byref(x) for x in values)):raise OSError("GetSystemTimes failed")
            return tuple(x.value for x in values)
        first=cpu_times();sleep(.2);last=cpu_times()
        idle,kern,user=(b-a for a,b in zip(first,last))
        class Memory(C.Structure):
            _fields_=[("length",C.c_uint32),("load",C.c_uint32)]+[(key,C.c_ulonglong) for key in
                    ("total_physical","available_physical","total_page","available_page","total_virtual","available_virtual","extended")]
        mem=Memory();mem.length=C.sizeof(mem)
        if not k.GlobalMemoryStatusEx(C.byref(mem)):raise OSError("GlobalMemoryStatusEx failed")
        return dict(load_percent=100*(1-idle/(kern+user)) if kern+user else None,
                    memory_available=mem.available_physical,logical_processors=os.cpu_count(),timestamp=time())

def bitpack(record):
    return struct.pack("<12d",*(record[k] for k in oracle.NAMES))

def old_files(name):
    if name=="i1":return BLOCK/"forwards/i1.json",BLOCK/"raw/candidates/i1/147.npy"
    if name=="oct-bartowski":return OCT/"forward.json",OCT/"raw/147.npy"
    m=CROSS/"forwards/unsloth.json";r,=[x for x in read(m)["arrays"] if x["chunk"]==147]
    return m,DEPOT/"candidate-rows/unsloth"/r["file"]

def old_rows():
    layout=read(CROSS/"ranges.json");data={};charge=0
    for r in layout["segments"]:
        if r["chunk"]!=147 or r["first"]>=416:continue
        blob=(DEPOT/"ranges"/r["file"]).read_bytes();charge+=len(blob)
        assert len(blob)==r["bytes"] and sha256(blob).hexdigest()==r["sha256"]
        for j in range(r["first"],min(r["stop"],416)):
            i=j-r["first"];data[j]=memoryview(blob)[i*W:(i+1)*W]
    assert len(data)==32;return data,charge

def evaluate(name,compare=False):
    sample=read(HERE/"sample.json");source=read(HERE/"source.json");obj=sample["candidates"][name]
    receipt=HERE/(name+".json")
    expected={}
    if receipt.exists():
        previous=read(receipt);path=HERE/previous["ledger"]
        assert file_hash(path)==previous["ledger_sha256"]
        if not compare:return
        expected={b["chunk"]:b for b in json.loads(gzip.decompress(path.read_bytes()))}
    elif compare:raise ValueError("Forward verification needs the recorded score ledger")
    weight=BLOCK/"raw/i1.gguf" if name=="i1" else OCT/"raw/october-bartowski.gguf" if name=="oct-bartowski" else DEPOT/"weights"/(obj["sha256"]+".gguf")
    assert weight.stat().st_size==obj["size"] and file_hash(weight)==obj["sha256"]
    backend=ROOT.parent/"native-cache/bin"
    native_sha=file_hash(backend/"llama.dll")
    assert native_sha==read(BLOCK/"forwards"/(name+".json"))["dll_sha256"]
    layout,tokens=load_frame();assert layout["header_sha256"]==sample["header_sha256"]
    runtime=Runtime(backend);t0=perf_counter();p0=process_time();load=sample_load()
    model=Model(runtime,weight,threads=4,embeddings=False,context_size=768,gpu_layers=0)
    opened=(perf_counter()-t0,process_time()-p0)
    folder=RAW/"rows"/name;folder.mkdir(exist_ok=True,parents=True)
    def special(key,typ):
        f=getattr(runtime.dll,"llama_vocab_"+key);f.argtypes,f.restype=[C.c_void_p],typ;return f(model.vocab)
    bos= special("bos",C.c_int32);add=special("get_add_bos",C.c_bool)
    assert V==model.v and not special("get_add_eos",C.c_bool)
    def decode(c,js):
        ids=np.array(tokens[c],dtype="<i4",copy=True);ids[0]=bos if add else ids[0]
        mask=np.zeros(768,"i1");mask[js]=1;batch=Batch(768,ids.ctypes.data,None,None,None,None,mask.ctypes.data)
        runtime.memory_clear(runtime.get_memory(model.context),True)
        t=perf_counter();p=process_time()
        if runtime.decode(model.context,batch):raise RuntimeError(f"llama.decode failed for {name}/{c}")
        return perf_counter()-t,process_time()-p
    def z_at(j):
        p=runtime.get_logits_ith(model.context,j)
        if not p:raise ValueError("Missing logits")
        return np.ctypeslib.as_array(p,shape=(V,))
    chunks=[];compared=0
    try:
        with oracle.compiled_oracle() as machine:
            oldmeta,oldarr=old_files(name);old,=[r for r in read(oldmeta)["arrays"] if r["chunk"]==147]
            assert file_hash(oldarr)==old["sha256"]
            oldz=np.load(oldarr,mmap_mode="r",allow_pickle=False);ys,bytes_old=old_rows();oldj=old["positions"]
            t,p=decode(147,oldj);check=sha256();archived=read(BLOCK/"reveal.json")["pilot"]["per_position_kld"][name]
            for i,j in enumerate(range(384,416)):
                z=z_at(j);actual=sha256(memoryview(z).cast("B")).digest()
                assert actual==sha256(memoryview(oldz[oldj.index(j)]).cast("B")).digest()
                kld=machine.score(z,ys[j],int(tokens[147,j+1]))["kld"]
                assert struct.pack("<d",kld)==struct.pack("<d",archived[i]);check.update(actual)
            pilot=dict(chunk=147,actual_output_mask_positions=len(oldj),score_comparisons=32,full_vector_hash_comparisons=32,
                       row_hash_stream=check.hexdigest(),dense_reference_hash_read_bytes=oldarr.stat().st_size,
                       native_range_read_bytes=bytes_old,forward_wall=t,forward_cpu=p)
            del oldz,ys
            for c in sample["blocks"]:
                ck=folder/f"{c}.json"
                if ck.exists() and not compare:
                    previous=read(ck);assert previous["model_sha256"]==obj["sha256"];chunks.append(previous);continue
                js=sample["positions"][str(c)];segs=sorted((s for s in source["segments"] if s["chunk"]==c),key=lambda s:s["first"])
                assert [s["first"] for s in segs]==js[::4]
                wall,cpu=decode(c,js);t=perf_counter();p=process_time();observations=[];encoded=0
                for s in segs:
                    payload=(STORE/s["file"]).read_bytes();encoded+=len(payload)
                    assert sha256(payload).hexdigest()==s["compressed_sha256"]
                    part=restore(payload);assert len(part)==s["bytes"] and sha256(part).hexdigest()==s["native_sha256"]
                    for i in range(4):
                        j=s["first"]+i;y=int(tokens[c,j+1]);row=memoryview(part)[i*W:(i+1)*W];z=z_at(j)
                        fields=machine.score(z,row,y)
                        if j==js[0]:
                            _,lp,keep=oracle.subset(row,V)
                            assert bitpack(fields)==bitpack(machine.sparse_score(z,keep,lp[keep],y,float(lp[y]),int(lp.argmax())))
                        observations.append(dict(position=j,target=y,row_sha256=sha256(memoryview(z).cast("B")).hexdigest(),
                                                 fields=[fields[k] for k in oracle.NAMES]))
                assert [r["position"] for r in observations]==js
                rec=dict(chunk=c,model_sha256=obj["sha256"],decode_wall=wall,decode_cpu=cpu,scoring_wall=perf_counter()-t,
                         scoring_cpu=process_time()-p,native_encoded_read_bytes=encoded,independent_scalar_checks=12,positions=observations)
                if compare:
                    if rec["positions"]!=expected[c]["positions"]:raise ValueError(f"Frozen per-position fields or hashes differ for {name}/{c}")
                else:freeze(ck,rec)
                chunks.append(rec);print(name,c,round(wall,2),flush=True)
            machine_meta=machine.metadata
    finally:model.close()
    if compare:
        print("Verified every full-precision row hash and native scalar for",name,flush=True);return
    body=json.dumps(chunks,separators=(",",":"),allow_nan=False).encode();path=HERE/(name+"-rows.json.gz")
    comp=gzip.compress(body,compresslevel=9,mtime=0)
    if path.exists():assert gzip.decompress(path.read_bytes())==body
    else:path.write_bytes(comp)
    freeze(receipt,dict(name=name,sample_commit="ff6b8d7",sample_sha256=file_hash(HERE/"sample.json"),
             source_sha256=file_hash(HERE/"source.json"),weight_oid=obj["sha256"],weight_bytes=obj["size"],llama_dll_sha256=native_sha,
             model_open_wall=opened[0],model_open_cpu=opened[1],existing_header_bytes=layout["header_bytes"],backend="Windows CPU b13032, four threads, zero GPU layers",
             at_start=load,at_finish=sample_load(),old_pilot=pilot,test_forwards=len(chunks),rows=sum(len(x["positions"]) for x in chunks),
             ledger=path.name,ledger_sha256=file_hash(path),uncompressed_sha256=sha256(body).hexdigest(),fields=list(oracle.NAMES),
             native_counters=machine_meta,dense_arrays_written=0,tests_decode_wall=sum(x["decode_wall"] for x in chunks),
             tests_decode_cpu=sum(x["decode_cpu"] for x in chunks),tests_scoring_wall=sum(x["scoring_wall"] for x in chunks),
             tests_scoring_cpu=sum(x["scoring_cpu"] for x in chunks)))
if __name__=="__main__":
    # Allow foreground and other normal-priority workstation jobs to take precedence.
    kernel=C.WinDLL("kernel32",use_last_error=True)
    kernel.SetPriorityClass.argtypes=[C.c_void_p,C.c_uint32]
    kernel.GetPriorityClass.argtypes=[C.c_void_p]
    process=C.c_void_p(-1)
    if not kernel.SetPriorityClass(process,0x4000) or kernel.GetPriorityClass(process)!=0x4000:
        raise OSError("Could not select below-normal process priority")
    args=sys.argv[1:];compare="--verify-forward" in args
    if compare:args.remove("--verify-forward")
    for name in args or NAMES:
        if name not in NAMES:raise ValueError(name)
        evaluate(name,compare=compare)
