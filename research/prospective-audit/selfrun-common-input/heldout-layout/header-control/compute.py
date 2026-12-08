"""Post-reveal physical replay of the pre-existing W(h) and matched no-W(h) reader."""
import argparse
import ctypes
from decimal import Decimal, localcontext
import gzip
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import struct
import sys
import tempfile

for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
sys.path.insert(0,str(STUDY))
from inputs import FAMILIES,ROOT,WORK,binding,read,sha
CONTROL=STUDY.parent/"census/native-header-control"
sys.path.insert(0,str(CONTROL))
import reader
from normalizer import certified_mass
from reader import HeaderBox,np,r

LOCK="e514dbbf535bcc5e90965e52425468f74c861b5c"
REVEAL="7de52505dbc8a02a4750e110d63bbf78da33e964"
READER_SHA="d3306b1d721119bfc398be3191ac404a84d7abd0dfb1dcdba903515a32ef0d8b"
TORCH_DLL="a3c7f13b2ff03c049487facd12e87df2f915db09d22c935eb85a4ae3d6119bcd"


def execute(f):
    binding(HERE/"PROTOCOL.md",LOCK)
    assert sha(CONTROL/"reader.py")==READER_SHA
    for suffix in ("-forecast.json","-reveal.json","-packets.json","-objects.json"):
        binding(STUDY/(f+suffix),REVEAL)
    pred=read(STUDY/(f+"-forecast.json"))
    truth=read(STUDY/(f+"-reveal.json"))
    pkg=read(STUDY/(f+"-packets.json"))
    base=WORK/f
    rec=read(base/"packets/packets.json")
    v,rows,docs,rhash=r.identity(base,f,fixture=True)
    assert v==FAMILIES[f][1] and rhash==pred["rows_sha256"]==pkg["rows_sha256"]==rec["rows_sha256"]
    assert len(rows)==24 and list(docs)==[f"doc{i:02d}" for i in range(1,13)] and all(len(ix)==2 for ix in docs.values())
    densefile=base/"dense-rows.json"
    assert sha(densefile)==truth["dense_rows_sha256"]
    dense=read(densefile)
    assert all(d["row"]==x["row"] and d["doc"]==x["doc"] and d["position0"]==x["position0"] and d["target_id"]==x["target_id"] for d,x in zip(dense,rows,strict=True))
    assert sha(base/"teacher.npy")==pkg["teacher_array_sha256"]==rec["teacher_sha256"]
    teacher=np.load(base/"teacher.npy",allow_pickle=False,mmap_mode="r")
    cand,hashes=r.checked_arrays(base,sorted(pred["candidates"]),(24,v),rhash,"candidates-capture.json")
    assert hashes==pred["candidates"]
    assert rec["writer"]==pkg["writer"]
    tor=pkg["torch"]
    import torch
    env=r.qeval(r.QEV)[0]
    assert env is torch and torch.get_num_threads()==1
    assert sha(Path(torch.__file__).parent/"lib/torch_cpu.dll")==tor["binary"]==TORCH_DLL
    assert sha(r.QEV)==rec["qeval_sha256"]==tor["qeval_sha256"]
    assert (str(torch.__version__),torch.version.git_version,torch.backends.cpu.get_cpu_capability())==(
            tor["version"],tor["git"],tor["capability"])==("2.6.0+cpu","2236df1770800ffea5697b11b0bb0d910b2e59e1","AVX2")
    crt=ctypes.CDLL(str(Path(os.environ["SystemRoot"])/"System32/ucrtbase.dll"))
    crt._controlfp.argtypes=[ctypes.c_uint,ctypes.c_uint];crt._controlfp.restype=ctypes.c_uint
    assert crt._controlfp(0,0)==0x8001f and crt.fegetround()==0
    producer=dict(reader.CONTRACT)
    assert sha(r.WRITER)==producer["upstream_source_sha256"] and sha(Path(os.environ["SystemRoot"])/"System32/ucrtbase.dll")==producer["ucrtbase_sha256"]
    result=[]
    with r.compiled_writer(r.WRITER,r.ZIG) as (emit,provenance), tempfile.TemporaryDirectory() as tmp:
        admitted=all(provenance[k]==rec["writer"][k]==expected for k,expected in producer.items())
        assert admitted and provenance==rec["writer"]
        for d,ix in docs.items():
            path=base/"packets"/(d+".native")
            twin=Path(tmp)/(d+".native")
            detached=r.output_native(twin,[emit(teacher[i]) for i in ix],v,rhash,d)
            assert detached==pkg["files"][d]["native"]==rec["docs"][d]["native"] and twin.read_bytes()==path.read_bytes()
            b,heads,codes=list(r.native_rows(base/"packets",d,2,v,rhash,detached))[-1]
            assert b==8
            rr=list(reader.mixed_rows(base/"packets"/(d+".mixed"),"bitmap",d,2,v,rhash,pkg["files"][d]["mixed"]))
            for j,i in enumerate(ix):
                mixed=rr[j]
                native=(float(heads[j][0]),float(heads[j][1]),codes[j],None)
                assert struct.pack("<ff",*mixed[:2])==struct.pack("<ff",*native[:2])
                assert np.array_equal(mixed[2],codes[j]>>4)
                trace,boxes={},{}
                for name,data in (("native",native),("bitmap",mixed)):
                    for state in ("off","on"):
                        k=name+"."+state
                        boxes[k]=HeaderBox(name,*data,admitted,state=="on")
                        trace[k]=boxes[k].trace
                z=teacher[i]
                ml,mu,omitted=certified_mass(z)
                peak=z.max()
                floor=max(z.min(),np.float32(peak-np.float32(16)))
                with localcontext() as ctx:
                    ctx.prec=70
                    peak_exact=(Decimal.from_float(float(peak))-Decimal.from_float(float(floor))-16).exp()
                for name in ("native","bitmap"):
                    info=trace[name+".on"]
                    if not info["reason"]:
                        hl,hu=info["header_mass"]
                        assert hl<=float(ml)<=float(mu)<=hu
                        assert Decimal.from_float(info["peak_band"][0])<=peak_exact<=Decimal.from_float(info["peak_band"][1])
                zs={a:x[i] for a,x in cand.items()}
                zsums={a:r.certified_softmax(x)[2] for a,x in zs.items()}
                raw={}
                for a,b in combinations(sorted(zs),2):
                    pair=a+"/"+b
                    contrast=reader.prepare_pair(zs[a],zs[b],zsums[a],zsums[b])
                    for key,box in boxes.items():
                        kind,state=key.split(".")
                        for mode,interval in box.pair(contrast).items():
                            label=("native8" if kind=="native" else "bitmapmix."+mode)+"."+state
                            raw.setdefault(label,{})[pair]=interval
                            dl,du=dense[i]["bounds"][pair]
                            assert interval[0]<=dl<=du<=interval[1],(label,f,i,pair,interval,dl,du)
                result.append(dict(index=i,doc=d,receipts=dict(native=detached["8"],mixed=pkg["files"][d]["mixed"]),
                            trace=trace,mass=[float(ml),float(mu)],peak=str(peak_exact),bounds=raw))
            print(f,d,flush=True)
    assert crt._controlfp(0,0)==0x8001f and crt.fegetround()==0
    payload=dict(family=f,lock=LOCK,post_reveal=REVEAL,reader_sha256=READER_SHA,writer=producer,
         source_sha256={s:sha(STUDY/(f+"-"+s+".json")) for s in ("packets","objects","forecast","reveal")},
         rows_sha256=rhash,teacher_sha256=sha(base/"teacher.npy"),candidates=hashes,rows=result,dense_source_rows=dense)
    out=HERE/(f+".json.gz")
    blob=gzip.compress(json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode(),mtime=0)
    if out.exists():
        assert out.read_bytes()==blob
    else:
        with out.open("xb") as fh:fh.write(blob)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family",choices=FAMILIES)
    execute(p.parse_args().family)
