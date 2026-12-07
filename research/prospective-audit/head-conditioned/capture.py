"""Write teacher-only packets, then capture three registered candidate rows per document. No risk evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile

import numpy as np
from select_documents import BASE, HERE, canonical, digest, select

PROJECT=HERE.parents[2]
NATIVE=HERE.parent/"native"
sys.path[:0]=[str(PROJECT/"experiments"),str(NATIVE),str(NATIVE/"orbits"),str(HERE.parent/"public-head")]
from check_cpp_writer import compiled_writer
from codec import PublicMatrix
from native_intervals import prefix
from rank_native_api import Model,Runtime

WEIGHTS=BASE/"publisher-transfer/weights"
DLL=BASE/"native-cache/bin"
WRITER=BASE/"native-cache/upstream-perplexity.cpp"
PUBS=("bartowski","mradermacher","quantfactory")
DATA=HERE/"data"


def save(path,b):
    if path.exists():
        if path.read_bytes()!=b:
            raise ValueError("Would replace a different registered artifact "+path.name)
        return
    with path.open("xb") as f:f.write(b)


def filehash(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(4<<20),b""):h.update(block)
        return h.hexdigest()


def getrows(model,rows,contexts,which):
    out=[]
    for row,context in zip(rows,contexts):
        name=row['corpus']+"-"+str(row['source_row'])
        ids=model.tokens(context)
        if not ids or len(ids)>model.context_limit:
            raise ValueError("Unsupported context length")
        z=model.decode(ids,[len(ids)])[0][0]
        if z.shape!=(49152,) or z.dtype!=np.float32 or not np.isfinite(z).all():
            raise ValueError("Invalid logit row")
        path=DATA/(name+"-"+which+".npy")
        import io
        b=io.BytesIO()
        np.save(b,z,allow_pickle=False)
        save(path,b.getvalue())
        out.append({"document":name,"tokens":len(ids),"native_position":len(ids),
                    "ids_sha256":digest(np.asarray(ids,dtype="<i4").tobytes()),"row":path.name,"row_sha256":filehash(path)})
    return out


def paid_radius(matrix,rows):
    z=np.stack([np.load(DATA/r["row"],allow_pickle=False) for r in rows])
    h,rank=matrix.fit(z)
    center,eta=matrix.reconstruct(h)
    # Binary64 absolute allowances cover both subtracts, addition and finite midrange centering.
    d=z.astype(float)-center.astype(float)
    shift=(d.max(axis=1)+d.min(axis=1))/2
    scale=np.max(np.abs(z),axis=1).astype(float)+np.max(np.abs(center),axis=1).astype(float)+np.abs(shift)+eta+1
    value=np.max(np.abs(d-shift[:,None]),axis=1)+eta+scale*2**-46
    upper=np.nextafter(value.astype("<f4"),np.float32(np.inf))
    if not np.isfinite(upper).all():
        raise ValueError("Unbounded paid residual")
    return upper,rank


def capture(phase,zig,expected=None):
    docs,contexts=select(BASE/"external-tasks/lambada.parquet",BASE/"publisher-transfer/wiki.parquet")
    lock=HERE/"document-lock.json"
    if canonical(docs)!=lock.read_bytes() or filehash(lock)!="630a2d3c66814f1190f4683597233c732c05aaf07c8b524ce8a9014ace80e085":
        raise ValueError("Unexpected document lock")
    items={f["id"]:f for c in json.loads((HERE.parent/"publisher-transfer/inputs.json").read_bytes())["catalogs"]
           for f in c["files"] if f.get("id")}
    rt=Runtime(DLL)
    DATA.mkdir(exist_ok=True)
    if phase=="candidates" and (not expected or filehash(HERE/"teacher-packets.json")!=expected):
        raise ValueError("Teacher packets must already be frozen")
    records={}
    for who in (("teacher",) if phase=="teacher" else PUBS):
        item=items["smol135-"+who]
        path=WEIGHTS/("smol135-"+who+".gguf")
        if filehash(path)!=item["sha256"]:raise ValueError("GGUF identity differs")
        # Use a tokenizer-only model handle to size the common context as in the original capture.
        from types import SimpleNamespace
        opt=rt.model_default_params();opt.vocab_only=True;opt.n_gpu_layers=0
        handle=rt.model_load_from_file(os.fsencode(path),opt)
        if not handle:raise ValueError("Tokenizer initialization failed")
        try:
            helper=SimpleNamespace(api=rt,vocab=rt.model_get_vocab(handle))
            lengths=[len(Model.tokens(helper,c)) for c in contexts]
        finally:rt.model_free(handle)
        model=Model(rt,path,threads=4,context_size=max(lengths),embeddings=False)
        model.context_limit=max(lengths)
        try:rows=getrows(model,docs["documents"],contexts,who)
        finally:model.close()
        records[who]={"sha256":item["sha256"],"rows":rows}
        if phase=="candidates":
            teacher=json.loads((HERE/"teacher-packets.json").read_bytes())["models"]["teacher"]["rows"]
            if [(r["document"],r["ids_sha256"]) for r in rows]!=[(r["document"],r["ids_sha256"]) for r in teacher]:
                raise ValueError("Mismatched document token stream")
    report={"document_lock_sha256":filehash(lock),"document_lock_commit":"8348d8dafdd1dfadfb479187ba5b002788dbf0a5",
            "models":records,"llama_dll_sha256":filehash(DLL/"llama.dll")}
    if phase=="teacher":
        matrix=PublicMatrix(path)
        if matrix.info["sha256"]!="dbe321b43856cffd6920fc39ce1e9750556c3698aae47ca561652548d23dc2cd":
            raise ValueError("Tied output matrix differs")
        radii,rank=paid_radius(matrix,rows)
        report["matrix"]=matrix.info
        report["fit_rank"]=rank
        with compiled_writer(WRITER,zig) as (writer,provenance):
            report["scalar_writer_sha256"]=provenance["row_dll_sha256"]
            for r,radius in zip(rows,radii):
                z=np.load(DATA/r["row"],allow_pickle=False)
                native=writer(z).tobytes()
                r["bits"]={}
                for bits in (4,6,8):
                    b=prefix(native,len(z),bits)
                    raw=b+struct.pack("<f",radius)
                    n=r["document"]+"-"+str(bits)+".bin"
                    save(DATA/n,raw)
                    r["bits"][str(bits)]={"file":n,"paid_sha256":digest(raw),"native_sha256":digest(b),
                                          "native_bytes":len(b),"extra_bytes":4}
        dest=HERE/"teacher-packets.json"
    else:
        report["teacher_packet_lock_sha256"]=expected
        dest=HERE/"candidate-rows.json"
    save(dest,canonical(report))
    print(dest.name,filehash(dest),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["teacher","candidates"])
    p.add_argument("--zig",type=Path,default=Path(tempfile.gettempdir())/"codex-progressive-zig-013/ziglang/zig.exe")
    p.add_argument("--teacher-sha")
    a=p.parse_args()
    capture(a.phase,a.zig,a.teacher_sha)
