"""Evaluate the registered seven-model transfer after the buyer prediction has been sealed."""
import gzip
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
FAMILY=HERE.parent/"reachable-heads-dec"
TRIAL=HERE.parent/"block-holdout"
sys.path.insert(0,str(FAMILY))
from inputs import CROSS, ROOT, SUFF, NAMES, sha
sys.path.insert(0,str(CROSS))
from encode import load_frame
sys.path.insert(0,str(SUFF))
from native_oracle import SOURCE, ZIG, compiled_oracle, subset
sys.path.insert(0,str(ROOT/"research/prospective-audit/native/orbits"))
from check_cpp_writer import compiled_writer
import numpy as np


def git(*args):
    return subprocess.check_output(["git","-c","core.longpaths=true",*args],cwd=ROOT)


def commit_for(path):
    rel=path.relative_to(ROOT).as_posix()
    head=git("log","-1","--format=%H","--",rel).decode().strip()
    if not head or git("cat-file","blob",head+":"+rel)!=path.read_bytes():
        raise RuntimeError(f"A signed prediction is required before cross-scoring: {path}")
    return head


def fresh(path,data):
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError(f"Conflicting existing file: {path.name}")
    else:
        temp=path.with_suffix(path.suffix+".part")
        with temp.open("xb") as stream:
            stream.write(data)
        temp.replace(path)


def jsonbytes(obj):
    return (json.dumps(obj,indent=2,ensure_ascii=True,allow_nan=False)+"\n").encode()


def run():
    lock=commit_for(TRIAL/"predictions.json")
    draw_lock=commit_for(TRIAL/"draw.json")
    if git("rev-parse","5d71471").decode().strip()!=draw_lock:
        raise RuntimeError("Wrong registered holdout sample")
    if subprocess.run(["git","merge-base","--is-ancestor","d249b2e",lock],cwd=ROOT).returncode:
        raise RuntimeError("Prediction and transfer preregistration are not in the expected order")
    start=time.perf_counter()
    cpu=time.process_time()
    meta,tokens=load_frame()
    plan=json.loads((TRIAL/"draw.json").read_bytes())
    roster=json.loads((FAMILY/"measurement.json").read_bytes())
    model_names={n:"oct-bartowski" if n=="october-bartowski" else n for n in NAMES}
    folder=HERE/"cross-ledger"
    folder.mkdir(exist_ok=True)
    source_headers={}
    for name,alias in model_names.items():
        obj=json.loads((TRIAL/"forwards"/(alias+".json")).read_bytes())
        assert obj["weight_sha256"]==roster["bindings"][name]["gguf_sha256"]
        source_headers[name]={r["chunk"]:r for r in obj["arrays"]}
    summary=[]
    with compiled_writer(SOURCE,ZIG) as (write,writer), compiled_oracle() as oracle:
        for block in plan["blocks"]:
            manifest=folder/(str(block)+".json")
            blob=folder/(str(block)+".f64.gz")
            if manifest.exists():
                old=json.loads(manifest.read_bytes())
                assert old["block"]==block and old["positions"]==plan["frames"][str(block)]["positions"]
                assert old["names"]==list(NAMES)
                assert old["array_sha256"]=={name:source_headers[name][block]["sha256"] for name in NAMES}
                assert old["prediction_commit"]==lock and sha(blob)==old["compressed_sha256"]
                assert hashlib.sha256(gzip.decompress(blob.read_bytes())).hexdigest()==old["raw_sha256"]
                summary.append(old)
                continue
            positions=plan["frames"][str(block)]["positions"]
            refs,arrays={},[]
            tick,proc=time.perf_counter(),time.process_time()
            for name,alias in model_names.items():
                binding=source_headers[name][block]
                assert binding["positions"]==positions
                p=TRIAL/"raw/candidates"/alias/binding["file"]
                assert sha(p)==binding["sha256"]
                row=np.load(p,mmap_mode="r",allow_pickle=False)
                assert row.shape==(32,248320) and row.dtype==np.dtype("<f4")
                refs[name]=binding["sha256"]
                arrays.append(row)
            out=bytearray()
            digests=[hashlib.sha256() for _ in arrays]
            for i,pos in enumerate(positions):
                target=int(tokens[block,pos+1])
                for teacher,arr in enumerate(arrays):
                    words=write(arr[i])
                    digests[teacher].update(words.tobytes())
                    if i==0:
                        _,lp,ids=subset(words,248320)
                    for a in arrays:
                        x=oracle.score(a[i],words,target)["kld"]
                        if i==0:
                            alt=oracle.sparse_score(a[i],ids,lp[ids],target,lp[target],int(lp.argmax()))["kld"]
                            assert float(x).hex()==float(alt).hex()
                        out.extend(struct.pack("<d",x))
            assert len(out)==32*7*7*8
            compressed=gzip.compress(out,mtime=0)
            fresh(blob,compressed)
            rec=dict(block=block,positions=positions,names=NAMES,prediction_commit=lock,
                     array_sha256=refs,native_word_sha256=[d.hexdigest() for d in digests],
                     raw_sha256=hashlib.sha256(out).hexdigest(),compressed_sha256=sha(blob),
                     input_array_bytes=sum(source_headers[n][block]["bytes"] for n in NAMES),
                     wall_s=time.perf_counter()-tick,cpu_s=time.process_time()-proc)
            fresh(manifest,jsonbytes(rec))
            summary.append(rec)
            print("checked block",block,"new row scores",len(out)//8,flush=True)
        final=dict(prediction_commit=lock,registration_commit=git("rev-parse","d249b2e").decode().strip(),
                   prediction_sha256=sha(TRIAL/"predictions.json"),draw_sha256=sha(TRIAL/"draw.json"),
                   token_header_sha256=meta["header_sha256"],writer=writer,scorer=oracle.metadata,
                   blocks=plan["blocks"],block_receipts=[sha(folder/(str(b)+".json")) for b in plan["blocks"]],
                   native_row_scores=sum(len(r["positions"])*49 for r in summary),
                   cumulative_block_wall_s=sum(r["wall_s"] for r in summary),cumulative_block_cpu_s=sum(r["cpu_s"] for r in summary))
        fresh(HERE/"cross.json",jsonbytes(final))


if __name__=="__main__":
    run()
