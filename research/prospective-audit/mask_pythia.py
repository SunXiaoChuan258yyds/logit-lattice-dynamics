"""Derive the registered tokenizer-ID sensitivity from native Pythia captures."""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"experiments"))
from market_score import RECORD, certificate_packet

NATIVE=50304
VALID=50277


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda:stream.read(1<<20),b""):
            h.update(part)
    return h.hexdigest()


def write(path,obj):
    path.write_bytes((json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode())


def truncate(source, target, name, nrows, weight_hash, token_hash):
    capture=json.loads((source/(name+"-capture.json")).read_bytes())
    old=source/(name+".npy")
    if (digest(old)!=capture["array_sha256"] or capture["gguf"]!=weight_hash
            or capture["source_rows_sha256"]!=token_hash):
        raise ValueError(f"Native record identity mismatch for {name}")
    native=np.load(old,mmap_mode="r",allow_pickle=False)
    if native.shape!=(nrows,NATIVE) or native.dtype.str!="<f4":
        raise ValueError(f"Unexpected upstream shape/dtype for {name}")
    f=target/(name+".npy")
    # The native forward pass is shared. No logits from different models
    # enter the same arithmetic expression in this build.
    np.save(f,np.ascontiguousarray(native[:,:VALID]),allow_pickle=False)
    masked=np.load(f,mmap_mode="r",allow_pickle=False)
    if masked.shape!=(nrows,VALID) or not np.array_equal(native[:,:VALID],masked):
        raise ArithmeticError(f"Tokenizer-ID values changed in {name}")
    result={"gguf":weight_hash,"source_rows_sha256":token_hash,"array_sha256":digest(f),
            "operation":"exact FP32 column slice [0,50277), native forward pass reused",
            "native_array_sha256":capture["array_sha256"],"native_inference_seconds":capture["seconds"],
            "cpu":capture["cpu"],"shape":[nrows,VALID],"payload_bytes":masked.nbytes,
            "npy_bytes":f.stat().st_size}
    write(target/(name+"-capture.json"),result)
    return result


def encode(source,target,rows):
    # The packet writer receives only the truncated teacher and the old
    # public packet for a byte-level comparison. It reads no candidate.
    n=len(rows)
    native=np.fromfile(source/"head512.bin",dtype=RECORD).reshape(n,512)
    teacher=np.load(target/"teacher.npy",mmap_mode="r",allow_pickle=False)
    out=target/"head512.bin"
    counts={}
    total_ids=total_ticks=total_different=0
    with out.open("wb") as stream:
        for i,z in enumerate(teacher):
            packet=certificate_packet(z,512)
            stream.write(packet.tobytes())
            ids=bool(np.any(packet["id"]!=native[i]["id"]))
            ticks=bool(np.any(packet["ticks"]!=native[i]["ticks"]))
            total_ids+=ids
            total_ticks+=ticks
            total_different+=ids or ticks
            stats=counts.setdefault(rows[i]["corpus"],{"rows":0,"different_id_rows":0,"different_tick_rows":0})
            stats["rows"]+=1
            stats["different_id_rows"]+=ids
            stats["different_tick_rows"]+=ticks
    if out.stat().st_size!=n*512*RECORD.itemsize:
        raise ArithmeticError("Incorrect packet byte count")
    return {"native_sha256":digest(source/"head512.bin"),"masked_sha256":digest(out),
            "rows_reencoded":n,"packet_bytes":out.stat().st_size,"different_id_rows":total_ids,
            "different_tick_rows":total_ticks,"different_packet_rows":total_different,"by_corpus":counts}


def run(source,out):
    meta=json.loads((source/"meta.json").read_bytes())
    if meta["family"]!="pythia-160m" or meta["valid"]!=NATIVE or source.resolve()==out.resolve():
        raise ValueError("Expected distinct native Pythia input and tokenizer-ID sensitivity output")
    if set(meta["names"])!=set(meta["distinct_tensor_candidates"]) or "teacher" in meta["names"]:
        raise ValueError("Unexpected candidate inventory")
    token=source/"token-panel.json"
    token_digest=digest(token)
    panel=json.loads(token.read_bytes())
    if len(panel)*4!=len(meta["rows"]):
        raise ValueError("Token panel and captured rows differ")
    for i,item in enumerate(panel):
        if min(item["token_ids"])<0 or max(item["token_ids"])>=VALID:
            raise ValueError("Evaluation input contains a token outside the registered vocabulary")
        block=meta["rows"][4*i:4*i+4]
        if [(r["corpus"],r["id"],r["position"]) for r in block]!=[(item["corpus"],item["id"],j) for j in (64,80,96,112)]:
            raise ValueError("Token panel and captured row identities differ")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pythia-mask-build-",dir=out.parent) as tmp:
        staging=Path(tmp)/"capture"
        staging.mkdir()
        shutil.copyfile(token,staging/token.name)
        arrays={}
        for name,weight in {"teacher":meta["teacher_gguf_sha256"],**meta["distinct_tensor_candidates"]}.items():
            arrays[name]=truncate(source,staging,name,len(meta["rows"]),weight,token_digest)
        packet=encode(source,staging,meta["rows"])
        provenance={"name":"tokenizer-ids-50277","native_valid":NATIVE,"retained_id_range":[0,VALID],
                    "upper_endpoint_exclusive":True,"native_meta_sha256":digest(source/"meta.json"),
                    "token_panel_sha256":token_digest,"network_inference_reused":True}
        write(staging/"meta.json",{**meta,"valid":VALID,"analysis_variant":provenance})
        receipt={"family":meta["family"],"variant":provenance,"masked_meta_sha256":digest(staging/"meta.json"),
                 "arrays":arrays,"strict_packet":packet,"new_forward_passes":0,"materializer_sha256":digest(Path(__file__))}
        write(staging/"mask-receipt.json",receipt)
        if out.exists():
            for f in staging.iterdir():
                if not (out/f.name).is_file() or digest(f)!=digest(out/f.name):
                    raise FileExistsError(f"Existing masked capture differs at {f.name}")
        else:
            staging.replace(out)
    print(json.dumps({"output":str(out),"receipt_sha256":digest(out/"mask-receipt.json"),"packet":packet}))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    run(args.capture,args.output)
