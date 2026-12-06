"""Measure true CUDA FP16/BF16 OPT heads under the two public transfer locks."""
import argparse
import csv
import gzip
import io
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from checkpoint import CORPORA, POSITIONS, digest, git_lock, load_archive
from transfer_score import FIELDS, OPS, ROOT, dump, evaluate, predict

REV = "27dcfa74d334bc871f3234de431e71c6eeba5dd6"
WEIGHTS_SHA = "2d74da6615135c58cf3cf9ad4cb11e7c613ff9e55fe658a47ab83b6c8d1174a9"
FILES = ("pytorch_model.bin","config.json","merges.txt","vocab.json","tokenizer_config.json","special_tokens_map.json")
PROTOCOL = ROOT/"docs/TRANSFER_PROTOCOL.md"
FIT = ROOT/"forecasts/transfer/predictions.json"
CAL = ROOT/"forecasts/transfer/calibration.csv.gz"
RESULTS = ROOT/"results/transfer"


def document_ids(calibration):
    with (ROOT/"forecasts/origin/distilgpt2.json").open(encoding="utf8") as f:
        cal = json.load(f)["cal_docs"]
    if calibration:
        return sorted(cal)
    with gzip.open(ROOT/"results/origin/distilgpt2.csv.gz","rt",newline="",encoding="utf8") as f:
        ids=sorted({row["doc"] for row in csv.DictReader(f)})
    if len(cal)!=64 or len(ids)!=128 or set(cal)&set(ids):
        raise ValueError("Unexpected panel membership")
    return ids


def documents(ids, cache, tokenizer):
    picked={}
    wanted=set(ids)
    with tarfile.open(fileobj=io.BytesIO(load_archive("newsgroups",cache)),mode="r|gz") as tar:
        for item in tar:
            path=item.name.removeprefix("./")
            if not item.isfile() or not path.startswith("20news-bydate-train/"):
                continue
            key=digest(("lattice-origin-head-v1|"+path).encode())
            if key not in wanted:
                continue
            with tar.extractfile(item) as f:
                body=f.read().replace(b"\r\n",b"\n").replace(b"\r",b"\n").partition(b"\n\n")[2]
            seq=tokenizer.encode(body.decode("latin1"),add_special_tokens=False,truncation=True,max_length=129)
            if key in picked or len(seq)<=8:
                raise ValueError("Duplicate ID or document with no eligible targets")
            picked[key]=seq
    if set(picked)!=wanted:
        raise ValueError("Sampling digest mismatch")
    return [(key,picked[key]) for key in ids]


def variants(w):
    mean=w.mean(0)
    for op in OPS:
        dtype=torch.bfloat16 if op.startswith("bf16") else torch.float16
        name=op.split("_")[1]
        weight=F.pad(w-mean if name=="center" else w,(0,16))
        if name.startswith("plus"):
            weight[:,-16]=float(name[4:])
        elif name.startswith("minus"):
            weight[:,-16]=-float(name[5:])
        yield op,dtype,weight


def metrics(h,w,transformed,low,ref_z,ref,prob,y):
    z=torch.mm(h,transformed.T)
    dtype=low.dtype
    native=torch.mm(h.to(dtype),low.T)
    if native.dtype!=dtype or not native.is_cuda:
        raise ValueError("Unexpected projection arithmetic")
    log_q=torch.log_softmax(native.double(),-1)
    d=ref-log_q
    kl=(prob*d).sum(-1)
    lower=.98*kl+.02*d.amin(-1)
    upper=.98*kl+.02*d.amax(-1)
    bits=7 if dtype==torch.bfloat16 else 10
    minimum=-133 if dtype==torch.bfloat16 else -24
    ex=torch.floor(torch.log2(z.double().abs()))-bits
    step=torch.exp2(ex.clamp(min=minimum))
    spacing=(prob*step.square()).sum(-1)/24
    variance=.5*(native.double()-ref_z.double()).var(-1,unbiased=False)
    hard=d.gather(1,y[:,None]).flatten()
    clean=-ref.gather(1,y[:,None]).flatten()
    gauge=(ref-torch.log_softmax(z.double(),-1)).gather(1,y[:,None]).flatten()
    return torch.stack((kl,lower,upper,spacing,variance,hard,clean,gauge),-1).cpu().numpy()


def write_rows(path, rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("wb") as out:
        with gzip.GzipFile(filename="",fileobj=out,mtime=0,mode="wb") as compressed:
            with io.TextIOWrapper(compressed,encoding="utf8",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=("doc","position","operation",*FIELDS),lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)


def run(args):
    cal=args.stage=="calibrate"
    git_lock(args.lock,PROTOCOL)
    if not cal:
        for file in (FIT,CAL,Path(__file__).resolve(),ROOT/"experiments/transfer_score.py"):
            if file.suffix==".gz":
                # Check raw Git object bytes, preserving gzip newline sequences.
                import subprocess
                blob=subprocess.check_output(["git","show",args.lock+":"+file.relative_to(ROOT).as_posix()],cwd=ROOT)
                if file.read_bytes()!=blob:
                    raise ValueError("Calibration observations differ from forecast lock")
            else:
                git_lock(args.lock,file)
    hashes={k:digest((args.model/k).read_bytes()) for k in FILES}
    if hashes["pytorch_model.bin"]!=WEIGHTS_SHA:
        raise ValueError("Unexpected model weights")
    started=time.perf_counter()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Native BF16 required")
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    docs=documents(document_ids(cal),args.cache,tok)
    net=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,torch_dtype=torch.float32,
                                             attn_implementation="eager").eval().cuda()
    w=net.get_output_embeddings().weight
    if w.data_ptr()!=net.get_input_embeddings().weight.data_ptr() or net.get_output_embeddings().bias is not None:
        raise ValueError("Expected OPT tied output head without bias")
    data=[]
    with torch.inference_mode(), torch.autocast(device_type="cuda",enabled=False):
        for key,seq in docs:
            ids=torch.tensor(seq,device="cuda")
            pos=[p for p in POSITIONS if p<len(seq)]
            positions=torch.tensor(pos,device="cuda")
            x=net.base_model(ids[None,:-1],use_cache=False).last_hidden_state[0,positions-1].contiguous()
            h=F.pad(x,(0,16))
            h[:,-16]=1.
            data.append((key,pos,ids[positions],x,h))
        rows=[]
        for op,dtype,transformed in variants(w):
            low=transformed.to(dtype)
            for key,pos,y,x,h in data:
                rz=torch.mm(x,w.T)
                ref=torch.log_softmax(rz.double(),-1)
                vals=metrics(h,w,transformed,low,rz,ref,ref.exp(),y)
                for place,vec in zip(pos,vals):
                    rows.append(dict(doc=key,position=place,operation=op,**dict(zip(FIELDS,vec))))
    dest=CAL if cal else RESULTS/"heldout.csv.gz"
    write_rows(dest,rows)
    meta=dict(lock=args.lock,model="facebook/opt-125m",revision=REV,file_sha256=hashes,
              corpus_sha256=CORPORA["newsgroups"][1],document_ids_sha256=digest("\n".join(k for k,_ in docs).encode()),
              token_sequence_sha256=digest(json.dumps([seq for _,seq in docs],separators=(",",":")).encode()),
              short_documents=sum(len(seq)<129 for _,seq in docs),observations_sha256=digest(dest.read_bytes()),
              model_class=net.__class__.__name__,head_shape=list(w.shape),tokenizer=tok.__class__.__name__,
              device=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
              torch=str(torch.__version__),transformers=transformers.__version__,numpy=np.__version__,cuda=torch.version.cuda,
              torch_allocated_peak_bytes=torch.cuda.max_memory_allocated(),elapsed_seconds=time.perf_counter()-started,
              tf32=False,fp16_reduced_reduction=False,bf16_reduced_reduction=False)
    if cal:
        dump(FIT,dict(provenance=meta,predictions=predict(CAL)))
    else:
        frozen=json.loads(FIT.read_text(encoding="utf8"))
        if frozen["provenance"]["file_sha256"]!=hashes or frozen["predictions"]!=predict(CAL):
            raise ValueError("Forecast replay or source hash mismatch")
        dump(RESULTS/"run.json",meta)
        dump(RESULTS/"summary.json",evaluate(frozen["predictions"],dest))
    print(args.stage,len(docs),len(rows),dest,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["calibrate","reveal"])
    ap.add_argument("--lock",required=True)
    ap.add_argument("--model",required=True,type=Path)
    ap.add_argument("--cache",required=True,type=Path)
    run(ap.parse_args())
