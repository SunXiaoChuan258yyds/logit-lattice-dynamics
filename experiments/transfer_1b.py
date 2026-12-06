"""Repeat the locked OPT output-head protocol on the official final Pythia-1B."""
import argparse
import gc
import hashlib
import json
import subprocess
import time
from pathlib import Path

import accelerate
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from checkpoint import CORPORA, POSITIONS, digest, git_lock
from transfer_opt import document_ids, documents, metrics, variants, write_rows
from transfer_score import FIELDS, ROOT, dump, evaluate, predict

PROTOCOL=ROOT/"docs/TRANSFER_1B_PROTOCOL.md"
FC=ROOT/"forecasts/transfer-1b"
RESULTS=ROOT/"results/transfer-1b"
REV="f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2"
FILES={
    "model.safetensors":"7e6dff44849e036a73296368e663bd9420009977f03a8d4d747b234264f37107",
    "config.json":"302d6702a29de1039066e41404877fb8c53b7ddc82e88f9aba277f230086cfe0",
    "tokenizer.json":"c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624",
    "tokenizer_config.json":"70e38394e494931c6f773ba41e19460dd4436526b852207367f04341b4066d3f",
    "special_tokens_map.json":"6f50ab5a5a509a1c309d6171f339b196a900dc9c99ad0408ff23bb615fdae7ad"}


def file_sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""):
            h.update(block)
    return h.hexdigest()


def locks(stage,commit):
    git_lock(commit,PROTOCOL)
    git_lock(commit,ROOT/"docs/TRANSFER_PROTOCOL.md")
    if stage=="reveal":
        for name in ("transfer_1b.py","transfer_opt.py","transfer_score.py","checkpoint.py"):
            git_lock(commit,ROOT/"experiments"/name)
        git_lock(commit,FC/"predictions.json")
        path=FC/"calibration.csv.gz"
        blob=subprocess.check_output(["git","show",commit+":"+path.relative_to(ROOT).as_posix()],cwd=ROOT)
        if digest(blob)!=file_sha(path):
            raise ValueError("Calibration observations differ from numerical lock")


def run(args):
    cal=args.stage=="calibrate"
    locks(args.stage,args.lock)
    hashes={k:file_sha(args.model/k) for k in FILES}
    if hashes!=FILES:
        raise ValueError("Model files differ from pinned sources")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 required")
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    docs=documents(document_ids(cal),args.cache,tok)
    backbone=args.backbone
    net=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,torch_dtype=torch.float32,
                device_map={"":backbone},low_cpu_mem_usage=True,attn_implementation="eager").eval()
    head=net.get_output_embeddings()
    if head.weight.dtype!=torch.float32 or head.bias is not None:
        raise ValueError("Expected FP32 unbiased output head")
    count=sum(p.numel() for p in net.parameters())
    tied=head.weight.data_ptr()==net.get_input_embeddings().weight.data_ptr()
    data=[]
    with torch.inference_mode(), torch.autocast(device_type="cuda",enabled=False):
        for key,seq in docs:
            ids=torch.tensor(seq,device=backbone)
            pos=[i for i in POSITIONS if i<len(seq)]
            idx=torch.tensor(pos,device=backbone)
            x=net.base_model(ids[None,:-1],use_cache=False).last_hidden_state[0,idx-1].contiguous().cuda()
            if x.dtype!=torch.float32:
                raise ValueError("Expected FP32 backbone features")
            h=F.pad(x,(0,16))
            h[:,-16]=1.
            data.append((key,pos,ids[idx].cuda(),x,h))
        w=head.weight.detach().cuda()
        del net,head
        gc.collect()
        torch.cuda.empty_cache()
        rows=[]
        for op,dtype,transformed in variants(w):
            low=transformed.to(dtype)
            for key,pos,y,x,h in data:
                rz=torch.mm(x,w.T)
                ref=torch.log_softmax(rz.double(),-1)
                vals=metrics(h,w,transformed,low,rz,ref,ref.exp(),y)
                for idx,vec in zip(pos,vals):
                    rows.append(dict(doc=key,position=idx,operation=op,**dict(zip(FIELDS,vec))))
    dest=FC/"calibration.csv.gz" if cal else RESULTS/"heldout.csv.gz"
    write_rows(dest,rows)
    meta=dict(lock=args.lock,model="EleutherAI/pythia-1b",revision=REV,file_sha256=hashes,
              corpus_sha256=CORPORA["newsgroups"][1],document_ids_sha256=digest("\n".join(k for k,_ in docs).encode()),
              token_sequence_sha256=digest(json.dumps([seq for _,seq in docs],separators=(",",":")).encode()),
              short_documents=sum(len(seq)<129 for _,seq in docs),observations_sha256=file_sha(dest),
              parameters=count,head_shape=list(w.shape),tied=tied,backbone_device=backbone,
              backbone_dtype="float32",head_device="cuda",tokenizer=tok.__class__.__name__,
              torch=str(torch.__version__),cuda=torch.version.cuda,accelerate=accelerate.__version__,
              transformers=transformers.__version__,numpy=np.__version__,device=torch.cuda.get_device_name(),
              capability=list(torch.cuda.get_device_capability()),torch_allocated_peak_bytes=torch.cuda.max_memory_allocated(),
              elapsed_seconds=time.perf_counter()-start,tf32=False,bf16_reduced_reduction=False,fp16_reduced_reduction=False)
    if cal:
        dump(FC/"predictions.json",dict(provenance=meta,predictions=predict(dest)))
    else:
        fit=json.loads((FC/"predictions.json").read_text(encoding="utf8"))
        if fit["provenance"]["backbone_device"]!=backbone or predict(FC/"calibration.csv.gz")!=fit["predictions"]:
            raise ValueError("Backbone or frozen forecast replay mismatch")
        dump(RESULTS/"run.json",meta)
        dump(RESULTS/"summary.json",evaluate(fit["predictions"],dest))
    print(args.stage,len(docs),len(rows),dest,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("calibrate","reveal"))
    ap.add_argument("--lock",required=True)
    ap.add_argument("--model",type=Path,required=True)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--backbone",choices=("cuda","cpu"),default="cuda")
    run(ap.parse_args())
