"""Stream the precommitted external-utility study. Requires a Git seal."""
import argparse
import csv
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from selection import AUDIT, CHOICES, FAMILIES, digest_file, save, token_hash
from rank_native_api import Model, Runtime

ROOT=AUDIT.parents[1]
KL_POS=np.array([64,80,96,112])


def check_seal(rev,manifest):
    folder=Path(__file__).resolve().parent
    files=("PROTOCOL.md","selection.py","score.py","evaluate.py")
    for f in [*(folder/n for n in files),manifest.resolve()]:
        relative=f.relative_to(ROOT).as_posix()
        expected=subprocess.check_output(["git","-C",str(ROOT),"rev-parse",f"{rev}:{relative}"],text=True).strip()
        actual=subprocess.check_output(["git","-C",str(ROOT),"hash-object","--path="+relative,str(f)],text=True).strip()
        if actual!=expected:
            raise ValueError(f"A required study input differs from the stated Git seal: {relative}")


def log_probs(logits):
    y=np.asarray(logits,dtype=np.float64)
    y=y-y.max(axis=1,keepdims=True)
    return y-np.log(np.exp(y).sum(axis=1,keepdims=True))


def nll(logits,ids):
    if len(logits)!=127 or len(ids)!=128:
        raise ValueError("Expected all 127 conditional next-token predictions")
    output=[]
    for i in range(0,127,12):
        rows=log_probs(logits[i:i+12])
        target=ids[i+1:i+1+len(rows)]
        output.extend(-rows[np.arange(len(rows)),target])
    return float(np.mean(output))


def run(args):
    if digest_file(args.manifest)!=args.manifest_sha256:
        raise ValueError("Unrecognized external document manifest")
    check_seal(args.seal,args.manifest)
    manifest=json.loads(args.manifest.read_bytes())
    if manifest["locked_choices"]!=CHOICES or len(manifest["articles"])!=128:
        raise ValueError("Wrong external panel or fixed actions")
    args.output.mkdir(parents=True,exist_ok=True)
    args.work.mkdir(parents=True,exist_ok=True)
    runtime=Runtime(args.dll)
    summary={"manifest_sha256":args.manifest_sha256,"git_seal":args.seal,
             "runtime_sha256":digest_file(args.dll/"llama.dll"),"model_threads":args.threads,"families":{}}
    final_rows=[]
    with np.load(args.private_tokens,allow_pickle=False) as tokens:
        for family in FAMILIES:
            meta_file=args.captures/family/"meta.json"
            meta=json.loads(meta_file.read_bytes())
            old=manifest["original_captures"][family]
            if (digest_file(meta_file)!=old["meta_sha256"] or meta["names"]!=old["names"]
                    or meta["runtime_sha256"]!=summary["runtime_sha256"] or meta["backend"]!="cpu"):
                raise ValueError("The new evaluator differs from the primary CPU capture")
            ids=tokens[family]
            if ids.dtype.str!="<i4" or ids.shape!=(128,128):
                raise ValueError("Incorrect private token matrix")
            for row,info in zip(ids,manifest["articles"]):
                if token_hash(row)!=info["token_prefix_sha256"][family]:
                    raise ValueError("An article's token prefix differs from the public manifest")
            inventory={"teacher":meta["teacher_gguf_sha256"],**meta["distinct_tensor_candidates"]}
            if len(inventory)!=(5 if family==FAMILIES[0] else 4) or CHOICES[family] not in inventory:
                raise ValueError("Unexpected family candidate or rival count")
            v=meta["valid"]
            family_receipts={}
            with tempfile.TemporaryDirectory(dir=args.work,prefix=family+"-") as tmp:
                teacher=np.memmap(Path(tmp)/"teacher-four-positions.f32",mode="w+",dtype="<f4",shape=(128,4,v))
                try:
                    for name,signature in inventory.items():
                        path=args.library/"weights"/(signature+".gguf")
                        if digest_file(path)!=signature:
                            raise ValueError(f"Model weight digest mismatch at {family}/{name}")
                        clock=time.perf_counter()
                        model=Model(runtime,path,threads=args.threads,embeddings=False,context_size=128)
                        records=[]
                        try:
                            if model.v!=v:
                                raise ValueError("Unexpected native output dimension")
                            for idx,(seq,article) in enumerate(zip(ids,manifest["articles"])):
                                # Model.decode expects one-based output positions.
                                # All four KL outputs are contained in these 127 rows.
                                z,_=model.decode(seq,list(range(1,128)))
                                if z.dtype.str!="<f4" or z.shape!=(127,v) or not np.isfinite(z).all():
                                    raise ValueError("Invalid native score output")
                                document_nll=nll(z,seq)
                                if name=="teacher":
                                    teacher[idx]=z[KL_POS]
                                    position_kl=np.zeros(4,dtype=float)
                                else:
                                    teacher_lp=log_probs(teacher[idx])
                                    cand_lp=log_probs(z[KL_POS])
                                    position_kl=(np.exp(teacher_lp)*(teacher_lp-cand_lp)).sum(axis=1)
                                records.append({"family":family,"id":article["id"],"model":name,
                                    "forward_kl":float(position_kl.mean()),"nll_127":document_nll,
                                    **{"kl_at_"+str(pos):float(value) for pos,value in zip(KL_POS,position_kl)}})
                                del z
                        finally:
                            model.close()
                        final_rows.extend(records)
                        family_receipts[name]={"gguf":signature,"articles":len(records),"teacher_positions":512,
                                   "next_token_terms":127*len(records),"seconds":round(time.perf_counter()-clock,4)}
                        print(f"{family} {name} finished {len(records)} articles",flush=True)
                finally:
                    teacher._mmap.close()
            summary["families"][family]={"full_vocab":v,"locked_choice":CHOICES[family],"models":family_receipts}
    out=args.output/"article-scores.csv"
    partial=out.with_suffix(".partial.csv")
    with partial.open("w",encoding="utf8",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(final_rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(final_rows)
    if out.exists() and digest_file(out)!=digest_file(partial):
        raise FileExistsError("A competing score table already exists")
    partial.replace(out)
    summary["scores_sha256"]=digest_file(out)
    # Timings can differ on a repeat. Keep the original runtime receipt when
    # the identical score table has already been reproduced.
    receipt=args.output/"score-receipt.json"
    if receipt.exists():
        original=json.loads(receipt.read_bytes())
        if any(original[k]!=summary[k] for k in ("scores_sha256","manifest_sha256","git_seal","runtime_sha256")):
            raise ValueError("Existing score receipt differs")
    else:
        save(receipt,summary)
    from evaluate import evaluate
    evaluate(args.manifest,out,args.output)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","private-tokens","library","dll","captures","work","output"):
        ap.add_argument("--"+key,type=Path,required=True)
    ap.add_argument("--manifest-sha256",required=True)
    ap.add_argument("--seal",required=True)
    ap.add_argument("--threads",type=int,default=4)
    run(ap.parse_args())
