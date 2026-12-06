"""Calibrate and score final-logit BF16 on the frozen Pythia-70m trajectory."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import platform
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STEPS = (0, 512, 4000, 16000, 32000, 64000, 96000, 143000)
POSITIONS = (8, 16, 24, 32, 40, 48, 56, 64)
CENTERS = ("raw", "weighted", "max", "mean")
PREDICTORS = ("zero", "kl", "labeled", "fisher", "binade")
SALT = b"pythia-bf16-trajectory-v1|"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def filehash(path):
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(2**20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n",encoding="utf8")


def write_csv(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("wb") as f, gzip.GzipFile(fileobj=f, filename="", mode="wb",mtime=0) as zipped:
        with io.TextIOWrapper(zipped,encoding="utf8",newline="") as text:
            writer=csv.DictWriter(text,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def read_csv(path):
    with gzip.open(path,"rt",encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def check_lock(commit,relative):
    cmd=["git","-C",str(ROOT),"show",f"{commit}:{relative}"]
    frozen=subprocess.check_output(cmd)
    current=(ROOT/relative).read_bytes()
    # Git may normalize text line endings. Binary payloads must be byte-identical.
    if frozen!=current and (relative.endswith(".gz") or frozen.replace(b"\r\n",b"\n")!=current.replace(b"\r\n",b"\n")):
        raise ValueError(f"{relative} differs from {commit}")


def select_inputs(corpus,tokenizer,stage,calibration_docs):
    # Index only ID hashes and byte offsets. Decode text for the selected partition alone.
    offsets=[]
    with corpus.open("rb") as f:
        while line:=f.readline():
            if line.startswith(b"# newdoc id = "):
                ident=line.split(b" = ",1)[1].strip()
                offsets.append((digest(SALT+ident), f.tell()-len(line)))
        size=f.tell()
    ends=[v for _,v in offsets[1:]]+[size]
    ordered=sorted((name,start,end) for (name,start),end in zip(offsets,ends))
    docs,ids=[],[]
    if stage=="score":
        if len(calibration_docs)!=32:
            raise ValueError("Unexpected calibration count")
        ordered=[x for x in ordered if x[0]>calibration_docs[-1]]
    count=32 if stage=="calibrate" else 64
    with corpus.open("rb") as f:
        for name,start,end in ordered:
            f.seek(start)
            lines=f.read(end-start).decode("utf8").splitlines()
            joined=" ".join(s.removeprefix("# text = ") for s in lines if s.startswith("# text = "))
            tokens=tokenizer.encode(joined,add_special_tokens=False,truncation=True,max_length=65)
            if len(tokens)==65:
                docs.append(name)
                ids.append(tokens)
                if len(docs)==count:
                    break
    if len(docs)!=count or set(docs)&set(calibration_docs):
        raise ValueError("Invalid document selection")
    return docs,ids


def metrics(z,target):
    import torch
    z=np.asarray(z,dtype=np.float64)
    norm=z.max()
    exp=np.exp(z-norm)
    p=exp/exp.sum()
    ctr=(0.,float(p@z),float(norm),float(z.mean()))
    out=[]
    for kind,a in zip(CENTERS,ctr):
        v=z-a
        # Exact nearest-even binary rounding from binary64, including tiny inputs.
        # Realize the rounded representative in native torch.bfloat16 storage.
        _,exponent=np.frexp(np.abs(v))
        spacing=np.exp2(np.where(v==0.,-133,np.maximum(exponent.astype(np.int32)-8,-133)))
        rounded=np.rint(v/spacing)*spacing
        native=torch.from_numpy(rounded).to(torch.bfloat16).double().numpy()
        if not np.array_equal(native,rounded):
            raise ValueError("Nonrepresentable reference rounding")
        if kind=="raw" and not np.array_equal(native,torch.from_numpy(z.astype(np.float32)).bfloat16().double().numpy()):
            raise ValueError("Raw cast disagrees with native FP32-to-BF16")
        e=native-v
        pe=float(p@e)
        # Normalize around the largest perturbed logit, also for non-small errors.
        qlog=v+e
        qnorm=qlog.max()
        ln_ratio=(qnorm-(norm-a))+np.log(np.exp(qlog-qnorm).sum())-np.log(exp.sum())
        kl=ln_ratio-pe
        bound_radius=np.abs(v)/256+2.**-134
        if np.any(np.abs(e)>bound_radius+1e-15):
            raise ValueError("Rounding exceeded the registered box")
        cert=float(.5*p@(np.square(bound_radius)*np.exp(bound_radius)))
        if kl< -1e-10 or kl>cert+1e-10:
            raise ValueError("Certificate violation")
        out.append(dict(center=kind,offset=a,clean_ce=float(np.log(exp.sum())+(norm-z[target])),
                        kl=float(kl),hard=float(ln_ratio-e[target]),max_round_error=float(np.max(np.abs(e))),
                        box_quadratic=float(.5*(p@np.square(v))/256**2),
                        certificate=cert,fisher=float(.5*p@np.square(e-pe)),
                        binade=float((p*(1-p))@np.square(spacing)/24)))
    return out


def evaluate_checkpoint(model_dir, step, inp, docs):
    import torch
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(model_dir,local_files_only=True,
            torch_dtype=torch.float32,attn_implementation="eager",use_safetensors=True).eval()
    rows=[]
    rows_digest=hashlib.sha256()
    for lo in range(0,len(docs),4):
        part=inp[lo:lo+4]
        scores=model(part,use_cache=False).logits[:,[t-1 for t in POSITIONS],:].contiguous().numpy()
        rows_digest.update(scores.tobytes())
        for j,sample in enumerate(scores):
            for pos,z in zip(POSITIONS,sample):
                target=int(part[j,pos])
                row_sha=digest(z.tobytes())
                for record in metrics(z,target):
                    rows.append(dict(step=step,doc=docs[lo+j],position=pos,row_sha=row_sha,**record))
    return rows,rows_digest.hexdigest()


def run(args):
    import torch
    import transformers
    from transformers import AutoTokenizer
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(4)
    forecasts=ROOT/"forecasts/trajectory"
    resultdir=ROOT/"results/trajectory"
    check_lock(args.protocol_lock,"docs/TRAJECTORY_PREREG.md")
    fmanifest={}
    if args.stage=="score":
        if not args.forecast_lock:
            raise ValueError("Supply the numerical forecast lock")
        for name in ("manifest.json","rows.csv.gz","predictions.json"):
            check_lock(args.forecast_lock,"forecasts/trajectory/"+name)
        fmanifest=json.loads((forecasts/"manifest.json").read_text())
    folder=forecasts if args.stage=="calibrate" else resultdir
    sources=json.loads((args.cache/("expected-sources.json" if args.step is not None else "sources.json")).read_text())
    if sources["checkpoints"]["143000"]["revision"]!="de3e4e2d6cbb3b1a51f90fe153ea51fcd8c7c852":
        raise ValueError("Use the official full FP32 step143000 archive for trajectory comparability")
    corpus=args.cache/sources["corpus"]["file"]
    if filehash(corpus)!=sources["corpus"]["sha256"]:
        raise ValueError("Corpus checksum mismatch")
    stages=(args.step,) if args.step is not None else STEPS
    if args.step is not None and args.stage!="calibrate":
        raise ValueError("Partial execution supported only for calibration")
    for step in stages:
        for name,meta in sources["checkpoints"][str(step)]["official_files"].items():
            if filehash(args.cache/str(step)/name)!=meta["sha256"]:
                raise ValueError(f"Source mismatch at {step}/{name}")
    if fmanifest and fmanifest["sources"]!=sources:
        raise ValueError("Calibration and validation must use identical model and corpus bytes")
    tokenizer=AutoTokenizer.from_pretrained(args.cache/"143000",local_files_only=True)
    docs,tokens=select_inputs(corpus,tokenizer,args.stage,fmanifest.get("documents",[]))
    inp=torch.tensor(tokens)
    all_rows=[]
    checkpoints={}
    numerical_seconds={}
    start=time.monotonic()
    with threadpool_limits(limits=1,user_api="blas"), torch.inference_mode():
        for step in stages:
            cache_key=digest(json.dumps([filehash(Path(__file__)),args.protocol_lock,args.forecast_lock,
                  sources["checkpoints"][str(step)],sources["corpus"],docs,digest(inp.numpy().tobytes()),
                  torch.__version__,transformers.__version__,np.__version__],sort_keys=True).encode())
            partial=args.cache/"private-recovery"/args.stage/cache_key
            marker=partial/"verified.json"
            archive=partial/"rows.csv.gz"
            if marker.exists() and archive.is_file() and json.loads(marker.read_text())["archive_sha"]==filehash(archive):
                records=read_csv(archive)
                for record in records:
                    for k in record:
                        if k in ("step","position"):
                            record[k]=int(record[k])
                        elif k not in ("doc","row_sha","center"):
                            record[k]=float(record[k])
                saved=json.loads(marker.read_text())
                tensor_sha=saved["tensor_sha"]
                numerical_seconds[str(step)]=saved["numerical_seconds"]
            else:
                began=time.monotonic()
                records,tensor_sha=evaluate_checkpoint(args.cache/str(step),step,inp,docs)
                numerical_seconds[str(step)]=time.monotonic()-began
                token=uuid.uuid4().hex
                temp_archive=archive.with_name(token+".csv.gz")
                temp_marker=marker.with_name(token+".json")
                write_csv(temp_archive,records)
                write_json(temp_marker,{"archive_sha":filehash(temp_archive),"tensor_sha":tensor_sha,
                                       "numerical_seconds":numerical_seconds[str(step)]})
                temp_archive.replace(archive)
                temp_marker.replace(marker)
            all_rows.extend(records)
            checkpoints[str(step)]=tensor_sha
            print(f"{args.stage} step {step}, elapsed {time.monotonic()-start:.1f}s",flush=True)
    if args.step is not None:
        return
    write_csv(folder/"rows.csv.gz",all_rows)
    transport={}
    for step in STEPS:
        note=args.cache/str(step)/"transport.json"
        transport[str(step)]=json.loads(note.read_text()) if note.is_file() else {"source":"official safetensors"}
    manifest=dict(stage=args.stage,protocol_lock=args.protocol_lock,forecast_lock=args.forecast_lock,
        sources=sources,weight_transport=transport,documents=docs,token_tensor_sha256=digest(inp.numpy().tobytes()),row_tensor_sha256=checkpoints,
        rows_sha256=filehash(folder/"rows.csv.gz"),positions=POSITIONS,device="CPU eager FP32",
        python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__,
        numpy=np.__version__,measurement_program_sha256=filehash(Path(__file__)),
        inference_and_scoring_seconds_by_step=numerical_seconds,stage_process_seconds=time.monotonic()-start)
    if args.stage=="calibrate":
        preds={}
        for step in STEPS:
            rows=[x for x in all_rows if x["step"]==step and x["center"]=="raw"]
            preds[str(step)]={k:(0. if k=="zero" else float(np.mean([x["hard" if k=="labeled" else k] for x in rows]))) for k in PREDICTORS}
        write_json(folder/"predictions.json",preds)
    write_json(folder/"manifest.json",manifest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("calibrate","score"))
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--protocol-lock",required=True)
    parser.add_argument("--forecast-lock")
    parser.add_argument("--step",type=int,choices=STEPS,help="Cache one calibrated checkpoint privately")
    run(parser.parse_args())

