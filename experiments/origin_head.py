"""Learn a folded output projection on calibration documents, then score separate documents."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from transformers import AutoModelForCausalLM, AutoTokenizer

from checkpoint import POSITIONS, digest, document_key, git_lock, load_archive

ROOT = Path(__file__).resolve().parents[1]
FORECASTS = ROOT / "forecasts/origin"
PROTOCOL = ROOT / "docs/ORIGIN_PREREG.md"
MODELS = {
    "pythia70": ("a39f36b100fe8a5377810d56c3f4789b9c53ac42","ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15"),
    "distilgpt2": ("2290a62682d06624634c1f46a6ad5be0f47f38aa","e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b")}
GRID = [0., .5, .75, .9, .95, .975, .99, 1., 1.01, 1.025, 1.05, 1.1, 1.25, 1.5, 2.]
BASELINES = ("mean", "alpha", "bias")


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, indent=2)+"\n", encoding="utf8")


def panel(cache, tokenizers, stage):
    with (ROOT/"results/checkpoint/predictions.csv").open(newline="", encoding="utf8") as f:
        old = {r["doc"] for r in csv.DictReader(f) if r["source"] == "newsgroups"}
    with gzip.open(ROOT/"results/gemm/14m.csv.gz", "rt", newline="", encoding="utf8") as f:
        gemm = {r["doc"] for r in csv.DictReader(f)}
    if (len(old),len(gemm)) != (32,128):
        raise ValueError("Previous panels changed")
    available, excluded = [], set()
    matched_old, matched_gemm = set(), set()
    archive = load_archive("newsgroups", cache)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r|gz") as tar:
        for member in tar:
            path = member.name.removeprefix("./")
            if not member.isfile() or not re.fullmatch(r"20news-bydate-(train|test)/[^/]+/\d+", path):
                continue
            train = path.startswith("20news-bydate-train/")
            if not train:
                old_id = document_key(path)
                gemm_id = digest(("lattice-native-gemm-v1|"+path).encode())
                if old_id not in old and gemm_id not in gemm:
                    continue
                if old_id in old:
                    matched_old.add(old_id)
                if gemm_id in gemm:
                    matched_gemm.add(gemm_id)
            with tar.extractfile(member) as f:
                body = f.read().replace(b"\r\n",b"\n").replace(b"\r",b"\n").partition(b"\n\n")[2]
            if train:
                available.append((digest(("lattice-origin-head-v1|"+path).encode()), body))
            else:
                excluded.add(digest(body))
    if matched_old != old or matched_gemm != gemm:
        raise ValueError("At least one earlier scored document was missing from the pinned archive")
    selected = []
    for key, body in sorted(available):
        body_sha = digest(body)
        if body_sha in excluded:
            continue
        ids = {k: tok.encode(body.decode("latin1"), add_special_tokens=False, truncation=True, max_length=129)
               for k,tok in tokenizers.items()}
        if all(len(v) == 129 for v in ids.values()):
            selected.append((key,ids))
            excluded.add(body_sha)
        if len(selected) == (64 if stage=="calibrate" else 192):
            break
    expected = 64 if stage == "calibrate" else 192
    if len(selected) != expected:
        raise ValueError("Insufficient eligible documents")
    return selected[:64] if stage=="calibrate" else selected[64:]


def net_and_features(name, directory, docs):
    files = {k: digest((directory/k).read_bytes()) for k in ("model.safetensors","config.json","tokenizer.json")}
    if files["model.safetensors"] != MODELS[name][1]:
        raise ValueError("Unexpected checkpoint")
    net = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True, torch_dtype=torch.float32,
                                              attn_implementation="eager").cuda().eval()
    head = net.get_output_embeddings()
    if head.bias is not None:
        raise ValueError("Nonzero output bias is outside this specification")
    w = head.weight.detach()
    tied = w.data_ptr() == net.get_input_embeddings().weight.data_ptr()
    idx = torch.tensor(POSITIONS, device="cuda")
    hidden, targets = [], []
    for _, d in docs:
        ids = torch.tensor(d[name], device="cuda")
        features = net.base_model(ids[:-1][None], use_cache=False).last_hidden_state[0,idx-1].contiguous()
        hidden.append(features)
        targets.append(ids[idx])
    return w, torch.stack(hidden), torch.stack(targets), {"file_sha256": files, "tied_embeddings": tied,
                                                             "reference_weight_shape": list(w.shape)}


def clean_stats(h, w):
    logp, origins, reference = [], [], []
    for x in h:
        z = torch.mm(x, w.T)
        ref = torch.log_softmax(z.double(),dim=-1)
        logp.append(ref)
        origins.append((ref.exp()*z).sum(dim=-1))
        reference.append(z)
    return torch.stack(logp), torch.stack(origins), torch.stack(reference)


def folded(w, v, b):
    updated = functional.pad(w - v, (0,16))
    updated[:,-16] = -b
    return updated


def scalar_records(h, w, v, b, refs, mu, z, targets=None, oracle=None, raw=False):
    rows = []
    if oracle is None:
        weights = w if raw else folded(w, v, b)
        wb = weights.bfloat16()
    for i,x in enumerate(h):
        if oracle:
            origin = mu[i] if oracle == "oracle_mu" else z[i].amax(-1).double()
            obs = (z[i].double()-origin[:,None]).to(torch.float32).bfloat16()
            fp = z[i].double() - origin[:,None]
        else:
            inputs = x
            if not raw:
                inputs = functional.pad(x, (0,16))
                inputs[:,-16] = 1.
            obs = torch.mm(inputs.bfloat16(), wb.T)
            if obs.dtype != torch.bfloat16 or not obs.is_cuda:
                raise AssertionError("Genuine CUDA BF16 product required")
            fp = torch.mm(inputs, weights.T)
            origin = x.double() @ v.double() + b
        logq = torch.log_softmax(obs.double(),dim=-1)
        p = refs[i].exp()
        kl = (p*(refs[i]-logq)).sum(dim=-1)
        metrics = [kl, (origin-mu[i])**2]
        if targets is not None:
            target = targets[i][:,None]
            reference_ce = -refs[i].gather(1,target)[:,0]
            ce = -logq.gather(1,target)[:,0]
            gauge = -torch.log_softmax(fp.double(),-1).gather(1,target)[:,0] - reference_ce
            metrics.extend([reference_ce, ce, gauge])
        rows.append(torch.stack(metrics,dim=-1))
    return torch.stack(rows).cpu().numpy()


def calibrate(name, w, h, refs, mu, z, manifest, docs):
    x = h.reshape(-1,h.shape[-1]).double().cpu().numpy()
    t = mu.flatten().cpu().numpy()
    m = w.mean(0)
    mean_weight = m.double().cpu().numpy()
    g = x @ mean_weight
    residual = t-g
    xc = x-x.mean(0)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    pc = vt[:8].T
    coeff = np.linalg.lstsq(xc @ pc, residual-residual.mean(), rcond=None)[0]
    correction = pc @ coeff
    b = float(residual.mean() - x.mean(0) @ correction)
    v = torch.as_tensor(mean_weight+correction, dtype=torch.float32, device=w.device)
    alpha_ls = float((g @ t)/(g @ g)) if g @ g > 0 else 0.
    def read(vv, bb):
        vals = scalar_records(h,w,vv,bb,refs,mu,z)
        return {"kl":float(vals[:,:,0].mean()),"origin_rms":float(np.sqrt(vals[:,:,1].mean()))}
    trials = [dict(alpha=a, **read(m*a, 0.)) for a in [*GRID,alpha_ls]]
    winner = min(trials,key=lambda a:a["kl"])
    bias = float(residual.mean())
    cal = dict(natural=trials[0], mean=trials[7], alpha=winner, bias=read(m,bias), learned=read(v,b))
    projected_diffs = {k: cal[k]["kl"] - cal["learned"]["kl"] for k in BASELINES}
    return dict(model=name, model_revision=MODELS[name][0], **manifest, n_cal_docs=len(docs), cal_docs=[k for k,_ in docs],
                v_fp32=v.cpu().tolist(), intercept=b, constant_baseline_intercept=bias, alpha=winner["alpha"],
                alpha_trials=trials, calibration=cal, heldout_kl_point_forecasts={k:a["kl"] for k,a in cal.items()},
                forecast_practical_ce_gain_using_calibration_kl=projected_diffs,
                forecast_joint_incremental_gate=all(delta>=.002 for delta in projected_diffs.values()),
                forecast_interpretation="Teacher-weighted calibration KL is used as a proxy to forecast held-out signed CE changes; the realized next-token loss and document intervals are unknown.")


def evaluate(fit,w,h,refs,mu,z,targets,docs):
    m = w.mean(0)
    zero = torch.zeros_like(m)
    v = torch.tensor(fit["v_fp32"],dtype=torch.float32,device=w.device)
    inputs = dict(natural=(zero,0.), mean=(m,0.), alpha=(m*fit["alpha"],0.),
                  bias=(m,fit["constant_baseline_intercept"]), learned=(v,fit["intercept"]),
                  natural_unpadded=(zero,0.), oracle_mu=(zero,0.), oracle_max=(zero,0.))
    rows = []
    for method,(vec,bias) in inputs.items():
        vals = scalar_records(h,w,vec,bias,refs,mu,z,targets,oracle=method if method.startswith("oracle") else None,
                              raw=method=="natural_unpadded")
        for i,(key,_) in enumerate(docs):
            for j,pos in enumerate(POSITIONS):
                rows.append(dict(doc=key,position=pos,method=method,
                                 **dict(zip(("kl","origin_squared_error","reference_ce","ce","fp_gauge_delta"),vals[i,j]))))
    return rows


def run(args):
    git_lock(args.lock,PROTOCOL)
    if args.stage == "score":
        for name in MODELS:
            git_lock(args.lock,FORECASTS/(name+".json"))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("CUDA native BF16 required")
    dirs = dict(zip(MODELS, (args.pythia,args.distil)))
    tokenizers = {k:AutoTokenizer.from_pretrained(p,local_files_only=True) for k,p in dirs.items()}
    docs = panel(args.cache, tokenizers, args.stage)
    outputs = FORECASTS if args.stage=="calibrate" else ROOT/"results/origin"
    outputs.mkdir(parents=True,exist_ok=True)
    for name,p in dirs.items():
        if args.model is not None and name != args.model:
            continue
        clock = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode(), torch.autocast(device_type="cuda",enabled=False):
            w,h,targets,manifest = net_and_features(name,p,docs)
            refs,mu,z = clean_stats(h,w)
            if args.stage == "calibrate":
                result = calibrate(name,w,h,refs,mu,z,manifest,docs)
                result["protocol_lock"] = args.lock
                save_json(outputs/(name+".json"),result)
            else:
                fit=json.loads((FORECASTS/(name+".json")).read_text(encoding="utf8"))
                if fit["file_sha256"] != manifest["file_sha256"]:
                    raise ValueError("Checkpoint configuration or tokenizer changed since calibration")
                if set(fit["cal_docs"]) & {d for d,_ in docs}:
                    raise ValueError("Calibration document in test set")
                rows=evaluate(fit,w,h,refs,mu,z,targets,docs)
                with (outputs/(name+".csv.gz")).open("wb") as raw:
                    with gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as gz:
                        with io.TextIOWrapper(gz,encoding="utf8",newline="") as f:
                            writer=csv.DictWriter(f, fieldnames=rows[0],lineterminator="\n")
                            writer.writeheader()
                            writer.writerows(rows)
                save_json(outputs/(name+"-run.json"),dict(lock=args.lock,**manifest, device=torch.cuda.get_device_name(),
                        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),seconds=time.perf_counter()-clock,
                        torch_version=str(torch.__version__),cuda_version=torch.version.cuda))
        del w,h,targets,refs,mu,z
        torch.cuda.empty_cache()
        print(args.stage,name,"completed",round(time.perf_counter()-clock,2),"seconds",flush=True)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["calibrate","score"])
    ap.add_argument("--lock",required=True)
    ap.add_argument("--pythia",type=Path,required=True)
    ap.add_argument("--distil",type=Path,required=True)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--model",choices=tuple(MODELS),help="Run one model while preserving the two-tokenizer document panel")
    run(ap.parse_args())

