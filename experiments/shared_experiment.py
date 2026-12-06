"""Fit and forecast from training documents, or reveal the separately locked validation experiment."""
import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np

import shared_model as sm

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "forecasts/shared"
RESULTS = ROOT / "results/shared"
HASHES = {"brown":"9b275f9b3b95d7bd66ccfb7cd259f445a13bbe5d1f4107aba09fd3e8364bafa6",
          "movie_reviews":"a41211ae685019137410268134db6a1a14428c89b671eb83056151a878539008"}


def feature_rows(args, stage, previous=None):
    import torch
    from checkpoint import get_model
    model, tokenizer = get_model(args.model_dir)
    torch.set_num_threads(2)
    indices = (11,23,35,47)
    vectors, labels, ids = [], [], {}
    for source, sha in HASHES.items():
        path = args.corpora_dir / (source + ".zip")
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Wrong archive for {source}")
        pattern = r"brown/c[a-z]\d\d" if source == "brown" else r"movie_reviews/(pos|neg)/cv\d+_\d+\.txt"
        with zipfile.ZipFile(path) as data:
            key = lambda t: hashlib.sha256(("lattice-shared-head-v1|" + t).encode()).digest()
            names = sorted((n for n in data.namelist() if re.fullmatch(pattern,n)), key=key)
            start = 0 if stage == "train" else 1 + names.index(previous[source][-1])
            ids[source] = []
            for name in names[start:]:
                text = data.read(name).decode("ascii")
                if source == "brown":
                    text = " ".join(t.rsplit("/", 1)[0] for t in text.split())
                tokens = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=49)
                if len(tokens) < 49:
                    continue
                with torch.inference_mode():
                    out = model.gpt_neox(torch.tensor([tokens[:48]]), use_cache=False).last_hidden_state
                vectors.extend(out[0,list(indices)].double().cpu().numpy())
                for i in indices:
                    label_text = tokenizer.decode([tokens[i+1]], clean_up_tokenization_spaces=False).lstrip().lower()
                    c = label_text[:1]
                    labels.append(min((ord(c)-97)//4, 5) if c and "a" <= c <= "z" else 6)
                ids[source].append(name)
                if len(ids[source]) == (96 if stage == "train" else 48):
                    break
            if len(ids[source]) != (96 if stage == "train" else 48):
                raise ValueError(f"Too few documents in {source}")
    return np.asarray(vectors), np.asarray(labels), ids


def transformed(raw, mean, projection, scale):
    return np.column_stack(((raw - mean) @ projection / scale, np.full(len(raw), .45)))


def forecast(args):
    from checkpoint import git_lock
    git_lock(args.lock, ROOT / "docs/SHARED_PREREG.md")
    LOCK.mkdir(parents=True, exist_ok=True)
    raw, y, train = feature_rows(args, "train")
    mean = raw.mean(axis=0)
    _, _, vt = np.linalg.svd(raw - mean, full_matrices=False)
    projection = vt[:8].T
    scale = np.sqrt((((raw - mean) @ projection)**2).sum(axis=1).mean())
    x = transformed(raw, mean, projection, scale)
    arrays = dict(mean=mean, projection=projection, scale=scale, X=x, y=y, times=sm.TIMES)
    meta = {"protocol_commit":args.lock, "training_documents":train, "parameters":63,
            "feature_dimension":9, "contexts_per_document":4, "widths":{}}
    for h in sm.WIDTHS:
        w, directions, status = sm.train_and_predict(x, y, h)
        arrays[f"w{h}"] = w
        arrays.update({f"h{h}_{key}":v for key,v in directions.items()})
        meta["widths"][str(h)] = status
        print(h, status, flush=True)
    np.savez_compressed(LOCK / "predictions.npz", **arrays)
    (LOCK / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def reveal(args):
    from checkpoint import git_lock
    for path in (ROOT/"docs/SHARED_PREREG.md", LOCK/"manifest.json", LOCK/"predictions.npz",
                 ROOT/"experiments/shared_model.py", ROOT/"experiments/shared_experiment.py"):
        # git_lock normally normalizes text newlines; binaries are checked exactly here.
        if path.suffix == ".npz":
            import subprocess
            locked = subprocess.check_output(["git", "show", f"{args.lock}:{path.relative_to(ROOT).as_posix()}"], cwd=ROOT)
            if locked != path.read_bytes():
                raise ValueError("The sealed numerical forecast differs")
        else:
            git_lock(args.lock, path)
    meta = json.loads((LOCK/"manifest.json").read_text())
    f = np.load(LOCK/"predictions.npz")
    raw, y, docs = feature_rows(args, "validation", meta["training_documents"])
    val = transformed(raw, f["mean"], f["projection"], f["scale"])
    x, target = f["X"], np.eye(sm.K)[f["y"]]
    RESULTS.mkdir(parents=True, exist_ok=True)
    arrays = {"X_valid":val, "y_valid":y}
    for h in sm.WIDTHS:
        config = meta["widths"][str(h)]
        w, direction = f[f"w{h}"], f[f"h{h}_full"][0]
        kwargs = dict(h=h, eta=config["eta"], ridge=config["ridge"])
        trajectories = []
        for seed in sm.SEEDS:
            trajectories.append(sm.paired_run(x, target, w, direction, seed=seed, **kwargs))
        arrays[f"h{h}_branches"] = np.stack(trajectories)
        arrays[f"h{h}_exact"] = sm.paired_run(x, target, w, direction, seed=0, exact=True, **kwargs)
        print(f"Completed h={h}",flush=True)
    np.savez_compressed(RESULTS/"measurements.npz", **arrays)
    (RESULTS/"manifest.json").write_text(json.dumps({"forecast_commit":args.lock, "validation_documents":docs,
                   "seeds":sm.SEEDS, "times":sm.TIMES}, indent=2) + "\n", encoding="utf-8")
    from shared_score import score
    score(RESULTS / "scores.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["forecast", "reveal"])
    p.add_argument("--lock", required=True)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--corpora-dir", type=Path, required=True)
    args = p.parse_args()
    forecast(args) if args.stage == "forecast" else reveal(args)
