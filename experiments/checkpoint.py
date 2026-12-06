"""Forecast from clean Pythia logits, then separately reveal native and grid losses."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import tarfile
import tempfile
from urllib.request import Request, urlopen
import zipfile

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "checkpoint"
PROTOCOL = ROOT / "docs" / "CHECKPOINT_PREREG.md"
FORECAST = OUT / "predictions.csv"
META = OUT / "provenance.json"
REV = "cf967c0a9a04383db6f7b1108d86b2962634b4ac"
MODEL_REPO = "EleutherAI/pythia-14m"
MODEL_FILES = {
    "model.safetensors": "116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1",
    "config.json": "f97f966a66c444890ed461fff2a51eefb15d74303df05b948124719f199b0b17",
    "tokenizer.json": "870f4e2baa6b683221fa52004d5d6f40ab8c9d31961617304b78c910c2c3caf2",
}
CORPORA = {
    "inaugural": (
        "https://raw.githubusercontent.com/nltk/nltk_data/17405d94697b6f3ce0ae79334d29be1bec75fff3/packages/corpora/inaugural.zip",
        "b3b2cb7bd82697b58ff79c75af20ab963810d191a8c3d1f7c240f98e5d27a895",
    ),
    "newsgroups": (
        "https://ndownloader.figshare.com/files/5975967",
        "8f1b2514ca22a5ade8fbb9cfa5727df95fa587f4c87b786e15c759fa66d95610",
    ),
}
WIDTHS = (1, 8, 32, 128)
POSITIONS = tuple(range(8, 129, 8))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def document_key(path):
    return digest(("lattice-check-v1|" + path).encode())


def git_lock(rev, path):
    rel = path.relative_to(ROOT).as_posix()
    locked = subprocess.check_output(["git", "show", f"{rev}:{rel}"], cwd=ROOT)
    if locked.replace(b"\r\n", b"\n") != path.read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError(f"Current {rel} differs from its specified Git lock.")


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def load_archive(source, cache):
    url, sha = CORPORA[source]
    path = cache / sha
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        candidates = [url]
        if source == "newsgroups":
            candidates += ["https://people.csail.mit.edu/jrennie/20Newsgroups/20news-bydate.tar.gz",
                           "https://figshare.com/ndownloader/files/5975967"]
        for candidate in candidates:
            try:
                with urlopen(Request(candidate, headers={"User-Agent": "pythia-checkpoint-study/1.0"}), timeout=45) as response:
                    data = response.read()
                if digest(data) != sha:
                    raise ValueError("Archive checksum mismatch")
                path.write_bytes(data)
                break
            except (OSError, ValueError) as exc:
                reason = exc
        else:
            raise RuntimeError(f"No verified archive for {source}") from reason
    raw = path.read_bytes()
    if digest(raw) != sha:
        raise ValueError(f"Wrong cached archive for {source}")
    return raw


def document_inputs(source, cache, tokenizer):
    raw = load_archive(source, cache)
    if source == "inaugural":
        archive = zipfile.ZipFile(io.BytesIO(raw))
        names = [name for name in archive.namelist() if re.fullmatch(r"inaugural/\d{4}-.+\.txt", name)]
        reader = archive.read
    else:
        archive = tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz")
        members = {m.name.removeprefix("./"): m for m in archive.getmembers()
                   if m.isfile() and re.fullmatch(r"(?:\./)?20news-bydate-test/[^/]+/\d+", m.name)}
        names = list(members)

        def reader(name):
            with archive.extractfile(members[name]) as f:
                return f.read()

    with archive:
        selected = 0
        for name in sorted(names, key=document_key):
            data = reader(name)
            if source == "newsgroups":
                text = data.decode("latin1").replace("\r\n", "\n").replace("\r", "\n").partition("\n\n")[2]
            else:
                try:
                    text = data.decode("utf8")
                except UnicodeDecodeError:
                    text = data.decode("latin1")
            ids = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=129)
            if len(ids) == 129:
                yield document_key(name), ids
                selected += 1
                if selected == 32:
                    break
        if selected != 32:
            raise ValueError(f"Only {selected} eligible documents in {source}")


def get_model(path):
    if path is None:
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(MODEL_REPO, revision=REV, allow_patterns=[
            *MODEL_FILES, "tokenizer_config.json", "special_tokens_map.json",
        ]))
    for name, sha in MODEL_FILES.items():
        if digest((path / name).read_bytes()) != sha:
            raise ValueError(f"Model hash mismatch for {name}")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=torch.float32,
                                                attn_implementation="eager").cpu().eval()
    return model, tokenizer


def clean(z, target):
    maximum = z.max()
    exp = np.exp(z - maximum)
    p = exp / exp.sum()
    logz = maximum + np.log(exp.sum())
    return p, float(logz), float(logz - z[target])


def forecasts(z, p, loss):
    k = len(z)
    descending = np.sort(z)[::-1]
    gaps = -np.diff(descending)
    ranks = np.arange(1, k)
    span = float(np.ptp(z))
    bound = float(np.log(k * p.max()))
    max_abs = max(abs(z.max()), abs(z.min()))
    bf_spacing = 2.0 ** (np.frexp(max_abs)[1] - 8) if max_abs else 2.0**-133
    for h in WIDTHS:
        coarse = span <= h
        fisher = h**2 * (1.0 - np.sum(p * p)) / 24
        forecast = bound + np.sum(gaps * np.log((ranks + (k - ranks) * np.exp(-float(h))) / k)) / h if coarse else fisher
        yield h, dict(clean_ce=loss, entropy=-np.sum(p * np.log(p)), peak=p.max(), span=span,
                      bf16_spacing_upper=bf_spacing, native_strong=float(bf_spacing >= span),
                      plateau=bound, flat_excess=np.log(k) - loss, high_resolution=fisher,
                      coarse=float(coarse), forecast_excess=forecast, forecast_flat=max(0.0, 1 - span / h))


def phase_measure(z, target, h, seed, direct):
    """Integrate the piecewise-constant probabilities and evaluate the sampled phases."""
    k = len(z)
    levels = np.floor(z / h)
    thresholds = 1 - (z / h - levels)
    order = np.argsort(thresholds, kind="stable")
    th = thresholds[order]
    lower = h * levels
    ref = lower.max()
    masses = np.exp(lower - ref)
    initial = masses.sum()
    cumulative = np.r_[0., np.cumsum(masses[order])]
    lognorm = ref + np.log(initial + np.expm1(float(h)) * cumulative)
    widths = np.diff(np.r_[0., th, 1.])
    # In state j, entries at the preceding j thresholds have rounded up.
    rank = int(np.searchsorted(th, thresholds[target], side="right"))
    nll = lognorm - (lower[target] + h * (np.arange(k + 1) >= rank))
    exact_ce = np.sum(widths * nll)
    exact_mix = -np.log(np.sum(widths * np.exp(-nll)))
    rng = np.random.default_rng(seed)
    u = rng.random(256)
    states = np.searchsorted(th, u, side="right")
    sampled = nll[states]
    flat = np.floor(z.min() / h + u) == np.floor(z.max() / h + u)
    error = 0.0
    if direct:
        check = rng.random()
        values = h * np.floor(z / h + check)
        actual = clean(values, target)[2]
        error = abs(actual - nll[np.searchsorted(th, check, side="right")])
        if error > 2e-8:
            raise AssertionError(f"Threshold scorer differs from direct logits by {error}")
    return dict(draw_ce=float(sampled.mean()), ensemble_ce=float(-np.log(np.exp(-sampled).mean())),
                exact_ce=float(exact_ce), exact_ensemble_ce=float(exact_mix), flat=float(flat.mean()),
                phase_sd=float(sampled.std(ddof=1)), direct_error=error)


def averages(cells):
    return {key: float(np.mean([c[key] for c in cells])) for key in cells[0]}


def run(args):
    git_lock(args.lock, PROTOCOL)
    if args.stage == "score":
        for path in (FORECAST, META):
            git_lock(args.lock, path)
        with FORECAST.open(encoding="utf-8", newline="") as f:
            registered = {(r["source"], r["doc"], int(r["h"])): r for r in csv.DictReader(f)}
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    model, tokenizer = get_model(args.model_dir)
    rows, manifest = [], {}
    for source in CORPORA:
        manifest[source] = []
        for doc, ids in document_inputs(source, args.cache, tokenizer):
            manifest[source].append(doc)
            with torch.inference_mode():
                x = torch.tensor(ids[:-1]).unsqueeze(0)
                tensor = model(x, use_cache=False).logits[0, np.array(POSITIONS) - 1].cpu()
            values = tensor.numpy().astype(np.float64)
            if args.stage == "score":
                native = tensor.to(torch.bfloat16).float().numpy().astype(np.float64)
            by_width = {h: [] for h in WIDTHS}
            for i, (pos, z) in enumerate(zip(POSITIONS, values)):
                y = ids[pos]
                p, logz, loss = clean(z, y)
                if args.stage == "predict":
                    for h, cell in forecasts(z, p, loss):
                        by_width[h].append(cell)
                else:
                    _, native_logz, native_loss = clean(native[i], y)
                    native_kl = native_logz - logz - np.dot(p, native[i] - z)
                    for h in WIDTHS:
                        key = f"lattice-phase-v1|{source}|{doc}|{pos}|{h}".encode()
                        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
                        cell = phase_measure(z, y, h, seed, i == 0)
                        exact_gap = cell["exact_ce"] - loss
                        upper = float(np.log(len(z) * p.max()))
                        cell["exact_bound_violation"] = max(-exact_gap, exact_gap - upper, 0.)
                        cell.update(clean_ce=loss, native_excess=native_loss-loss, native_kl=native_kl)
                        by_width[h].append(cell)
            for h, cells in by_width.items():
                result = averages(cells)
                if args.stage == "score":
                    result["direct_error"] = max(c["direct_error"] for c in cells)
                    result["exact_bound_violation"] = max(c["exact_bound_violation"] for c in cells)
                    f = registered[source, doc, h]
                    if abs(result["clean_ce"] - float(f["clean_ce"])) > 1e-7:
                        raise ValueError("Clean data differ from the prediction lock.")
                    result.update(exact_excess=result["exact_ce"]-result["clean_ce"],
                                  draw_excess=result["draw_ce"]-result["clean_ce"],
                                  ensemble_excess=result["ensemble_ce"]-result["clean_ce"])
                    for key in ("forecast_excess", "forecast_flat", "high_resolution", "flat_excess", "plateau",
                                "coarse", "native_strong", "span", "bf16_spacing_upper"):
                        result[key] = float(f[key])
                rows.append(dict(source=source, doc=doc, h=h, **result))
        print(f"{args.stage} {source}: {len(manifest[source])} documents", flush=True)
    if args.stage == "predict":
        save_csv(FORECAST, rows)
        save_json(META, dict(model=MODEL_REPO, revision=REV, model_files=MODEL_FILES,
            archives={s: v[1] for s,v in CORPORA.items()}, selection_hash=digest(json.dumps(manifest, sort_keys=True).encode()),
            documents={s:len(v) for s,v in manifest.items()}, targets_per_document=len(POSITIONS), device="CPU FP32",
            python=platform.python_version(), torch=str(torch.__version__), transformers=transformers.__version__,
            numpy=np.__version__, protocol_lock=args.lock))
    else:
        save_csv(OUT / "observations.csv", rows)
        summarize(rows)


def summarize(rows):
    summary = []
    for source in CORPORA:
        for h in WIDTHS:
            selected = [r for r in rows if r["source"] == source and r["h"] == h]
            rng = np.random.default_rng(1827)
            index = rng.integers(len(selected), size=(4000, len(selected)))
            keys = [k for k in selected[0] if k not in ("source", "doc", "h")]
            metrics = {}
            for key in keys:
                a = np.array([r[key] for r in selected])
                lo, hi = np.quantile(a[index].mean(axis=1), [.025,.975])
                metrics[key] = dict(mean=float(a.mean()), lo=float(lo), hi=float(hi))
            bound = metrics["plateau"]["mean"]
            ratios = {k:metrics[k]["mean"]/bound for k in ("forecast_excess","exact_excess","draw_excess")}
            summary.append(dict(source=source, h=h, metrics=metrics, saturation=ratios,
                max_direct_error=max(r["direct_error"] for r in selected),
                max_exact_bound_violation=max(r["exact_bound_violation"] for r in selected),
                specificity_pass=(metrics["native_strong"]["mean"] <= .01 and metrics["native_kl"]["mean"] < .001
                                  and abs(metrics["native_excess"]["mean"]) < .002)))
    save_json(OUT/"summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["predict","score"])
    parser.add_argument("--lock", required=True, help="Committed pre-registration or prediction revision.")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir())/"logit-lattice-corpora")
    os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
    run(parser.parse_args())
