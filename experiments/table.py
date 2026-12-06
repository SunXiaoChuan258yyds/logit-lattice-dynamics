"""Forecast from text counts or train by independent hard-round evaluations. Run from any directory."""
import argparse
import hashlib
import json
import re
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
K = 27
STEPS = (16, 64, 256, 1024)
GRIDS = (0., .25, 8., 16.)
SEEDS = tuple(range(3101, 3109))
HASHES = {"brown": "9b275f9b3b95d7bd66ccfb7cd259f445a13bbe5d1f4107aba09fd3e8364bafa6",
          "movie_reviews": "a41211ae685019137410268134db6a1a14428c89b671eb83056151a878539008"}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def counts(corpus, cache, split):
    source = cache / (corpus + ".zip")
    if not source.exists():
        cache.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/{corpus}.zip"
        urllib.request.urlretrieve(url, source)
    if hashlib.sha256(source.read_bytes()).hexdigest() != HASHES[corpus]:
        raise ValueError("Corpus checksum differs")
    with zipfile.ZipFile(source) as archive:
        pattern = r"brown/c[a-z][0-9]{2}" if corpus == "brown" else r"movie_reviews/(pos|neg)/cv[^/]+\.txt"
        names = [name for name in archive.namelist() if re.fullmatch(pattern, name)]
        names.sort(key=lambda name: hashlib.sha256(("lattice-v1:" + name).encode()).digest())
        selected = names[:128] if split == "train" else names[128:224]
        assert len(selected) == (128 if split == "train" else 96)
        rows = []
        for name in selected:
            text = archive.read(name).decode("latin-1")
            if corpus == "brown":
                text = " ".join(word.rsplit("/", 1)[0] for word in text.split())
            text = re.sub("[^a-z]+", " ", text.lower()).strip()[:4097]
            encoded = np.array([0 if c == " " else ord(c)-96 for c in text], dtype=int)
            rows.append(np.bincount(K*encoded[:-1]+encoded[1:], minlength=K*K).reshape(K, K))
    return selected, np.asarray(rows)


def softmax(x):
    z = x - x.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def target(count):
    return .95 * count / count.sum(axis=1, keepdims=True) + .05 / K


def gap_parameters(pi, h):
    order = np.argsort(-pi, axis=1, kind="stable")
    prob = np.take_along_axis(pi, order, axis=1)
    tau = h * (np.arange(1, K) + K / np.expm1(h))
    terminal = -np.diff(prob, axis=1) * tau
    return order, tau, terminal


def forecast(count):
    pi = target(count)
    out = {}
    for h in (8., 16.):
        order, tau, terminal = gap_parameters(pi, h)
        pred = {}
        for t in STEPS:
            gaps = terminal * (-np.expm1(t*np.log1p(-1/tau)))
            sorted_logits = np.column_stack((np.cumsum(gaps[:, ::-1], axis=1)[:, ::-1], np.zeros(K)))
            logits = np.zeros_like(sorted_logits)
            np.put_along_axis(logits, order, sorted_logits, axis=1)
            losses = readout(logits[None], h)[0]
            pred[str(t)] = dict(gaps=gaps.tolist(), training_mix_nll=((losses*count[None]).sum((1,2))/count.sum()).tolist())
        out[str(h)] = pred
    return out


def readout(z, h):
    """Exact phase ensemble and expected log probability at observed states via threshold intervals."""
    if h == 0:
        loss = -np.log(softmax(z))
        return np.stack((loss, loss, loss), axis=1)
    fraction = z/h - np.floor(z/h)
    boundaries = np.sort(1-fraction, axis=-1)
    edges = np.concatenate((np.zeros_like(z[..., :1]), boundaries, np.ones_like(z[..., :1])), axis=-1)
    masses = np.diff(edges, axis=-1)
    midpoints = .5*(edges[..., :-1]+edges[..., 1:])
    levels = h * np.floor(z[..., None, :]/h + midpoints[..., :, None])
    predictions = softmax(levels)
    draw = np.sum(masses[..., None]*(-np.log(predictions)), axis=-2)
    ensemble = -np.log(np.sum(masses[..., None]*predictions, axis=-2))
    return np.stack((draw, ensemble, -np.log(softmax(z))), axis=1)


def train(pi, h):
    theta = np.zeros((len(SEEDS), K, K))
    streams = [np.random.default_rng(s) for s in SEEDS]
    saved = []
    for t in range(1, max(STEPS)+1):
        if h:
            rotation = np.asarray([s.random((K,1,1)) for s in streams])
            phase = (rotation + np.arange(16)[None,None,:,None])/16
            rounded = np.floor(theta[:, :, None, :]/h + phase)*h
            mixture = softmax(rounded).mean(axis=2)
        else:
            mixture = softmax(theta)
        theta += pi - mixture
        if t in STEPS:
            saved.append(theta.copy())
    return np.stack(saved, axis=1)


def run(action, corpus, cache):
    start = time.monotonic()
    train_names, train_docs = counts(corpus, cache, "train")
    count = train_docs.sum(axis=0)
    pdir = ROOT/"forecasts"/corpus
    if action == "forecast":
        if (pdir/"table.json").exists():
            raise FileExistsError("Use a pristine directory to regenerate a lock")
        out = dict(corpus=corpus, train_names=train_names, train_counts=count.tolist(),
                   sha256=HASHES[corpus], predictions=forecast(count))
        write_json(pdir/"table.json", out)
        print("sealed training-only forecast", corpus)
        return
    lock = json.loads((pdir/"table.json").read_text(encoding="utf8"))
    np.testing.assert_array_equal(lock["train_counts"], count)
    valid_names, doc_counts = counts(corpus, cache, "valid")
    pi = target(count)
    directory = ROOT/"results"/"table"/corpus
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/"states.npz"
    if path.exists():
        raise FileExistsError(path)
    states = np.stack([train(pi, h) for h in GRIDS])
    np.savez_compressed(path, states=states, doc_counts=doc_counts, widths=GRIDS, steps=STEPS, seeds=SEEDS)
    write_json(directory/"run.json", dict(documents=valid_names, train_documents=train_names,
        phase_seeds=SEEDS, elapsed_seconds=time.monotonic()-start, numpy=np.__version__,
        corpus_sha256=HASHES[corpus], token_rows_train=int(count.sum()),
        token_rows_validation=int(doc_counts.sum()), width_units="natural logit"))
    print("trained", corpus, states.shape, "seconds", time.monotonic()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("forecast", "train"))
    parser.add_argument("corpus", choices=tuple(HASHES))
    parser.add_argument("--cache", type=Path, default=ROOT/".cache")
    args = parser.parse_args()
    run(args.action, args.corpus, args.cache)
