"""Full-parameter causal character LM. The --self-test command needs no corpus."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import platform
import re
import time
import zipfile
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SEEDS = (17011, 17021, 17027, 17033, 17041, 17047)
CHECKS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
ARMS = (("float", 0.), ("shared", .125), ("independent", .125),
        ("fixed", .125), ("shared", 12.), ("independent", 12.), ("fixed", 12.))
TEMP = (.25, .4, .63, 1., 1.58, 2.51, 4., 6.31, 10., 16., 32., 64.)
HASHES = {"brown": "9b275f9b3b95d7bd66ccfb7cd259f445a13bbe5d1f4107aba09fd3e8364bafa6",
          "movie_reviews": "a41211ae685019137410268134db6a1a14428c89b671eb83056151a878539008"}
WIDTH, HEADS, LENGTH, BATCH, DRAWS = 48, 4, 48, 16, 128


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ln2 = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(nn.Linear(WIDTH, WIDTH * 2), nn.GELU(), nn.Linear(WIDTH * 2, WIDTH))
        self.register_buffer("mask", torch.ones(LENGTH, LENGTH, dtype=torch.bool).tril(), persistent=False)

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, n, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-1, -2) / math.sqrt(WIDTH // HEADS)
        attn = scores.masked_fill(~self.mask[:n, :n], float("-inf")).softmax(-1)
        x = x + self.out((attn @ v).transpose(1, 2).reshape(b, n, WIDTH))
        return x + self.ff(self.ln2(x))


class CharacterLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(27, WIDTH)
        self.pos = nn.Embedding(LENGTH, WIDTH)
        self.layers = nn.Sequential(Block(), Block(), nn.LayerNorm(WIDTH))
        self.readout = nn.Linear(WIDTH, 27)
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Embedding)):
                nn.init.normal_(layer.weight, std=.02)
                if isinstance(layer, nn.Linear):
                    nn.init.zeros_(layer.bias)

    def forward(self, x):
        states = self.token(x) + self.pos(torch.arange(x.size(1), device=x.device))
        return self.readout(self.layers(states))


def center(z):
    return z - z.mean(dim=-1, keepdim=True)


def quantize(z, h, phase):
    return h * torch.floor(z / h + phase)


def train_logits(logits, arm, h, rng):
    z = center(logits)
    if arm == "float":
        return z
    phase = .5
    if arm != "fixed":
        shape = z.shape if arm == "independent" else z.shape[:-1] + (1,)
        phase = torch.rand(shape, device=z.device, generator=rng)
    rounded = quantize(z, h, phase)
    return z + (rounded - z).detach()


def hash_int(name):
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big") % (2**63 - 1)


def read_corpora(directory):
    sets = {"train": [], "cal": [], "valid": []}
    catalogue = {}
    for source, digest in HASHES.items():
        path = directory / (source + ".zip")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected source file {path}")
        pattern = r"brown/c[a-z]\d\d" if source == "brown" else r"movie_reviews/(pos|neg)/cv\d+_\d+\.txt"
        with zipfile.ZipFile(path) as archive:
            ids = sorted((i for i in archive.namelist() if re.fullmatch(pattern, i)),
                         key=lambda i: (hash_int("lattice-docs-v1|" + i), i))
            if len(ids) < 164:
                raise ValueError(f"Too few {source} documents")
            for i, doc in enumerate(ids[:164]):
                raw = archive.read(doc).decode("ascii")
                if source == "brown":
                    raw = " ".join(word.rsplit("/", 1)[0] for word in raw.split())
                clean = re.sub("[^a-z]+", " ", raw.lower()).strip()
                tokens = np.asarray([ord(c) - 96 if c != " " else 0 for c in clean], dtype=np.uint8)
                if len(tokens) < LENGTH * 2 + 1:
                    raise ValueError(f"Short document {doc}")
                key = "train" if i < 128 else ("cal" if i < 140 else "valid")
                sets[key].append((source, doc, tokens))
        catalogue[source] = {"archive": path.name, "sha256": digest, "n_train": 128, "n_cal": 12, "n_valid": 24}
    return sets, catalogue


def training_windows(docs, seed):
    rng = np.random.default_rng(seed * 5 + 3)
    by_source = [[d for s, _, d in docs if s == source] for source in HASHES]
    batches = []
    for _ in range(CHECKS[-1]):
        windows = []
        for group in by_source:
            for _ in range(BATCH // 2):
                tokens = group[rng.integers(len(group))]
                start = rng.integers(len(tokens) - LENGTH)
                windows.append(tokens[start:start + LENGTH + 1])
        batches.append(np.stack(windows))
    return np.stack(batches)


def evaluation_windows(docs):
    windows = []
    for _, doc, tokens in docs:
        # Two nonoverlapping targets covering 96 transitions within one document.
        start = hash_int("lattice-eval-v1|" + doc) % (len(tokens) - LENGTH * 2)
        windows.extend((tokens[start:start + LENGTH + 1], tokens[start + LENGTH:start + LENGTH * 2 + 1]))
    return np.stack(windows)


def eval_losses(z, target, arm, h, rng):
    # z includes a document dimension and all sampled contexts. All score arithmetic is FP64.
    raw_logp = z.log_softmax(-1).gather(-1, target[..., None]).squeeze(-1)
    if arm in ("fixed", "float"):
        q = z if arm == "float" else quantize(z, h, .5)
        logp = q.log_softmax(-1).gather(-1, target[..., None]).squeeze(-1)
        return -raw_logp.mean(1), -logp.mean(1), -logp.mean(1)
    sum_p, sum_logp = torch.zeros_like(raw_logp), torch.zeros_like(raw_logp)
    for j in range(0, DRAWS, 16):
        count = min(DRAWS - j, 16)
        tail = 1 if arm == "shared" else z.size(-1)
        u = torch.rand((count, z.size(0), z.size(1), tail), generator=rng, dtype=z.dtype, device=z.device)
        if arm == "shared":
            bins = torch.arange(j, j + count, device=z.device, dtype=z.dtype)[:, None, None, None]
            u = (bins + u) / DRAWS
        q = quantize(z.unsqueeze(0), h, u)
        real = q.gather(-1, target[None, :, :, None].expand(count, -1, -1, -1)).squeeze(-1)
        logp = real - torch.logsumexp(q, -1)
        sum_logp += logp.sum(0)
        sum_p += logp.exp().sum(0)
    return -raw_logp.mean(1), -(sum_logp / DRAWS).mean(1), -(sum_p / DRAWS).log().mean(1)


@torch.no_grad()
def evaluate(model, docs, x, arm, h, seed):
    records = []
    for i in range(0, len(docs), 8):
        subset = docs[i:i + 8]
        words = x[2 * i:2 * (i + len(subset))]
        physical = model(words[:, :-1]).reshape(len(subset), LENGTH * 2, 27)
        z = center(physical.double())
        target = words[:, 1:].reshape(len(subset), LENGTH * 2)
        cast_logits = physical.to(torch.bfloat16).float().double()
        native_ce = -cast_logits.log_softmax(-1).gather(-1, target[..., None]).mean((1, 2))
        rng = torch.Generator(device=z.device).manual_seed(hash_int(f"eval|{seed}|{subset[0][1]}"))
        losses = eval_losses(z, target, arm, h, rng)
        temperatures = [-(z / t).log_softmax(-1).gather(-1, target[..., None]).mean((1, 2)) for t in TEMP]
        matrix = torch.stack((*losses, *temperatures, native_ce), dim=1).cpu().numpy()
        for (source, doc, _), row in zip(subset, matrix):
            records.append([source, doc, *map(float, row)])
    return records


def run(args):
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    args.out.mkdir(parents=True, exist_ok=True)
    sets, catalogue = read_corpora(args.corpora_dir)
    eval_x = {s: torch.tensor(evaluation_windows(sets[s]), device=device, dtype=torch.long) for s in ("cal", "valid")}
    start = time.perf_counter()
    parameters = 0
    for seed in SEEDS:
        batches = torch.tensor(training_windows(sets["train"], seed), device=device, dtype=torch.long)
        for arm, h in ARMS:
            target = args.out / f"{seed}-{arm}-{h:g}.csv.gz"
            if target.exists():
                raise FileExistsError(f"Output already present: {target}")
            torch.manual_seed(seed)
            model = CharacterLM().to(device)
            parameters = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=.002, betas=(.9, .95), eps=1e-8, weight_decay=.01,
                                    foreach=False, fused=False)
            rng = torch.Generator(device=device).manual_seed(seed * 101 + 9)
            records = []
            for step in range(CHECKS[-1] + 1):
                if step in CHECKS:
                    for split, windows in eval_x.items():
                        records.extend([[step, split, *r] for r in evaluate(model, sets[split], windows, arm, h, seed)])
                if step == CHECKS[-1]:
                    break
                words = batches[step]
                z = train_logits(model(words[:, :-1]), arm, h, rng)
                loss = F.cross_entropy(z.reshape(-1, 27), words[:, 1:].reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            tmp = target.with_suffix(".pending")
            with gzip.open(tmp, "wt", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["step", "split", "source", "document", "raw", "draw", "mixture",
                                 *(f"T{t:g}" for t in TEMP), "native_bf16"])
                writer.writerows(records)
            tmp.replace(target)
            print(f"Completed {seed} {arm} h={h:g}", flush=True)
    meta = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "seconds": time.perf_counter() - start, "parameters": parameters, "corpora": catalogue,
            "seeds": SEEDS, "arms": ARMS, "checkpoints": CHECKS, "targets_per_step": BATCH * LENGTH,
            "targets_per_document_evaluation": 2 * LENGTH, "draws": DRAWS,
            "total_training_targets": len(SEEDS) * len(ARMS) * CHECKS[-1] * BATCH * LENGTH}
    (args.out / "runtime.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    summarize(args.out)


def interval(a):
    # a is paired endpoint-minus-start, with axes (initialization, document).
    rng = np.random.default_rng(88113)
    n, d = a.shape
    idx_s = rng.integers(n, size=(4000, n))
    idx_d = rng.integers(d, size=(4000, d))
    def limits(x):
        return [float(v) for v in np.quantile(x, [.025, .975])]
    return {"mean": float(a.mean()), "seed95": limits(a.mean(1)[idx_s].mean(1)),
            "doc95": limits(a.mean(0)[idx_d].mean(1)),
            "joint95": limits(a[idx_s[:, :, None], idx_d[:, None, :]].mean((1, 2))),
            "by_seed": a.mean(1).tolist()}


def summarize(out):
    summary = {}
    for arm, h in ARMS:
        name = f"{arm}-{h:g}"
        cube = {}
        for seed in SEEDS:
            with gzip.open(out / f"{seed}-{name}.csv.gz", "rt", encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    values = [float(row[k]) for k in ("raw", "draw", "mixture", *(f"T{t:g}" for t in TEMP), "native_bf16")]
                    cube[seed, row["split"], row["source"], row["document"], int(row["step"])] = values
        summary[name] = {}
        for source in HASHES:
            def arr(split):
                docs = sorted({d for _, sp, so, d, _ in cube if sp == split and so == source})
                return np.asarray([[[cube[s, split, source, d, k] for k in CHECKS] for d in docs] for s in SEEDS])
            cal, valid = arr("cal"), arr("valid")
            data = {"checkpoints": list(CHECKS), "valid_mean": {}, "change_0_32": {}, "calibrated_temperature": {}}
            for j, metric in enumerate(("raw", "draw", "mixture")):
                data["valid_mean"][metric] = valid[:, :, :, j].mean((0, 1)).tolist()
                delta = valid[:, :, CHECKS.index(32), j] - valid[:, :, 0, j]
                data["change_0_32"][metric] = interval(delta)
                if j == 0:
                    continue
                # One fixed T for all checkpoints and seeds, selected on disjoint calibration documents.
                fit = cal[:, :, :, 3:3 + len(TEMP)].mean(1) - cal[:, :, :, j].mean(1)[..., None]
                index = int(np.argmin((fit * fit).mean((0, 1))))
                baseline = valid[:, :, :, 3 + index]
                baseline_delta = baseline[:, :, CHECKS.index(32)] - baseline[:, :, 0]
                data["calibrated_temperature"][metric] = {"temperature": TEMP[index],
                    "change": interval(baseline_delta), "residual_change": interval(delta - baseline_delta)}
            data["native_bf16_minus_raw"] = {str(k): interval(valid[:, :, i, -1] - valid[:, :, i, 0])
                                             for i, k in enumerate(CHECKS)}
            summary[name][source] = data
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def self_test():
    # Simple labeled logits; no training run or corpus access.
    z = center(torch.tensor([[[.15, -.47, .72]]], dtype=torch.float64))
    y = torch.tensor([[1]])
    u = torch.rand(120000, 1, 1, 1, generator=torch.Generator().manual_seed(818), dtype=z.dtype)
    q = quantize(z[None], 2., u)
    assert float((q.mean(0) - z).abs().max()) < .01
    assert torch.allclose(quantize(center(z + 4.), 2., u), q)
    exact_grid = (torch.arange(8192, dtype=z.dtype) + .5).reshape(-1, 1, 1, 1) / 8192
    p = quantize(z[None], 2., exact_grid).softmax(-1)[..., 1]
    for arm in ("fixed", "shared", "independent", "float"):
        raw, draw, mix = eval_losses(z, y, arm, 2., torch.Generator().manual_seed(61))
        assert (draw >= mix - 1e-11).all()
        if arm == "shared":
            assert abs(draw.item() + p.log().mean().item()) < .02
            assert abs(mix.item() + p.mean().log().item()) < .02
        if arm == "float":
            assert torch.equal(raw, draw) and torch.equal(draw, mix)
    for arm in ("fixed", "shared", "independent"):
        x = z.clone().requires_grad_()
        rng = torch.Generator().manual_seed(421)
        v = train_logits(x, arm, 2., rng)
        F.cross_entropy(v.reshape(1, -1), y.ravel()).backward()
        expected = v.detach().softmax(-1) - F.one_hot(y, 3)
        assert torch.allclose(x.grad, expected)
    print("Synthetic quantization, common-offset, Jensen, sampled-grid and STE checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "summarize", "self-test"])
    parser.add_argument("--corpora-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/transformer"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.action == "self-test":
        self_test()
    elif args.action == "summarize":
        summarize(args.out)
    elif args.corpora_dir is None:
        parser.error("run requires --corpora-dir containing the two verified original ZIP files")
    else:
        run(args)
