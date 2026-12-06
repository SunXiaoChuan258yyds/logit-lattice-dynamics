"""Recreate the locked Federalist advice rows, checking the original FP32 output digest."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from checkpoint import git_lock
from partial_experiment import essays
from storage_logits import CACHE, MANIFESTS, ROOT, digest, file_sha, write_json


def run(args):
    git_lock(args.lock, ROOT / "docs/ADVICE_PROTOCOL.md")
    corpus, _ = essays(args.text)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.cache.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        start = time.perf_counter()
        original = json.loads((ROOT / f"results/partial/{model}-run.json").read_text(encoding="utf8"))
        source = getattr(args, model.replace("-", "_"))
        files = {filename: file_sha(source / filename) for filename in original["model_files_sha256"]}
        if files != original["model_files_sha256"]:
            raise ValueError("Wrong model files")
        numbers = original["essays_used"]
        if len(numbers) != 48 or numbers != sorted(set(numbers)):
            raise ValueError("Unexpected Federalist document IDs")
        tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
        tokens = [
            tok.encode(corpus[n], add_special_tokens=False, truncation=True, max_length=513)
            for n in numbers
        ]
        tokens_sha = digest(json.dumps(tokens, separators=(",", ":")).encode())
        if tokens_sha != original["tokens_sha256"]:
            raise ValueError("Tokenized inputs differ from the original Federalist panel")
        net = AutoModelForCausalLM.from_pretrained(
            source,
            local_files_only=True,
            torch_dtype=torch.float32,
            device_map={"": "cuda"},
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        ).eval()
        positions = np.arange(32, 513, 32)
        idx = torch.tensor(positions - 1, device="cuda")
        rolling = hashlib.sha256()
        keep = []
        with torch.inference_mode():
            for seq in tokens:
                inputs = torch.tensor(seq[:-1], device="cuda")[None, :]
                features = net.base_model(inputs, use_cache=False).last_hidden_state[0, idx].contiguous()
                z = net.get_output_embeddings()(features)
                if z.dtype != torch.float32 or not z.isfinite().all():
                    raise ValueError("Invalid native reference row")
                actual = z.cpu().numpy()
                rolling.update(actual.tobytes())
                keep.append(actual[:2].copy())
        previous = rolling.hexdigest()
        if previous != original["clean_logits_sha256"]:
            raise ValueError("Full 768-row FP32 digest differs from the previous physical run")
        scores = np.concatenate(keep, axis=0)
        labels = np.repeat([f"{n:02d}" for n in numbers], 2)
        path = args.cache / f"advice-{model}.npz"
        np.savez(path, scores=scores, article_id=labels, position=np.tile([32, 64], 48))
        with np.load(path, allow_pickle=False) as checked:
            assert checked.files == ["scores", "article_id", "position"] and np.array_equal(
                checked["scores"], scores
            )
            assert np.array_equal(checked["article_id"], labels) and np.array_equal(
                checked["position"], np.tile([32, 64], 48)
            )
        write_json(
            ROOT / f"results/advice/{model}-inference.json",
            dict(
                protocol_lock=args.lock,
                model=original["model"],
                revision=original["revision"],
                file_sha256=files,
                source_sha256=original["source_sha256"],
                token_sequences_sha256=tokens_sha,
                full_768_clean_logits_sha256=previous,
                full_768_clean_logits_match_previous=True,
                essay_ids=[f"{n:02d}" for n in numbers],
                positions=[32, 64],
                scores_sha256=digest(scores.tobytes()),
                archive_sha256=file_sha(path),
                archive_bytes=path.stat().st_size,
                shape=list(scores.shape),
                storage="float32",
                device=torch.cuda.get_device_name(),
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                transformers=transformers.__version__,
                numpy=np.__version__,
                tf32=False,
                reference="FP32 backbone and projection on CUDA",
                elapsed_seconds=time.perf_counter() - start,
            ),
        )
        print(model, path, scores.shape, previous, flush=True)
        del net, features, z
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lock", required=True)
    ap.add_argument("--text", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=CACHE)
    for model in MANIFESTS:
        ap.add_argument("--" + model, type=Path, required=True)
    ap.add_argument("--models", nargs="+", choices=MANIFESTS, default=list(MANIFESTS))
    run(ap.parse_args())
