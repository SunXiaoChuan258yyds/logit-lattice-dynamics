"""Extract clean held-out full-vocabulary rows. Text and checkpoint tensors stay in the cache."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


DOCUMENT_SHA = "0612e45914359e4b36d187ef2bfeaf66fc8933210925be985c5fbf6a9e311036"
MODELS = {
    "14m": ("cf967c0a9a04383db6f7b1108d86b2962634b4ac", "116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1"),
    "70m": ("a39f36b100fe8a5377810d56c3f4789b9c53ac42", "ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15"),
}
POSITIONS = (8, 16, 24, 32)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def document_texts(path):
    raw = path.read_bytes()
    if sha(raw) != DOCUMENT_SHA:
        raise ValueError("Unexpected UD English EWT archive")
    docs = {}
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("# newdoc id = "):
            key = line.removeprefix("# newdoc id = ")
            docs[key] = []
        elif line.startswith("# text = "):
            docs[key].append(line.removeprefix("# text = "))
    return sorted([(sha(("eight-lanes-ewt-v1|" + k).encode()), " ".join(parts))
                   for k, parts in docs.items()])


def extract(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    if sha((args.model_dir/"model.safetensors").read_bytes()) != MODELS[args.name][1]:
        raise ValueError("Checkpoint checksum mismatch")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    net = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True,
                torch_dtype=torch.float32, attn_implementation="eager").eval()
    docs, tokens = [], []
    for doc, text in document_texts(args.corpus):
        ids = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=33)
        if len(ids) == 33:
            docs.append(doc)
            tokens.append(ids)
        if len(docs) == 48:
            break
    assert len(docs) == 48
    tokens = torch.tensor(tokens)
    with torch.inference_mode():
        scores = torch.cat([net(x).logits[:, [i-1 for i in POSITIONS], :].cpu()
                            for x in tokens.split(8)]).numpy()
    targets = tokens[:, POSITIONS].numpy()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez(args.out, scores=scores, docs=docs, targets=targets)
    print(args.name, scores.shape, sha(scores.tobytes()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", choices=MODELS)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    extract(ap.parse_args())
