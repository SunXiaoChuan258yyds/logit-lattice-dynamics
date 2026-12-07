"""Run the pinned qeval Torch scoring functions and the archived portable mlx-kld replay.

The writer uses only the teacher. The reader receives stored top-k records and
candidate outputs. Two distinct CLI invocations enforce the information boundary.
"""
import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "experiments"))
from rank_consumer import cached_kld_rows, encode_teacher

QHASH = "00896ec22cc74f90974b049dfd50fd69ccd371ed8c0833472cfe5232b9438f01"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def qeval(path):
    import torch
    torch.set_num_threads(1)
    if sha(path) != QHASH:
        raise ValueError("qeval source differs from the pinned release")
    wanted = {"CachedPosition", "topk_of", "topk_kl"}
    tree = ast.parse(path.read_bytes())
    selected = [n for n in tree.body if getattr(n, "name", "") in wanted or
                (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "TAIL_FLOOR")]
    if len(selected) != 4:
        raise ValueError("Unexpected qeval source structure")
    tree.body = selected
    context = {"dataclass": dataclass, "torch": torch, "__name__": __name__}
    exec(compile(tree, str(path), "exec"), context)
    return torch, context


def write_packet(ar, method, width, out, src):
    if method == "qeval":
        torch, api = qeval(src)
    with out.open("wb") as f:
        for row in ar:
            if method == "qeval":
                lp = torch.from_numpy(row.copy()).log_softmax(-1)
                packet = api["topk_of"](lp, width)
                f.write(packet.ids.numpy().astype("<i8").tobytes())
                f.write(packet.logprobs.numpy().astype("<f4").tobytes())
                f.write(packet.tail.numpy().astype("<f4").tobytes())
            else:
                ids, logp = encode_teacher(row, width)
                f.write(ids.astype("<i4").tobytes())
                f.write((logp.view(np.uint32) >> 16).astype("<u2").tobytes())


def read_packet(capture, meta, method, width, packet, src):
    names = meta["names"]
    arr = {n: np.load(capture/(n+".npy"), mmap_mode="r") for n in names}
    cells = {}
    if method == "qeval":
        torch, api = qeval(src)
    with packet.open("rb") as f:
        for i, loc in enumerate(meta["rows"]):
            doc = cells.setdefault(loc["corpus"], {}).setdefault(loc["id"], {n: [] for n in names})
            if method == "qeval":
                ids = np.frombuffer(f.read(width*8), "<i8").copy()
                lps = np.frombuffer(f.read(width*4), "<f4").copy()
                tail = np.frombuffer(f.read(4), "<f4").copy().reshape(())
                head = api["CachedPosition"](*[torch.from_numpy(v).unsqueeze(0) for v in (ids, lps, tail)])
            else:
                ids = np.frombuffer(f.read(width*4), "<i4")
                lps = (np.frombuffer(f.read(width*2), "<u2").astype(np.uint32) << 16).view(np.float32)
            for name, logits in arr.items():
                if method == "qeval":
                    lp = torch.from_numpy(logits[i].copy()).unsqueeze(0).log_softmax(-1)
                    val, _ = api["topk_kl"](head, lp)
                    value = val.item()
                else:
                    value = max(0., float(cached_kld_rows(ids, lps, logits[i], meta["valid"])))
                if not np.isfinite(value):
                    raise ValueError("Nonfinite point score")
                doc[name].append(value)
        if f.read(1):
            raise ValueError("Unexpected trailing bytes")
    return {"method": method, "k": width, "family": meta["family"], "vocab": meta["valid"],
            "execution": str(torch.__version__)+" CPU" if method == "qeval" else "NumPy "+np.__version__,
            "row_stream_bytes": packet.stat().st_size, "packet_sha256": sha(packet),
            "cell_rows": {c: sum(1 for r in meta["rows"] if r["corpus"] == c) for c in cells},
            "per_doc_scores": {c: {doc: {name: float(np.mean(a)) for name, a in scores.items()}
                                    for doc, scores in docs.items()} for c, docs in cells.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["write","read"])
    parser.add_argument("--method", choices=["qeval","mlx-kld"], required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--qeval-source", type=Path)
    parser.add_argument("--report", type=Path)
    a = parser.parse_args()
    meta = json.loads((a.capture/"meta.json").read_bytes())
    if not 0 < a.k < meta["valid"]:
        raise ValueError("Invalid width")
    a.packet.parent.mkdir(parents=True, exist_ok=True)
    if a.mode == "write":
        write_packet(np.load(a.capture/"teacher.npy", mmap_mode="r"), a.method, a.k, a.packet, a.qeval_source)
    else:
        result = read_packet(a.capture, meta, a.method, a.k, a.packet, a.qeval_source)
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_bytes((json.dumps(result, ensure_ascii=False, indent=2)+"\n").encode())
