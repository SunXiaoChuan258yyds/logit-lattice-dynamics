"""Resolve already archived weights, candidate FP32 arrays and their public commitments."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "experiments/rank_native_api.py").exists())
CROSS = HERE.parent / "cross-evaluator"
SUFF = HERE.parent / "native-sufficiency"
OCT = SUFF / "count-confidence/live/october"
RAW = ROOT.parent / "public-bpw-replay"
NAMES = ("bartowski", "naive", "october-bartowski", "target", "target-B", "target-U", "unsloth")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as src:
        h = hashlib.sha256()
        for block in iter(lambda: src.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def asset(name):
    if name == "october-bartowski":
        r = read(OCT / "weight.json")
        weight = OCT / "raw" / r["file"]
        url = r["ref"]
        fpath = OCT / "forward.json"
        f = read(fpath)
        assert f["weight_sha256"] == r["sha256"]
        logits = OCT / "raw/147.npy"
    else:
        r = read(CROSS / "objects.json")["objects"][name]
        weight = RAW / "weights" / (r["sha256"] + ".gguf")
        url = r["url"]
        fpath = CROSS / "forwards" / (name + ".json")
        f = read(fpath)
        assert f["weight"]["sha256"] == r["sha256"]
        logits = RAW / "candidate-rows" / name / "147.npy"
    a, = [a for a in f["arrays"] if a["chunk"] == 147]
    assert a["positions"] == list(range(384, 767)) and a["shape"] == [383, 248320]
    assert f["context"] == 768 and f["add_bos"] is False and f["add_eos"] is False
    assert f["dll_sha256"] == "003d86c9d40d9fb344d46de8265fd2ad64dbe2dd9e3661e1a0970e4c72675171"
    return weight, logits, dict(source=url, gguf_sha256=r["sha256"], gguf_bytes=r["size"],
                                logits_sha256=a["sha256"], forward_manifest_sha256=sha(fpath),
                                backend_dll_sha256=f["dll_sha256"])


def save(path, obj):
    data = (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        assert path.read_bytes() == data, f"Existing artifact differs: {path}"
    else:
        path.write_bytes(data)
