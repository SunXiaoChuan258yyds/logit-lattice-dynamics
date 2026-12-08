"""Cross-score two previously captured, hash-pinned six-model catalogues on b13032."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "experiments/rank_native_api.py").is_file())
TINY = ROOT / "research/prospective-audit/tiny-deployment"
GUM = ROOT / "results/market-corpus"
sys.path.insert(0, str(HERE.parent / "native-sufficiency"))
sys.path.insert(0, str(ROOT / "research/prospective-audit/native/orbits"))
from native_oracle import SOURCE, ZIG, compiled_oracle, subset
from check_cpp_writer import compiled_writer


def read(path):
    return json.loads(path.read_bytes())


def seal(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Inconsistent prior record: {path}")
        return
    path.write_bytes(data)


def score_group(label, names, refs, arrays, docs, width, check, write, oracle):
    rows = len(docs)
    assert len(arrays) == len(names) == len(refs) == 6
    assert all(a.dtype == np.dtype("<f4") and a.shape == (rows, width) for a in arrays)
    sums = [hashlib.sha256() for _ in arrays]
    out = bytearray()
    comparisons = 0
    for i in range(rows):
        for t, arr in enumerate(arrays):
            words = write(arr[i])
            sums[t].update(words.tobytes())
            if i in check:
                _, lp, ids = subset(words, width)
            for candidate in arrays:
                # Target NLL is unused. KL is independent of target; the alternate
                # scorer also uses the distinct last token as the target below.
                v = oracle.score(candidate[i], words, 0)["kld"]
                if i in check:
                    alt = oracle.sparse_score(candidate[i], ids, lp[ids], width - 1,
                                              lp[-1], int(lp.argmax()))["kld"]
                    if float(v).hex() != float(alt).hex():
                        raise ValueError((label, i, t, v, alt))
                    comparisons += 1
                out.extend(struct.pack("<d", v))
    blob = gzip.compress(bytes(out), mtime=0)
    seal(HERE / (label + ".f64.gz"), blob)
    records = dict(group=label, names=names, source_sha256=refs, width=width, documents=docs,
                   native_words_sha256=[h.hexdigest() for h in sums],
                   ledger_sha256=hashlib.sha256(out).hexdigest(), row_scores=rows*36,
                   sparse_crosschecks=comparisons)
    seal(HERE / (label + ".json"), (json.dumps(records, indent=2) + "\n").encode())
    print(label, rows, comparisons, records["ledger_sha256"], flush=True)


def run(args):
    raw = read(TINY / "raw-index.json")["files"]
    panel = read(GUM / "panel.json")
    with compiled_writer(SOURCE, ZIG) as (write, _), compiled_oracle() as oracle:
        names = ["control", "artemis", "importance", "rom", "static", "unsloth"]
        arrays, refs = [], []
        for name in names:
            f = args.gum / (name + ".npy")
            h = hashlib.sha256(f.read_bytes()).hexdigest()
            assert h == read(GUM / (name + ".json"))["sha256"]
            arrays.append(np.load(f, mmap_mode="r", allow_pickle=False))
            refs.append(h)
        docs = [d["id"] for d in panel["selected"]]
        assert len(set(docs)) == 24
        score_group("gum", names, refs, arrays, docs, 248320, set(range(24)), write, oracle)
        del arrays
        with zipfile.ZipFile(args.archive) as archive:
            names = ["teacher", "imatrix-iq3-m", "imatrix-iq3-s", "imatrix-iq3-xs",
                     "imatrix-iq3-xxs", "imatrix-q3-k-s"]
            frame = read(TINY / "inputs.json")["documents"]
            assert len(frame) == 96
            for panel_id in range(1, 9):
                group = f"panel-{panel_id:02d}"
                arrays, refs = [], []
                for name in names:
                    rel = f"{group}/{name}.npy"
                    b = archive.read("prospective/data/tiny-deployment/" + rel)
                    h = hashlib.sha256(b).hexdigest()
                    assert h == raw[rel]["sha256"] and len(b) == raw[rel]["bytes"]
                    arrays.append(np.load(io.BytesIO(b), allow_pickle=False))
                    refs.append(h)
                ids = [d["id"] for d in frame if d["panel"] == panel_id]
                assert len(set(ids)) == 12
                docs = [d for d in ids for _ in range(4)]
                check = {i for i in range(48) if i % 4 in (0, 3)}
                score_group(group, names, refs, arrays, docs, 32000, check, write, oracle)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gum", type=Path, required=True, help="Directory of the six archived GUM arrays")
    cli.add_argument("--archive", type=Path, required=True, help="Archive containing prospective/data/tiny-deployment/")
    run(cli.parse_args())
