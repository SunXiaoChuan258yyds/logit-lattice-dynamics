"""Re-extract both first-max streams with the registered native writer and signed FP32 inputs."""
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXTERNAL = HERE.parent.parent
FAMILY = EXTERNAL / "reachable-heads-dec"
GAME = EXTERNAL / "finite-menu-game"
TRIAL = EXTERNAL / "block-holdout"
sys.path.insert(0, str(FAMILY))
from inputs import CROSS, NAMES, ROOT, SUFF, asset, read, save, sha

sys.path.insert(0, str(CROSS))
from encode import load_frame
sys.path.insert(0, str(SUFF))
from native_oracle import SOURCE, ZIG, compiled_oracle, subset
sys.path.insert(0, str(ROOT / "research/prospective-audit/native/orbits"))
from check_cpp_writer import compiled_writer


def bindings(block):
    if block == 147:
        sig = read(FAMILY / "measurement.json")
        paths = [asset(name)[1] for name in NAMES]
        hashes = [sig["bindings"][n]["logits_sha256"] for n in NAMES]
        refs = [sig["native_word_streams"][n] for n in NAMES]
        return paths, hashes, refs, list(range(384, 767))
    sig = read(GAME / "cross-ledger" / (str(block) + ".json"))
    paths, hashes = [], []
    for name in NAMES:
        alias = "oct-bartowski" if name == "october-bartowski" else name
        header = read(TRIAL / "forwards" / (alias + ".json"))
        row, = [r for r in header["arrays"] if r["chunk"] == block]
        assert row["positions"] == sig["positions"] and row["sha256"] == sig["array_sha256"][name]
        paths.append(TRIAL / "raw/candidates" / alias / row["file"])
        hashes.append(row["sha256"])
    return paths, hashes, sig["native_word_sha256"], sig["positions"]


def main():
    _, tokens = load_frame()
    blocks = [147, *read(TRIAL / "draw.json")["blocks"]]
    output = {}
    with compiled_writer(SOURCE, ZIG) as (write, writer), compiled_oracle() as oracle:
        for block in blocks:
            paths, hashes, refs, positions = bindings(block)
            assert [sha(p) for p in paths] == hashes
            arr = [np.load(p, mmap_mode="r", allow_pickle=False) for p in paths]
            n, v = len(positions), 248320
            assert all(a.shape == (n,v) and a.dtype == np.dtype("<f4") for a in arr)
            candidate = [list(map(int,a.argmax(axis=1))) for a in arr]
            teacher = []
            for a, ref in zip(arr, refs):
                digest = sha256()
                ids = []
                for i, pos in enumerate(positions):
                    words = write(a[i])
                    digest.update(words.tobytes())
                    top = int(subset(words, v)[1].argmax())
                    ids.append(top)
                    if i in (0,n-1):
                        target = int(tokens[block,pos+1])
                        for rival, tops in zip(arr,candidate):
                            matched = oracle.score(rival[i], words, target)["same_top"]
                            assert matched == int(top == tops[i])
                assert digest.hexdigest() == ref
                teacher.append(ids)
            output[str(block)] = dict(positions=positions, teacher=teacher, candidate=candidate,
                                     input_sha256=hashes, native_words_sha256=refs)
            print("Verified original arrays and native teacher streams", block, flush=True)
        save(HERE/"tops.json", dict(names=NAMES,blocks=output,writer=writer,scorer=oracle.metadata,
                                   checked_native_flags=len(blocks)*2*len(NAMES)**2))


if __name__ == "__main__":
    main()
