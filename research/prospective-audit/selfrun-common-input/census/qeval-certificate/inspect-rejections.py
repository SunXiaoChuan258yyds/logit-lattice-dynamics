"""Classify the 144 recorded rejections for blocking Smol's originally optimal block 24 with block 13."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from released_readers import qeval


def matched(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Source differs: {path}")
    return raw


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--qeval-source", type=Path, required=True)
    args = p.parse_args()
    torch, writer = qeval(args.qeval_source)
    if torch.__version__ != "2.6.0+cpu" or torch.get_num_threads() != 1:
        raise ValueError("Writer runtime differs")
    archive = json.loads((HERE/"witness-smol135.json").read_bytes())
    binding = archive["header"]["units"]["designed"]
    folder = args.work/"smol135"
    paths = [folder/"teacher.npy", *(args.work/"census"/"smol135"/(n+".npy") for n in ("block-24","block-13"))]
    hashes = [binding["teacher_sha256"], *(binding["candidate_sha256"][n] for n in ("block-24","block-13"))]
    for path, expected in zip(paths, hashes):
        matched(path, expected)
    teacher,a,b = (np.load(path, mmap_mode="r") for path in paths)
    manifest = json.loads(matched(folder/"packets"/"packets.json", binding["manifest_sha256"]))
    for bits in ("4","8"):
        record = archive["directions"][f"designed/{bits}/block-24/block-13"]
        if record["writer_calls"] != 72 or record["recipe"] != "."*24:
            raise ValueError("Directional record differs from the investigated failure")
        counts = Counter()
        for i,z in enumerate(teacher):
            doc = f"doc{i//2+1:02d}"
            item = manifest["docs"][doc]["topk"][bits]
            k = item["k"]
            raw = matched(folder/"packets"/f"{doc}.q{bits}",item["sha256"])
            start = 44 + (i%2)*(12*k+4)
            original = [raw[start:start+8*k],raw[start+8*k:start+12*k],raw[start+12*k:start+12*k+4]]
            ids = np.frombuffer(original[0], dtype="<i8")
            tail = np.flatnonzero(z < z[ids].min())
            src = tail[z[tail].argsort(kind="stable")]
            diff = b[i].astype(float) - a[i].astype(float)
            dst = tail[diff[tail].argsort(kind="stable")]
            for shift in (0,1,16):
                world = z.copy()
                world[np.roll(dst,shift)] = z[src]
                out = writer["topk_of"](torch.tensor(world).log_softmax(-1), k)
                fields = [value.numpy().astype(dtype).tobytes() for value,dtype in
                          ((out.ids,"<i8"),(out.logprobs,"<f4"),(out.tail,"<f4"))]
                different = tuple(n for n,x,y in zip(("IDs","head logs","residual"),original,fields) if x != y)
                if not different:
                    raise ValueError("Previously rejected row re-emitted")
                counts[different] += 1
        print("SCQ"+bits, sorted(counts.items()))


if __name__ == "__main__":
    main()

