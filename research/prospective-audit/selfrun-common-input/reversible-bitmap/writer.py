"""Encode each format using the original pure file and matching teacher only."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from codec import HEADER, TAG, encode, np, ref, shape, unpack_envelope
from frames import KEYS, RAW, source


def run(key):
    folder, packets, tsha, docs = source(key)
    path = folder/"teacher.npy"
    assert ref.digest(path) == tsha
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    dest = RAW/key
    dest.mkdir(parents=True,exist_ok=True)
    report, idx = {}, 0
    for doc, rec in (docs.items() if key.startswith("qa-") else sorted(docs.items())):
        old = (packets/(doc+".pure")).read_bytes()
        orig_sha = hashlib.sha256(old).hexdigest()
        assert orig_sha == rec["pure"]["sha256"]
        _, n, v, _ = HEADER.unpack_from(old)
        results = {}
        for kind in TAG:
            start = time.perf_counter()
            out = encode(old,arr[idx:idx+n],kind)
            encode_s = time.perf_counter()-start
            assert len(out) == len(old)
            wire = dest/(doc+"."+kind)
            if wire.exists():
                if wire.read_bytes() != out:
                    raise ValueError("Registered output changed: "+str(wire))
            else:
                wire.write_bytes(out)
            start = time.perf_counter()
            recovered, sides = unpack_envelope(wire.read_bytes())
            load_s = time.perf_counter()-start
            assert recovered == old
            results[kind] = dict(sha256=hashlib.sha256(out).hexdigest(),written=len(out),
                                 compressed=[s[2] for s in sides],stored_raw=not sides,
                                 writer_s=encode_s,read_restore_s=load_s)
        report[doc] = dict(start=idx,n=n,v=v,pure_sha256=orig_sha,pure_bytes=len(old),methods=results)
        idx += n
    assert len(arr) == idx
    result=dict(key=key,teacher_sha256=tsha,documents=report)
    (dest/"writer.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(key,"verified",len(report),"documents",idx,"rows",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("keys", nargs="*", choices=KEYS)
    args=parser.parse_args()
    for name in args.keys or KEYS:
        run(name)
