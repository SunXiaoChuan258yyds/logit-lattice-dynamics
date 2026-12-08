"""Replay after an original abstention. The reader cannot open any teacher array."""
import argparse
import hashlib
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[var]="1"

from codec import HEADER, TAG, np, ref, shape, unpack_envelope
from frames import KEYS, RAW, read, scopes
from reversible_bounds import Supplemental, prepare_pair

GAMMA = 1 / 10000


def pairkey(a,b):
    return "/".join(sorted((a,b)))


def find_action(names, bounds):
    costs = {}
    for a in names:
        costs[a] = max([0.]+[bounds[pairkey(a,b)][1] if a < b else -bounds[pairkey(a,b)][0]
                             for b in names if b != a])
    a = min(names, key=lambda key:(costs[key], key))
    return a if costs[a] <= GAMMA else None, costs[a]


def protect(event, args):
    if event=="open" and isinstance(args[0], (str,bytes,os.PathLike)):
        name = Path(os.fsdecode(args[0])).name
        if name == "teacher.npy" or name.endswith("-reveal.json") or name=="dense.json":
            raise PermissionError("Forbidden dense teacher input: "+str(args[0]))


def run(key):
    dest = RAW/key
    sealed = read(dest/"writer.json")
    arraysdir, hashes, groups = scopes(key)
    arrays = {}
    for name,expected in hashes.items():
        path = arraysdir/(name+".npy")
        assert ref.digest(path)==expected
        arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
    rows = {}
    for doc, item in sealed["documents"].items():
        for j in range(item["n"]):
            rows[item["start"]+j] = doc,j
    report = {}
    prepared, norms, all_bounds = {},{},{}
    observations, timing = {},{}
    metadata = {}
    for label, indices, menus, base, mixed, strongmixed in groups:
        initial = {m:find_action(g,base) for m,g in menus.items()}
        unresolved = [m for m in menus if initial[m][0] is None]
        pairs = sorted({tuple(sorted(pair)) for m in unresolved for pair in itertools.combinations(menus[m],2)})
        st = time.perf_counter()
        for i in indices:
            for a,b in pairs:
                for name in (a,b):
                    if (i,name) not in norms:
                        norms[i,name] = ref.certified_softmax(arrays[name][i])[2]
                if (i,a,b) not in prepared:
                    prepared[i,a,b] = prepare_pair(arrays[a][i], arrays[b][i], norms[i,a], norms[i,b])
        timing[(label,"common")] = time.perf_counter()-st
        actions = {}
        for kind in TAG:
            st = time.perf_counter()
            bounds = dict(base)
            for a,b in pairs:
                ab = pairkey(a,b)
                row_bounds = []
                for i in indices:
                    doc,j = rows[i]
                    if (kind,doc) not in observations:
                        desc = sealed["documents"][doc]
                        wire = (dest/(doc+"."+kind)).read_bytes()
                        assert hashlib.sha256(wire).hexdigest()==desc["methods"][kind]["sha256"]
                        pure,sides = unpack_envelope(wire)
                        assert hashlib.sha256(pure).hexdigest()==desc["pure_sha256"]
                        _,n,v,_ = HEADER.unpack_from(pure)
                        stride = shape(v)[2]
                        boxes = []
                        for r in range(n):
                            start = HEADER.size + r*stride
                            box = Supplemental(pure[start:start+stride],sides[r],v) if sides else None
                            boxes.append(box)
                            metadata[(kind,doc,r)] = box.info if box else {"stored_raw":True}
                        observations[kind,doc] = boxes
                    if (kind,i,a,b) not in all_bounds:
                        box = observations[kind,doc][j]
                        c = prepared[i,a,b]
                        if box:
                            all_bounds[kind,i,a,b] = box.pair(c)
                        else:
                            all_bounds[kind,i,a,b] = [math.nextafter(float(np.min(c.d))+c.offset[0],-math.inf),
                                                       math.nextafter(float(np.max(c.d))+c.offset[1],math.inf)]
                    row_bounds.append(all_bounds[kind,i,a,b])
                proposed = ref.intervals(row_bounds)
                bounds[ab] = [max(base[ab][0],proposed[0]), min(base[ab][1],proposed[1])]
                assert bounds[ab][0] <= bounds[ab][1]
            gained = {m:find_action(menus[m],bounds) for m in unresolved}
            actions[kind] = dict(certified=len(menus)-len(unresolved)+sum(v[0] is not None for v in gained.values()),
                                abstention_replay=gained)
            timing[(label,kind)] = time.perf_counter()-st
        report[label] = dict(menus=len(menus),pure=len(menus)-len(unresolved),mixed=mixed,
                             strengthened_mixed=strongmixed,baseline_unresolved={m:initial[m][1] for m in unresolved},
                             results=actions,timing_s={k:timing[label,k] for k in ("common",*TAG)})
        print(key,label, len(menus)-len(unresolved),*[v["certified"] for v in actions.values()],flush=True)
    sink = dict(key=key,scopes=report,side_rows={"%s/%s/%d"%k:v for k,v in metadata.items()},
                row_bounds={"%s/%d/%s/%s"%k:v for k,v in all_bounds.items()})
    (dest/"reader.json").write_text(json.dumps(sink,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("keys",nargs="+",choices=KEYS)
    args=parser.parse_args()
    sys.addaudithook(protect)
    for key in args.keys:
        run(key)
