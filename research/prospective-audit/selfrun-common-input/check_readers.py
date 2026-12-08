"""Exercise the sealed readers on generated arrays, with the teacher removed before blind()."""
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import readers as r
from paired_reference import normalized


def check(folder):
    rng = np.random.default_rng(24860)
    n, v = 4, 128
    z = rng.normal(size=(n,v)).astype("<f4")*2
    rows = [dict(row=i, doc=f"test{i//2}", position0=3+i%2, target_id=6) for i in range(n)]
    r.save(folder/"rows.json", dict(width=v, family="smol135", rows=rows))
    rows_sha = r.digest(folder/"rows.json")
    arrays = {"teacher":z}
    for name, sigma in (("early",.01),("late",.3),("middle",1.)):
        arrays[name] = (z+rng.normal(0,sigma,(n,v))).astype("<f4")
    for name,value in arrays.items():
        np.save(folder/(name+".npy"),value)
    for manifest,names in (("teacher",["teacher"]),("candidates",r.NAMES)):
        hashes = {name:r.digest(folder/(name+".npy")) for name in names}
        r.save(folder/(manifest+"-capture.json"),dict(rows_sha256=rows_sha,array_sha256=hashes))
    r.pack(folder,"smol135",r.ZIG,fixture=True)
    (folder/"teacher.npy").rename(folder/"escrow.npy")
    predicted = r.blind(folder,"smol135",fixture=True)
    for scope in predicted["scopes"].values():
        ix = scope["rows"]
        p = np.exp(normalized(z[ix]))
        ce = {k:float(np.mean(-np.sum(p*normalized(arrays[k][ix]),axis=1))) for k in r.NAMES}
        for tier in scope["tiers"].values():
            for k,(lo,hi) in tier["single_ce"].items():
                assert lo <= ce[k] <= hi
            for method in ("paired","separate"):
                for pair,(lo,hi) in tier[method].items():
                    a,c = pair.split("/")
                    assert lo <= ce[a]-ce[c] <= hi
            for menu in tier["menus"].values():
                names = menu["names"]
                optimum = min(ce[n] for n in names)
                for method in r.CERTS:
                    pick = menu["picks"][method]
                    assert pick is None or ce[pick]-optimum <= r.GAMMA
                anchor = menu["picks"]["midpoint"]
                required = []
                for a,c in combinations(names,2):
                    lo,hi = tier["paired"][f"{a}/{c}"]
                    if anchor == a:
                        required.append(hi)
                    elif anchor == c:
                        required.append(-lo)
                assert len(required) == menu["anchor_pairs_required"] == len(names)-1
                assert menu["picks"]["anchored_midpoint"] == (anchor if max(required) <= r.GAMMA else None)
            assert 0 <= tier["native_bytes"]-tier["topk_bytes"] < 12*len(ix)
    print("Synthetic b13032 and qeval packets, blind isolation, both interval methods and anchored decisions passed.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    with TemporaryDirectory(prefix="selfrun-reader-fixture-") as tmp:
        check(Path(tmp))

