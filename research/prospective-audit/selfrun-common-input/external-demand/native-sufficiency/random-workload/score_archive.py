"""Score a realized cache with candidate logits only. No native teacher or scores required."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path

from evaluate import candidate_arrays, exact
from writer import MASS_UNIT, Q, V, kernel, load, np, read


def score(archive, candidates):
    _, rows = read(archive.read_bytes())
    if not rows:
        raise ValueError("Empty archive")
    result = []
    with kernel() as (_,normalizer,_):
        for manifest,folder in candidates:
            arrays = candidate_arrays(load(manifest),folder)
            total = F(0)
            for (c,j),(_target,_sha,mass,ids,y,_mode) in rows.items():
                arr,positions = arrays[c]
                z = arr[positions[j]]
                if z.shape != (V,):
                    raise ValueError("Unexpected vocabulary")
                norm = F(normalizer(z))
                mid = (F(float(z.min()))+F(float(z.max())))/2
                weighted = sum((int(k)*F(float(v)) for k,v in zip(y,z[ids])),F(0))
                total += F(mass,MASS_UNIT)*(norm-mid) - (weighted-int(y.sum(dtype=np.uint64))*mid)/Q
            result.append(total/len(rows))
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--candidate",nargs=2,metavar=("MANIFEST","ARRAY_FOLDER"),action="append",required=True)
    args = parser.parse_args()
    values = score(args.archive,[(Path(a),Path(b)) for a,b in args.candidate])
    print(json.dumps(dict(candidate_dependent_mean_losses=[exact(v) for v in values],
                          first_minus_following=[exact(values[0]-v) for v in values[1:]]),indent=2))

