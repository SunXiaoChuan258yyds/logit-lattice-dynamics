"""How closely can rank one describe non-self scores on the actual seven-file panels?"""
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
from math import isqrt
from pathlib import Path
import json

from transfer import ledgers

HERE = Path(__file__).resolve().parent


def witness(table, unit, teachers, actions):
    # H is nine times the ordinary two-way centered 3x3 matrix in native score units.
    sub = [[table[t][a] for a in actions] for t in teachers]
    rows = list(map(sum,sub))
    cols = list(map(sum,zip(*sub)))
    whole = sum(rows)
    h = [[9*v-3*rows[i]-3*cols[j]+whole for j,v in enumerate(row)] for i,row in enumerate(sub)]
    norm_sq = sum(v*v for row in h for v in row)
    if not norm_sq:
        return F(0)
    minors_sq = sum((h[i][k]*h[j][l]-h[j][k]*h[i][l])**2
                    for i,j in combinations(range(3),2) for k,l in combinations(range(3),2))
    # After centering, an entrywise error eps has Frobenius norm <= 3 eps.
    # sigma_2 >= sigma_1 sigma_2 / ||H||_F; sum(minors^2) = sigma_1^2 sigma_2^2.
    return F(minors_sq,norm_sq*(27*unit)**2)


def check():
    names,unit,tables,_,order=ledgers()
    records=[]
    for block in [147,*order]:
        s= tables[block]
        candidates=[]
        for ts in combinations(range(7),3):
            for ac in combinations([a for a in range(7) if a not in ts],3):
                candidates.append((witness(s,unit,ts,ac),ts,ac))
        assert len(candidates)==140
        lower,ts,ac=max(candidates)
        decimal_floor=isqrt((lower.numerator*10**24)//lower.denominator)
        assert F(decimal_floor,10**12)**2<=lower<F(decimal_floor+1,10**12)**2
        records.append(dict(block=block,teachers=[names[i] for i in ts],actions=[names[i] for i in ac],
                            squared_error_lower=str(lower),conservative_error_nat=decimal_floor/10**12))
    return dict(scope="retrospective off-diagonal interaction check on genuine binary64 means",
                disjoint_three_by_three=140,heldout_sha256=sha256((HERE/"cross.json").read_bytes()).hexdigest(),
                records=records)


if __name__=="__main__":
    obj=check()
    data=(json.dumps(obj,indent=2)+"\n").encode()
    f=HERE/"real-rank.json"
    if f.exists():
        assert f.read_bytes()==data
    else:
        f.write_bytes(data)
    print([r["conservative_error_nat"] for r in obj["records"]])
