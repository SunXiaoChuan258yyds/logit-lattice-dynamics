"""Fit public-coin encoding and a hard input law; the verifier needs only Python."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from game import HERE, INPUT, SCALE, bounds, members, partitions, read_game
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def simplex(labels, values):
    values = np.maximum(0.,np.asarray(values,dtype=float))
    if not np.any(values):
        raise ArithmeticError("A probability distribution has zero floating mass")
    raw = SCALE * values / values.sum()
    counts = np.floor(raw).astype(np.int64)
    missing = SCALE - sum(int(x) for x in counts)
    assert 0 <= missing <= len(labels)
    for i in np.argsort(-(raw-counts),kind="stable")[:missing]:
        counts[i] += 1
    return {key:int(v) for key,v in zip(labels,counts) if v}


def solve(game, denom, k):
    parts = partitions(game.teachers,k)
    cells = sorted(set().union(*parts))
    pids = list(range(len(parts)))
    cid = {c:len(parts)+i for i,c in enumerate(cells)}
    epigraph = len(parts)+len(cells)
    variables = epigraph+1
    eq, rhs, ub = [],[],[]
    def row(entries,value=0):
        idx = len(rhs)
        eq.extend((idx,j,z) for j,z in entries)
        rhs.append(value)
    row([(j,1.) for j in pids],1.)
    for c in cells:
        row([(cid[c],1.)]+[(j,-1.) for j,p in enumerate(parts) if c in p])
    inputs = {x:i for i,x in enumerate(game.inputs)}
    ub.extend((i,epigraph,-1.) for i in range(len(inputs)))
    buckets = {}
    # Scale every regret and the epigraph to milli-nats before fitting.
    for c in cells:
        for m in game.menus:
            actions = game.actions(c,m)
            if not actions:
                continue
            if len(actions)==1:
                ids=[cid[c]]
            else:
                ids=list(range(variables,variables+len(actions)))
                variables += len(actions)
                row([(j,1.) for j in ids]+[(cid[c],-1.)])
                buckets[c,m] = (actions,ids)
            for a,j in zip(actions,ids):
                for t in members(c & ~m):
                    r=game.regret[t,m,a]
                    if r:
                        ub.append((inputs[t,m],j,1000*r/denom))
    def matrix(entries,n):
        i,j,z=zip(*entries)
        return coo_matrix((z,(i,j)),shape=(n,variables)).tocsr()
    objective=np.zeros(variables)
    objective[epigraph]=1.
    res=linprog(objective,A_ub=matrix(ub,len(inputs)),b_ub=np.zeros(len(inputs)),
                A_eq=matrix(eq,len(rhs)),b_eq=rhs,method="highs",
                options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
    if not res.success:
        raise RuntimeError(res.message)
    q=simplex(parts,res.x[pids])
    cells_in_support=set().union(*q)
    pi=simplex(list(inputs),-res.ineqlin.marginals)
    policies=[]
    for (c,m),(actions,ids) in buckets.items():
        if c not in cells_in_support or max(res.x[ids])<=0:
            continue
        policy=simplex(actions,res.x[ids])
        if policy != {actions[0]:SCALE}:
            policies.append([c,m,list(policy.items())])
    code=dict(messages=k,partitions=list(q.items()),conditional=policies,
              adversary=[[t,m,v] for (t,m),v in pi.items()])
    low,high=bounds(game,denom,code)
    code.update(lower=str(low),upper=str(high))
    print(k,len(parts),variables,len(pi),float(low),float(high),flush=True)
    return code


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE/"certificate.json")
    args=parser.parse_args()
    game,denom=read_game()
    codes=[solve(game,denom,k) for k in (1,2,3)]
    obj=dict(input_sha256=sha256(INPUT.read_bytes()).hexdigest(),bounds=codes)
    args.output.write_text(json.dumps(obj,separators=(",",":"))+"\n",encoding="utf8")
