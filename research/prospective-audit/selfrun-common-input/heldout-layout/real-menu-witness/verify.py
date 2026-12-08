"""Independently reconstruct rows, enclose KL losses and certify the two-world game."""
import argparse
from decimal import Decimal, localcontext
from fractions import Fraction as F
import gzip
import itertools
import json
import math
import os
from pathlib import Path
import sys

for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np
from reconstruct import HERE,WORK,V,alternative,corpus,sha


def down(x):
    return np.nextafter(x,-np.inf)


def up(x):
    return np.nextafter(x,np.inf)


def endpoint(d,lower):
    x=float(d)
    if lower and Decimal.from_float(x)>d:return math.nextafter(x,-math.inf)
    if not lower and Decimal.from_float(x)<d:return math.nextafter(x,math.inf)
    return x


def directed_sum(x,lower):
    side=down if lower else up
    while x.size>1:
        assert x.size%2==0
        x=side(x[::2]+x[1::2])
    return x[0]


def mean_bounds(pairs):
    return [s(float(sum((F(x[i]) for x in pairs),F())/len(pairs))) for i,s in enumerate((down,up))]


def weight_table():
    with localcontext() as c:
        c.prec=72
        a=[Decimal(-i).exp() for i in range(129)]
        return (np.array([endpoint(x.next_minus(),True) for x in a]),
                np.array([endpoint(x.next_plus(),False) for x in a]))


def probabilities(z,table):
    # Real exp(-r), 0 <= r <= 1, by alternating Taylor/Horner. See README for the absolute error.
    peak=float(np.max(z)); y=peak-z
    assert y.min()>=0 and y.max()<128.
    n=np.floor(y).astype(int)
    r=y-n
    poly=np.ones(len(y))
    for k in range(24,0,-1):
        poly=1-r*poly/k
    low=down(down(poly-2.**-40)*table[0][n])
    high=up(up(poly+2.**-40)*table[1][n])
    sl,sh=directed_sum(low,True),directed_sum(high,False)
    with localcontext() as c:
        c.prec=72
        base=Decimal.from_float(peak)
        l=(base+Decimal.from_float(float(sl)).ln().next_minus()).next_minus()
        h=(base+Decimal.from_float(float(sh)).ln().next_plus()).next_plus()
    return down(low/sh),up(high/sl),endpoint(l,True),endpoint(h,False)


def losses(teachers,candidates):
    table=weight_table()
    zn={n:[probabilities(z,table)[2:] for z in rows] for n,rows in candidates.items()}
    scores={}
    for w,rows in teachers.items():
        values={n:[] for n in candidates}
        for i,t in enumerate(rows):
            lo,hi,zlo,zhi=probabilities(t,table)
            for n,s in candidates.items():
                d=t-s[i];dl=down(d);dh=up(d)
                low=directed_sum(down(np.minimum(dl*lo,dl*hi)),True)
                high=directed_sum(up(np.maximum(dh*lo,dh*hi)),False)
                values[n].append([down(down(low-zhi)+zn[n][i][0]),up(up(high-zlo)+zn[n][i][1])])
        scores[w]={n:mean_bounds(v) for n,v in values.items()}
    return scores


def game(matrix):
    """Exact primal and dual for two rows and three actions."""
    n=len(matrix[0]);rows=matrix
    dual=[F(0),F(1)]
    mixtures=[tuple(F(i==j) for j in range(n)) for i in range(n)]
    for i,j in itertools.combinations(range(n),2):
        a,b=rows[0][i]-rows[0][j],rows[1][i]-rows[1][j]
        if a!=b:
            w=-b/(a-b)
            if 0<=w<=1:dual.append(w)
        a,b=rows[0][i]-rows[1][i],rows[0][j]-rows[1][j]
        if a!=b:
            w=-b/(a-b)
            if 0<=w<=1:mixtures.append(tuple(w if k==i else 1-w if k==j else F(0) for k in range(n)))
    val,prior=max((min(p*x+(1-p)*y for x,y in zip(*rows)),p) for p in dual)
    obj,mix=min((max(sum(w*v for w,v in zip(p,row)) for row in rows),p) for p in mixtures)
    assert val==obj
    return val,prior,mix


def regret(loss,names):
    win=min(names,key=lambda n:loss[n][1])
    assert all(n==win or loss[win][1]<loss[n][0] for n in names)
    return win,{n:([0.,0.] if n==win else [down(loss[n][0]-loss[win][1]),up(loss[n][1]-loss[win][0])]) for n in names}


def mixed_thresholds(forecast,rows):
    ans={}
    for tag in ("bitmapmix.avx2","bitmapmix.offset"):
        old=forecast["bounds"][tag]
        ans[tag]={}
        for key,interval in old.items():
            inputs=[rows[i]["bounds"][tag+".on"][key] for i in forecast["rows"]]
            part=[math.nextafter(math.nextafter(math.fsum(row[j] for row in inputs),side)/len(inputs),side)
                  for j,side in enumerate((-math.inf,math.inf))]
            ans[tag][key]=[max(interval[0],part[0]),min(interval[1],part[1])]
    return ans


def signed_upper(bounds,names,win):
    upper=[]
    for alt in names:
        if alt==win:continue
        key="/".join(sorted((win,alt)))
        upper.append(bounds[key][1] if win<alt else -bounds[key][0])
    return max(upper)


def verify(out,physical):
    search=json.loads(gzip.decompress((HERE/"split-search.json.gz").read_bytes()))
    spec=json.loads((HERE/"recipes.json").read_bytes())
    mats,head=corpus(spec,WORK)
    raw={w:alternative(w,spec["worlds"],mats,head) for w in ["source",*spec["worlds"]]}
    d=lambda rows:[np.frombuffer(b,dtype="<f4").astype(float) for b in rows]
    candidates={k:d(v) for k,v in mats.items() if k!="teacher"}
    scores=losses({w:d(v) for w,v in raw.items()},candidates)
    met={}
    for w,arm in scores.items():
        met[w]={}
        for k,interval in arm.items():
            a=search["loss_enclosures"][w][k]
            overlap=[max(interval[0],a[0]),min(interval[1],a[1])]
            assert overlap[0]<=overlap[1]
            met[w][k]=overlap
    if physical:
        sys.path.insert(0,str(HERE.parents[2]));import released_readers
        qev=HERE.parents[5]/"prospective-corpus/qeval-source.py"
        torch,api=released_readers.qeval(qev)
        assert torch.__version__==search["torch"]["version"] and torch.get_num_threads()==1 and torch.backends.cpu.get_cpu_capability()=="AVX2"
        assert sha((Path(torch.__file__).parent/"lib/torch_cpu.dll").read_bytes())==search["torch"]["binary"]
        for w,blocks in raw.items():
            for j,doc in enumerate(search["documents"]):
                given=(WORK/"packets"/(doc+".pure")).read_bytes()
                chunks=[]
                for b in blocks[j*2:j*2+2]:
                    z=torch.tensor(np.frombuffer(b,dtype="<f4").copy())
                    h=api["topk_of"](z.log_softmax(-1),14337)
                    ids=h.ids.numpy();mask=np.zeros(V,dtype=np.uint8);mask[ids]=1
                    chunks.extend((h.tail.numpy().astype("<f4").tobytes(),np.packbits(mask,bitorder="little").tobytes(),
                                   h.logprobs.numpy()[ids.argsort()].astype("<f4").tobytes()))
                assert b"".join(chunks)==given[44:] and sha(given)==search["physical"][w][doc]["pure"]["sha256"]
    frozen=json.loads((HERE.parent/"lfm350-forecast.json").read_bytes())
    objects=(HERE.parent/"lfm350-objects.json").read_bytes()
    assert sha(objects)==frozen["objects_sha256"]
    models=json.loads(objects)
    for n,v in models["recipes"].items():
        capture=(WORK/(n+"-capture.json")).read_bytes()
        assert sha(capture)==v["capture_sha256"]
        cap=json.loads(capture)
        assert cap["model_sha256"]==v["sha256"] and cap["sha256"]==spec["source_hashes"][n]
    forecast=frozen["scopes"]["rfc"]
    headers=json.loads(gzip.decompress((HERE.parent/"header-control/lfm350.json.gz").read_bytes()))["rows"]
    mixed=mixed_thresholds(forecast,headers)
    menus={}
    assert {m for m,r in forecast["decisions"].items() if not r["eligible"]["bitmap.avx2"]}==set(search["menu_source"])
    for menu,order in search["menu_source"].items():
        w="-".join(order[:2]);names=menu.split("/")
        state={s:regret(met[s],names) for s in ("source",w)}
        matrix=lambda i:[[F(v[n][i]) for n in names] for _,v in state.values()]
        lower,prior,_=game(matrix(0));upper,_,lottery=game(matrix(1))
        det=[min(max(row[i] for row in matrix(j)) for i in range(3)) for j in (0,1)]
        signed={k:signed_upper(v,names,order[0]) for k,v in mixed.items()}
        sure={k:max(0.,v) for k,v in signed.items()}
        assert state["source"][0]==order[0] and state[w][0]==order[1]
        assert lower>F(1,10000) and all(F(x)<=F(1,10000) for k,x in sure.items() if k.endswith("avx2"))
        menus[menu]=dict(names=names,worlds=state,deterministic=[down(float(det[0])),up(float(det[1]))],
                         lottery=[down(float(lower)),up(float(upper))],lower_dual_source_prior=str(prior),
                         upper_primal=[str(x) for x in lottery],mixed_source_upper=sure,mixed_source_signed_upper=signed,
                         pure_reader_source_upper=max(0.,signed_upper(forecast["bounds"]["bitmap.avx2"],names,order[0])))
    result=dict(protocol=search["protocol"],world_sha256={w:sha(b"".join(v)) for w,v in raw.items()},
                independent_loss_enclosures=scores,intersected_loss_enclosures=met,menus=menus,
                physical_replay=physical)
    blob=(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if out:
        if out.exists():assert blob==out.read_bytes()
        else:
            with out.open("xb") as f:f.write(blob)
    for k,v in menus.items():print(k,v["deterministic"],v["lottery"],v["mixed_source_upper"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--physical",action="store_true");p.add_argument("--out",type=Path)
    a=p.parse_args();verify(a.out,a.physical)
