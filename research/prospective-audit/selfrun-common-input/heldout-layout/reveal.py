"""Open teacher rows only after both families' predictions are immutable in Git."""
import argparse
from itertools import combinations
import math
import os
import sys
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np
from inputs import FAMILIES,HERE,REG,ROOT,STUDY,WORK,binding,read,save,sha
from acquire import RECIPES
sys.path.insert(0,str(ROOT/"experiments"))
from market_score import certified_softmax,opened_bounds
sys.path.insert(0,str(STUDY))
import readers as r
from dense_audit import normal


def oriented(a,b,bounds):
    if a==b: return (0.,0.)
    if a<b: return bounds[a+"/"+b]
    lo,hi=bounds[b+"/"+a]
    return -hi,-lo


def summarize(pred,details):
    scopes={}
    for label,scope in pred["scopes"].items():
        idx=scope["rows"]
        kl={a:r.mean([details[i]["score"][a] for i in idx]) for a in RECIPES}
        gaps={k:r.intervals([details[i]["bounds"][k] for i in idx]) for k in details[0]["bounds"]}
        sets={k:[] for k in scope["bounds"]}
        cert_errors={k:[] for k in sets}
        point={k:dict(exact=0,within=0,material=[],uncertain=[]) for k in scope["points"]}
        actions={}
        for menu,decision in scope["decisions"].items():
            names=menu.split("/")
            winner=min(names,key=lambda a:(kl[a],a))
            unique=all(b==winner or oriented(winner,b,gaps)[1]<0 for b in names)
            assert unique, ("unresolved exact winner",label,menu)
            for cert,eligible in decision["eligible"].items():
                if not eligible:continue
                sets[cert].append(menu)
                for action in eligible:
                    lo,hi=oriented(action,winner,gaps)
                    if lo>r.GAMMA:cert_errors[cert].append([menu,action,lo,hi])
                    elif hi>r.GAMMA:raise ValueError(("unresolved certified choice",label,menu,cert,action))
            for k,action in decision["picks"].items():
                lo,hi=oriented(action,winner,gaps)
                point[k]["exact"]+=int(action==winner)
                if hi<=r.GAMMA:point[k]["within"]+=1
                elif lo>r.GAMMA:point[k]["material"].append(dict(menu=menu,pick=action,winner=winner,excess=kl[action]-kl[winner]))
                else:point[k]["uncertain"].append(menu)
            actions[menu]=winner
        diff={}
        for mode in ("avx2","offset"):
            a,b=map(set,(sets["bitmap."+mode],sets["bitmapmix."+mode]))
            diff[mode]=dict(both=sorted(a&b),pure_only=sorted(a-b),mixed_only=sorted(b-a),
                            neither=sorted(set(actions)-(a|b)))
        scopes[label]=dict(kl=kl,dense_pairs=gaps,winners=actions,certified_sets=sets,
                           errors=cert_errors,point=point,bitmap_differences=diff,
                           panel_bytes=scope["bytes"])
    return scopes


def run(lock,f):
    for family in FAMILIES:
        binding(HERE/(family+"-forecast.json"),lock)
        binding(HERE/(family+"-objects.json"),lock)
    pred=read(HERE/(f+"-forecast.json"))
    binding(HERE/(f+"-packets.json"),pred["packet_lock"])
    packets=read(HERE/(f+"-packets.json"))
    dest=WORK/f
    assert sha(dest/"blind-rows.json")==pred["per_row_sha256"]
    blind=read(dest/"blind-rows.json")
    rows=read(dest/"rows.json")["rows"]
    assert len(rows)==len(blind)==24 and sha(dest/"rows.json")==pred["rows_sha256"]
    paths={a:dest/(a+".npy") for a in ("teacher",*RECIPES)}
    assert sha(paths["teacher"])==packets["teacher_array_sha256"]
    assert all(sha(paths[a])==pred["candidates"][a] for a in RECIPES)
    mats={k:np.load(path,allow_pickle=False,mmap_mode="r") for k,path in paths.items()}
    min_slack={k:math.inf for k in blind[0]["bounds"]}
    nchecks={k:0 for k in min_slack}
    details=[]
    for i,frame in enumerate(rows):
        assert i==frame["row"]==blind[i]["row"]
        teacher=mats["teacher"][i]
        p_log=normal(teacher)
        p=np.exp(p_log)
        t=certified_softmax(teacher)
        z={a:mats[a][i].astype(float) for a in RECIPES}
        norms={a:certified_softmax(x)[2] for a,x in z.items()}
        scores={a:float(np.dot(p,p_log-normal(x))) for a,x in z.items()}
        vals={}
        for a,b in combinations(RECIPES,2):
            key=a+"/"+b
            l,u=opened_bounds(t,z[a],z[b],norms[a],norms[b])
            assert l<=scores[a]-scores[b]<=u
            for k in min_slack:
                bl,bu=blind[i]["bounds"][k][key]
                s=min(l-bl,bu-u)
                min_slack[k]=min(min_slack[k],s)
                nchecks[k]+=1
                if s<0:raise ValueError(("dense enclosure outside blind bound",f,k,i,key,s))
            vals[key]=[l,u]
        details.append(dict(frame,score=scores,bounds=vals))
    dst=dest/"dense-rows.json"
    save(dst,details)
    scopes=summarize(pred,details)
    save(HERE/(f+"-reveal.json"),dict(family=f,registration=REG,forecast_lock=lock,
                    forecast_sha256=sha(HERE/(f+"-forecast.json")),scopes=scopes,
                    checked_row_pairs=nchecks,minimum_enclosure_slack=min_slack,dense_rows_sha256=sha(dst)))
    for name,q in scopes.items():
        print(f,name,{k:len(x) for k,x in q["certified_sets"].items()},{k:(v["exact"],len(v["material"])) for k,v in q["point"].items()})
        print({m:{k:len(a) for k,a in d.items()} for m,d in q["bitmap_differences"].items()})


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("family",choices=FAMILIES)
    a.add_argument("--lock",required=True)
    args=a.parse_args()
    run(args.lock,args.family)
