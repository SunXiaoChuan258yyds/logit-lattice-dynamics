"""Evaluate the candidate-blind writer field, then read only packets and future candidates."""
from basis import RAW,WIT,arrays,np,read,save,verifier
from tail_moment import encode,paid_rows,upper,up
from qeval_bounds import prepare_pair
from itertools import combinations
from pathlib import Path
import math

def evaluate():
    mats,_,paid=arrays()
    words=np.array([encode(z,ids) for z,ids in zip(mats["teacher"],paid)],dtype="<f4")
    (RAW/"tail-moment.bin").write_bytes(words.tobytes())
    del mats["teacher"]
    words=np.fromfile(RAW/"tail-moment.bin",dtype="<f4")
    forecast=read(WIT.parent/"lfm350-forecast.json")["scopes"]["rfc"]
    menus=read(WIT/"verified.json")["menus"]
    pairnames=sorted({tuple(sorted(pair)) for m in menus for pair in combinations(m.split("/"),2)})
    norms={k:[verifier.probabilities(z.astype(float),verifier.weight_table())[2:] for z in a] for k,a in mats.items()}
    out={}
    for mode in ("offset","avx2"):
        rows=paid_rows(mode);bounds={}
        for a,b in pairnames:
            key=a+"/"+b
            old=forecast["bounds"]["bitmap."+mode][key]
            per=[]
            for i,(row,word) in enumerate(zip(rows,words)):
                c=prepare_pair(mats[a][i],mats[b][i],norms[a][i],norms[b][i])
                hi=float(up(upper(row,word,c.d)+c.offset[1]))
                lo=-float(up(upper(row,word,-c.d)-c.offset[0]))
                per.append((lo,hi))
            lo,hi=verifier.mean_bounds(per)
            bounds[key]=[max(old[0],float(lo)),min(old[1],float(hi))]
        decisions={}
        for k in menus:
            names=k.split("/")
            excess={a:max([0.]+[bounds[a+"/"+b][1] if a<b else -bounds[b+"/"+a][0] for b in names if b!=a]) for a in names}
            decisions[k]=dict(regret_upper=excess,eligible=[a for a in names if excess[a]<=1e-4])
        out[mode]=dict(bounds=bounds,decisions=decisions)
        print(mode,[(k,v["eligible"]) for k,v in decisions.items()],flush=True)
    save(RAW/"moment.json",dict(words=words.astype(float).tolist(),word_hex=(RAW/"tail-moment.bin").read_bytes().hex(),modes=out))

if __name__=="__main__":evaluate()
