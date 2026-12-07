"""Open the teacher only against a supplied, previously published prediction-lock digest."""
import argparse
import hashlib
import io
import itertools
import math
import subprocess
import sys
import tempfile
import time

import numpy as np

from archive import FILES,HERE,WORK,read,save,sha
from capture_late import inputs
from market_score import certified_softmax,opened_bounds
from reader import mean_bounds


def load_once(f,expected):
    raw=f.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    assert digest==expected
    return np.load(io.BytesIO(raw),allow_pickle=False),dict(path=str(f.relative_to(WORK).as_posix()),bytes=len(raw),sha256=digest)


def normalized(z):
    t=z.astype(float);t-=t.max()
    return t-math.log(np.exp(t).sum())


def arrays(fam,names,i,j):
    prod=read(WORK/"producer.json")["families"][fam]
    dense,teacher=load_once(WORK/"escrow"/(fam+".npy"),prod["escrow_sha256"])
    z={};reads={}
    for n in names:
        folder=WORK/"capture"/(fam+"-"+n);cap=read(folder/"complete.json")
        offset=0;rows=[];receipts=[]
        for item in cap["documents"]:
            end=offset+item["n_positions"]
            if i<end and j>offset:
                a,receipt=load_once(folder/(item["case"]+".npy"),item["sha256"])
                rows.extend(a[max(0,i-offset):min(len(a),j-offset)]);receipts.append(receipt)
            offset=end
        assert len(rows)==j-i
        z[n]=rows;reads[n]=receipts
    return dense[i:j],teacher,z,reads


def fast_sender(fam,names,i,j):
    start,cpu=time.perf_counter(),time.process_time()
    dense,teacher,z,reads=arrays(fam,names,i,j)
    scores={n:[] for n in names}
    for k,row in enumerate(dense):
        p=np.exp(normalized(row))
        for n in names:
            scores[n].append(float(-np.sum(p*normalized(z[n][k]))))
    order=sorted(names,key=lambda n:(math.fsum(scores[n]),n))
    orders=list(itertools.permutations(sorted(names)))
    bits=(len(orders)-1).bit_length()
    payload=orders.index(tuple(order)).to_bytes((bits+7)//8,"big")
    return dict(order=order,payload_hex=payload.hex(),wall=time.perf_counter()-start,cpu=time.process_time()-cpu,
        candidate_bytes=sum(r["bytes"] for group in reads.values() for r in group),teacher_bytes=teacher["bytes"])


def oracle(fam,sid,names,i,j):
    fast=fast_sender(fam,names,i,j)
    wall,cpu=time.perf_counter(),time.process_time()
    dense,teacher,z,reads=arrays(fam,names,i,j)
    labels=[]
    for case,ids,pos in inputs(fam):
        labels.extend([ids[p+1] if p+1<len(ids) else None for p in pos])
    vals={n:[] for n in names};real={n:[] for n in names};hit={n:[] for n in names}
    contrasts={k:[] for k in itertools.combinations(sorted(names),2)}
    for l,t in enumerate(dense):
        logp=normalized(t);mass=np.exp(logp);p=certified_softmax(t)
        norm={}
        for n in names:
            a=z[n][l];lp=normalized(a);norm[n]=certified_softmax(a)[2]
            vals[n].append(float(np.sum(mass*(logp-lp))))
            target=labels[i+l]
            real[n].append(float(-lp[target]) if target is not None else None)
            hit[n].append(int(np.argmax(a)==target) if target is not None else None)
        for (left,right),dest in contrasts.items():
            lo,hi=opened_bounds(p,z[left][l].astype(float),z[right][l].astype(float),norm[left],norm[right])
            dest.append([lo,hi])
    means={n:math.fsum(v)/len(v) for n,v in vals.items()}
    intervals={"+".join(k):mean_bounds(v) for k,v in contrasts.items()}
    order=sorted(names,key=lambda n:(means[n],n))
    orders=list(itertools.permutations(sorted(names)));bits=(len(orders)-1).bit_length()
    index=orders.index(tuple(order));payload=index.to_bytes((bits+7)//8,"big")
    assert fast["order"]==order and fast["payload_hex"]==payload.hex()
    sender_wall=time.perf_counter()-wall;sender_cpu=time.process_time()-cpu
    with tempfile.TemporaryDirectory() as tmp:
        tick=time.perf_counter()
        msg=subprocess.run([sys.executable,str(HERE/"decode_order.py"),*sorted(names)],input=payload,capture_output=True,cwd=tmp,check=True)
        decoder_seconds=time.perf_counter()-tick
    import json
    answers=json.loads(msg.stdout)
    assert all(min(key.split("+"),key=lambda n:(means[n],n))==name for key,name in answers.items())
    assert all(lo<=means[a]-means[b]<=hi for k,(lo,hi) in intervals.items() for a,b in [k.split("+")])
    return dict(order=order,means=means,intervals=intervals,row_KL=vals,row_next_nll=real,row_top1=hit,labels=labels[i:j],
        index=index,payload_hex=payload.hex(),bits=bits,wire_bytes=len(payload),winner_bits=(len(names)-1).bit_length(),
        menus_decoded=len(answers),rank_only_sender=fast,audit_wall=sender_wall,audit_cpu=sender_cpu,decoder_wall=decoder_seconds,
        teacher_input=teacher,candidate_inputs=reads,teacher_bytes=teacher["bytes"],
        candidate_bytes=sum(r["bytes"] for group in reads.values() for r in group),
        label_count=sum(v is not None for v in labels[i:j]))


def validate(pred,truth):
    src=read(HERE/"sources.json")["candidates"][pred["family"]]
    menus={}
    for k,m in pred["menus"].items():
        if m["status"]!="ok":
            menus[k]=dict(status="failed");continue
        names=m["names"];means={n:truth["means"][n] for n in names};best=min(names,key=lambda n:(means[n],n))
        regret={n:means[n]-means[best] for n in names}
        for a,b in itertools.combinations(sorted(names),2):
            low,hi=truth["intervals"][a+"+"+b]
            for cost in [pred["pairs"][a+"/"+b]["direct"],*pred["pairs"][a+"/"+b]["curve"].values()]:
                c,d=cost["interval"];assert c<=low<=hi<=d
        for r in [m["direct"],*m["trace"].values()]:assert all(regret[n]<=.0001 for n in r["adequate"])
        meta={"earliest":min(names,key=lambda n:(src[n]["utc"],n)),
            "smallest":min(names,key=lambda n:(src[n]["bytes"],n)),"largest":min(names,key=lambda n:(-src[n]["bytes"],n))}
        for pub in sorted(set(src[n]["repo"].split("/")[0] for n in names)):
            meta["fixed/"+pub]=min(n for n in names if src[n]["repo"].split("/")[0]==pub)
        actions={**meta,"qeval":m["qeval"],"native_point":m["native_point"],"certified":m["progressive"]["pick"]}
        menus[k]=dict(status="ok",best=best,names=names,regrets=regret,actions=actions,metadata=meta,
            gap=sorted(means.values())[1]-means[best],material={t:(regret[n]>.0001 if n else None) for t,n in actions.items()})
    return menus


def reveal(lock):
    assert sha(HERE/"predictions.json")==lock
    pred=read(HERE/"predictions.json");out={}
    for s,x in pred["scopes"].items():
        fam,sid=s.split("/");a,b=x["indices"];names=sorted(x["models"])
        if len(names)<2:continue
        tr=oracle(fam,sid,names,a,b)
        out[s]=dict(truth=tr,decisions=validate(x,tr))
        if fam=="qwen" and sid=="all" and all(n in names for n in FILES["qwen"][:-1]):
            out[s]["primary_known_sender"]=oracle(fam,sid,sorted(FILES["qwen"][:-1]),a,b)
        print(s,"verified",flush=True)
    save(HERE/"results.json",dict(prediction_sha256=lock,scopes=out))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--published-prediction-sha256",required=True)
    reveal(p.parse_args().published_prediction_sha256)
