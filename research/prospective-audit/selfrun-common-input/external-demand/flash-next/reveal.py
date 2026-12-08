"""Compare sealed candidate decisions with FP64 original-vocabulary KL and the public free reports."""
import argparse
from collections import Counter
import math
import statistics

import numpy as np

from acquire import BASE, DIG, HERE, RAW, REV, client, gitlock, matrix, read, save

GAMMA=.0001


def logs(z):
    x=np.asarray(z,dtype=np.float64).copy()
    x-=x.max(axis=1,keepdims=True)
    x-=np.log(np.exp(x).sum(axis=1,keepdims=True))
    return x


def kl(t,c):
    return np.maximum(0,np.sum(np.exp(t)*(t-c),axis=1))


def winner(delta):
    return "A" if delta<0 else "B" if delta>0 else "tie"


def regret(chosen,delta):
    return max(0.,delta if chosen=="A" else -delta)


def score_prediction(y,p):
    assert len(y)==len(p)
    return dict(TP=sum(t and v for t,v in zip(y,p)),TN=sum(not t and not v for t,v in zip(y,p)),
        FP=sum(not t and v for t,v in zip(y,p)),FN=sum(t and not v for t,v in zip(y,p)),correct=sum(t==v for t,v in zip(y,p)))


def reports(proxy):
    out={};files={}
    manifest={r["path"]:r for r in read(RAW/"manifest.json")["files"]}
    for k,name in [("A","kl-wiki2-td.json"),("B","kl-wiki2-xe.json")]:
        n="results/"+name; p=RAW/n
        if not p.exists():
            resp=client(proxy).get(BASE+n,timeout=55);resp.raise_for_status()
            p.parent.mkdir(exist_ok=True);p.write_bytes(resp.content)
        b=p.read_bytes()
        if n in manifest:assert len(b)==manifest[n]["bytes"] and DIG(b)==manifest[n]["sha256"]
        d=read(p);out[k]={r["id"]:r for r in d["cases"]}
        files[k]=dict(url=BASE+n,sha256=DIG(b),bytes=len(b),top_level_fields=list(d))
    return out,files


def reveal(proxy,lock):
    gitlock("decisions.json",lock)
    obs=read(HERE/"decisions.json");pred=read(HERE/"predictions.json");f=read(HERE/"frame.json")
    pub,files=reports(proxy)
    docs={};deltas=[];errs=[];counts=Counter();rowcoverage=Counter();worst=Counter()
    all_pub={k:[] for k in pub}
    for case,item in f["docs"].items():
        ps=item["positions"];t=logs(matrix("teacher",case))
        candidate={k:kl(t,logs(matrix(k,case))) for k in pub}
        official={}
        for k in pub:
            rec=pub[k][case]
            assert rec["positions"]==list(range(2048)) and len(rec["position_kld"])==2048
            all_pub[k].extend(rec["position_kld"]);official[k]=np.asarray(rec["position_kld"],dtype=float)[ps]
            errs.extend(abs(candidate[k]-official[k]).tolist())
        rows=[]
        for j,pos in enumerate(ps):
            delta=float(candidate["A"][j]-candidate["B"][j]);deltas.append(delta)
            b=obs["docs"][case]["rows"][j]["bounds"]
            for name,(lo,hi) in b.items():
                assert lo<=delta<=hi,(case,pos,name,delta,lo,hi)
                rowcoverage[name]+=bool(hi<=GAMMA or -lo<=GAMMA)
            rows.append(dict(position=pos,A=float(candidate["A"][j]),B=float(candidate["B"][j]),delta_A_minus_B=delta,
                official_A=float(official["A"][j]),official_B=float(official["B"][j])))
        d=math.fsum(r["delta_A_minus_B"] for r in rows)/4
        official_full_delta=(math.fsum(pub["A"][case]["position_kld"])-math.fsum(pub["B"][case]["position_kld"]))/2048
        docs[case]=dict(rows=rows,sample_delta=d,dense_winner=winner(d),full_document_delta_from_published_rows=official_full_delta,
            full_document_winner=winner(official_full_delta))
        for name,decision in obs["docs"][case]["decisions"].items():
            lo,hi=decision["bound"];assert lo<=d<=hi
            if decision["eligible"]:
                counts[name]+=1
                for file in decision["eligible"]:
                    loss=regret(file,d);assert loss<=GAMMA
                    worst[name]=max(worst[name],loss)
    assert len(deltas)==40 and max(errs)<1e-9
    original_delta=(math.fsum(all_pub["A"])-math.fsum(all_pub["B"]))/len(all_pub["A"])
    assert len(all_pub["A"])==len(all_pub["B"])==20480 and original_delta!=0
    published=winner(original_delta)
    yy=[bool(x["decisions"]["pure"]["eligible"]) for x in obs["docs"].values()]
    pp=[pred["docs"][k]["predicts_pure_suffices"] for k in obs["docs"]]
    signed=math.fsum(deltas)/len(deltas)
    for dec in obs["pooled"].values():
        assert dec["bound"][0]<=signed<=dec["bound"][1]
    return dict(docs=docs,published_sources=files,locked_decisions=lock,official_reports_positions_per_candidate=20480,
        dense_KL_max_abs_difference_from_original=max(errs),dense_KL_values_checked=len(errs),pooled_delta=signed,pooled_winner=winner(signed),
        original_20480_delta=original_delta,original_winner=published,
        public_global_rule=dict(chosen=published,strict_document_hits=sum(x["dense_winner"]==published for x in docs.values()),
            within_gamma_documents=sum(regret(published,x["sample_delta"])<=GAMMA for x in docs.values()),
            max_document_regret=max(regret(published,x["sample_delta"]) for x in docs.values())),
        free_official_per_row_rule=dict(strict_document_hits=sum(winner(math.fsum(r["official_A"]-r["official_B"] for r in x["rows"])/4)==x["dense_winner"] for x in docs.values())),
        document_releases={name:counts[name] for name in obs["pooled"]},row_releases=dict(rowcoverage),
        worst_realized_regret_among_eligible=dict(worst),
        prediction=dict(teacher_rule=score_prediction(yy,pp),always_pure=score_prediction(yy,[True]*len(yy)),
                        always_abstain=score_prediction(yy,[False]*len(yy))),
        byte_cost=dict(teacher_range_payload=40*248320*4,both_candidate_range_payload=80*248320*4,
                       one_layout_10_document_bytes=sum(x["packets"]["pure"]["bytes"] for x in pred["docs"].values()),
                       published_position_report_bytes=sum(x["bytes"] for x in files.values())))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--proxy");p.add_argument("--lock",required=True)
    a=p.parse_args()
    save(HERE/"reveal.json",reveal(a.proxy,a.lock))
