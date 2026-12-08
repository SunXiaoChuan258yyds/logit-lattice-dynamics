"""Regenerate real-candidate risk differences and complete costs with the standard library."""
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from statistics import median

HERE=Path(__file__).resolve().parent
PAIRS=(("target","naive"),("target-B","bartowski"),("target-U","unsloth"))
FIELDS=("kld","nll","nll_base","nll2","nll_base2","nll_nll_base","same_top")


def read(p):
    return json.loads((HERE/p).read_bytes())


def sums(rows):
    return [len(rows)]+[math.fsum(r[k] for r in rows) for k in FIELDS]


def add(summaries):
    return [math.fsum(x) for x in zip(*summaries)]


def metrics(vals):
    n,*s=vals
    kl,ell,base,ell2,base2,cross,top=[q/n for q in s]
    corr=(cross-ell*base)/math.sqrt((ell2-ell**2)*(base2-base**2))
    return (kl,math.exp(ell),corr,top)


def q95(xs):
    xs=sorted(xs)
    def q(p):
        x=(len(xs)-1)*p
        i=int(x)
        return xs[i]+(x-i)*(xs[min(i+1,len(xs)-1)]-xs[i])
    return [q(.025),q(.975)]


def public_metrics():
    manifest=read("objects.json")
    suffixes=("q4_k","q4_k_m","q4_k-b","q4_k_m-bartowski","q4_k-u","q4_k_m-unsloth")
    rows={}
    for name,suffix in zip((name for pair in PAIRS for name in pair),suffixes,strict=True):
        record=manifest["records"][f"scores/Qwen3.5-4B-{suffix}.ppx"]
        lines=record["metrics"]
        def historical(prefix):
            line,=(s for s in lines if s.startswith(prefix))
            return float(line.split(":",1)[1].split()[0].strip("%"))
        rows[name]=dict(kld=historical("Mean    KLD"),ppl=historical("Mean PPL(Q)"),
                        nll_pearson=historical("Cor(")/100,
                        weight_bytes=manifest["objects"][name]["size"],source=record["url"])
    return rows


def winner(a, b, v, w):
    return a if v < w else b if w < v else None


def results():
    frame=read("ranges.json")
    chunks=frame["chunks"]
    rows={}
    historical=public_metrics()
    for pair in PAIRS:
        for n in pair:
            obj=read("scores/"+n+".json")
            r=obj["rows"]
            assert len(r)==443 and len({(x["chunk"],x["position"]) for x in r})==443
            rows[n]={}
            for c in chunks:
                selected=[x for x in r if x["chunk"]==c and x["position"] in frame["sample"][str(c)]]
                assert len(selected)==4
                rows[n][c]=sums(selected)
            full=[x for x in r if x["chunk"]==frame["entire_chunk"]]
            assert len(full)==383
            rows[n]["full"]=sums(full)
    rng=random.Random(20261208)
    boots=[rng.choices(chunks,k=len(chunks)) for _ in range(10000)]
    table=[]
    for a,b in PAIRS:
        ma=metrics(add(rows[a][c] for c in chunks))
        mb=metrics(add(rows[b][c] for c in chunks))
        delta=[x-y for x,y in zip(ma,mb)]
        bs=[]
        for idx in boots:
            aa=metrics(add(rows[a][c] for c in idx))
            bb=metrics(add(rows[b][c] for c in idx))
            bs.append([x-y for x,y in zip(aa,bb)])
        ci=[q95(xs) for xs in zip(*bs)]
        pa,pb=historical[a],historical[b]
        full=[metrics(rows[a]["full"]),metrics(rows[b]["full"])]
        decisions=dict(sample=winner(a,b,ma[0],mb[0]),one_chunk=winner(a,b,full[0][0],full[1][0]),
                       full_corpus_lookup=winner(a,b,pa["kld"],pb["kld"]),all_targeted=a,
                       larger_file=winner(a,b,-pa["weight_bytes"],-pb["weight_bytes"]))
        table.append(dict(pair=[a,b],historical=[pa,pb],decisions=decisions,metrics=["native_kld","ppl","nll_pearson","top1"],sample=[ma,mb],
              difference=delta,paired_chunk_95=ci,full=full))
    return table


def costs():
    raw=read("timing/actual-menu.json")["runs"]
    by={(x["repeat"],x["chunk"],x["mode"],x["reuse"]):x for x in raw}
    assert len(raw)==3*16*4*2 and len(by)==len(raw)
    printed=[]
    chunks=sorted({x["chunk"] for x in raw})
    for reuse in ("separate","shared"):
        for mode in ("native","effective","service"):
            rec=[]
            single=[]
            for c in chunks:
                ds=[];ws=[];bs=[];ms=[]
                for rep in range(3):
                    base=by[rep,c,"raw",reuse]
                    rm=by[rep,c,mode,reuse]
                    gap=base["wall_s"]-rm["wall_s"]
                    ds.append(gap)
                    ws.append(rm["writer"]["wall_s"])
                    bs.append(base["wall_s"]);ms.append(rm["wall_s"])
                if reuse=="separate":
                    # The six clients each pay their own read and decode in this arm.
                    # Each individual endpoint compares one request with paying one whole writer.
                    for name in by[0,c,mode,reuse]["client_wall_s"]:
                        values=[]
                        for rep in range(3):
                            base=by[rep,c,"raw",reuse]
                            arm=by[rep,c,mode,reuse]
                            values.append(base["client_wall_s"][name]-arm["client_wall_s"][name]-arm["writer"]["wall_s"])
                        single.append(median(values))
                gain=median([a-b for a,b in zip(ds,ws)])
                rec.append(dict(chunk=c,gain_s=gain,recurrent_s=median(ds),writer_s=median(ws),
                                raw_s=median(bs),format_s=median(ms)))
            r=random.Random(20261208)
            ci=q95([median(x["gain_s"] for x in r.choices(rec,k=len(rec))) for _ in range(10000)])
            scan_s=math.fsum(x["recurrent_s"] for x in rec)
            writer_s=math.fsum(x["writer_s"] for x in rec)
            cycles=(math.floor(writer_s/scan_s)+1 if scan_s>0 else None)
            printed.append(dict(reuse=reuse,layout=mode,summed_recurrent_advantage_s=scan_s,
                first_positive_six_candidate_cycles_pooled=cycles,
                single_client=(dict(median_net_s=median(single),positive=sum(x>0 for x in single),
                   total=len(single)) if single else None),positives=sum(x["gain_s"]>0 for x in rec),n=len(rec),
                median_net_s=median(x["gain_s"] for x in rec),paired_chunk_95=ci,
                sum_median_read_s=sum(x["format_s"] for x in rec),sum_median_direct_s=sum(x["raw_s"] for x in rec),
                sum_median_writer_s=sum(x["writer_s"] for x in rec),units="one six-candidate batch per four-position chunk"))
    return printed


if __name__=="__main__":
    print(json.dumps(dict(risk=results(),service=costs()),indent=2))
