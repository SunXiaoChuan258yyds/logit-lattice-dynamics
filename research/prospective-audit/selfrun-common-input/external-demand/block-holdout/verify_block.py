"""Independent standard-library reconstruction of sampling, signed choices, true comparisons and finite-population limits."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
from math import comb
from statistics import mean,median
import gzip
import json
from pathlib import Path
import struct

HOME=Path(__file__).resolve().parent
def read(name):return json.loads((HOME/name).read_bytes())
def digest(name):return sha256((HOME/name).read_bytes()).hexdigest()
def require(test):
    if not test:raise ValueError("Independent block verification failed")

def intervals(N,n):
    d=comb(N,n);accepted=[[] for _ in range(n+1)];coverage=[]
    for K in range(N+1):
        left=max(0,K+n-N);right=min(K,n)
        w=[comb(K,k)*comb(N-K,n-k) if left<=k<=right else 0 for k in range(n+1)]
        cumulative=0;covered=0
        for k,count in enumerate(w):
            upper=d-cumulative;cumulative+=count
            if count and min(cumulative,upper)*40>=d:
                accepted[k].append(K);covered+=count
        require(sum(w)==d);coverage.append(F(covered,d))
    return [(min(x),max(x)) for x in accepted],min(coverage)

def run():
    plan=read("draw.json");p=read("predictions.json");r=read("reveal.json");report=read("results.json")
    public=read("public-panel.json")["choices"]
    require(r["prediction_sha256"]==digest("predictions.json") and p["family"]==96)
    pool=[i for i in range(386) if i not in plan["excluded"]];os_words=iter(plan["raw_os_draw_words"])
    uniform=[]
    for n in range(370,354,-1):
        for word in os_words:
            if word<65536-65536%n:
                uniform.append(pool.pop(word%n));break
    require(uniform==plan["blocks"] and next(os_words,None) is None)
    raw=gzip.decompress((HOME/"native-fields.f64.gz").read_bytes())
    require(sha256(raw).hexdigest()==r["uncompressed_sha256"] and r["gzip_sha256"]==digest("native-fields.f64.gz"))
    vals=iter(struct.iter_unpack("<12d",raw));loss={}
    for c,j,t in r["rows"]:
        loss[c,j]={name:F(next(vals)[0]) for name in r["candidates"]}
    require(next(vals,None) is None and len(loss)==512)
    blocks={b["chunk"]:b for b in report["blocks"]}
    nets=[];switches=0;covered=0;oner=0;excesses={};oracles=0
    rowsizes=read("sealed.json")["blocks"]
    for c in uniform:
        frame=plan["frames"][str(c)]
        js=frame["positions"];pilot=frame["pilot"];signed=p["blocks"][str(c)];res=blocks[c]["menus"]
        ready=rowsizes[str(c)];msg=(HOME/"messages"/f"{c}.qcert").read_bytes()
        require(msg[:8]==b"QCERT001" and sha256(msg[:-32]).digest()==msg[-32:] and len(msg)==ready["bytes"])
        require(sha256(msg).hexdigest()==ready["sha256"])
        gains=[];oracle=False
        for idx,menu in enumerate(plan["menus"]):
            forecast=signed[str(idx)];old=public[idx];evaluation=res[idx]
            points={};upper={};avg={n:mean(loss[c,j][n] for j in js) for n in menu}
            for a,b in combinations(menu,2):
                pair=forecast["pairs"][a+"/"+b]
                lo,mid,hi=map(F,(pair["lo"],pair["point"],pair["hi"]))
                points[a,b]=mid;points[b,a]=-mid;upper[a,b]=hi;upper[b,a]=-lo
                covered+=int(lo<=avg[a]-avg[b]<=hi)
            pick=min(menu,key=lambda name:(points.get((name,old),F(0)),name))
            worst=max(upper[pick,k] for k in menu if k!=pick)
            cap=len(msg)<=2**19
            can_switch=cap and pick!=old and worst<F(1,10000) and upper[pick,old]<F(-1,10000)
            selected=pick if can_switch else old
            require(forecast["point_choice"]==pick and forecast["operational"]==selected and forecast["strict"]==(cap and worst<0) and forecast["gamma"]==(cap and worst<F(1,10000)))
            switches+=can_switch
            opt=min(menu,key=lambda k:(avg[k],k));oracle|=avg[old]-avg[opt]>F(1,10000)
            def prefix(n):
                return min(menu,key=lambda k:(sum(loss[c,j][k] for j in pilot[:n]),k)) if n else old
            exp=dict(point=pick,operational=selected,public=old,large_file=min(menu,key=lambda k:(-plan["weights"][k]["size"],k)),
                     native_full=opt,literal_same_bytes=prefix(ready["raw_rows_under_count_bytes"]),exact_same_bytes=prefix(len(ready["exact_positions"])),
                     literal_common_cap=prefix(1),old_block_pilot=min(menu,key=lambda k:(sum(map(F,r["pilot"]["per_position_kld"][k])),k)))
            exp.update({f"native_{n}":prefix(n) for n in (1,4,16,32)})
            if idx<3:exp["targeted_publisher"]=menu[0]
            else:exp.update({"always_"+k:k for k in menu})
            require(evaluation["policies"]==exp and evaluation["truth"]=={k:str(x) for k,x in avg.items()})
            for label,k in exp.items():
                regret=avg[k]-avg[opt];require(F(evaluation["excess"][label])==regret)
                excesses.setdefault(label,[]).append(regret)
            gains.append(avg[old]-avg[selected]);oner+=1
        oracles+=oracle;nets.append(mean(gains));require(nets[-1]==F(blocks[c]["net"]))
    ci,min_cover=intervals(370,16)
    require(list(ci[sum(g>0 for g in nets)])==report["paired"]["positive_fraction"]["integer_limits"])
    require(list(ci[oracles])==report["paired"]["oracle_reversals"]["integer_limits"])
    require(min_cover>=F(95,100) and switches==report["switches"] and covered==report["pair_interval_counts"].get("covered",0))
    for label,values in excesses.items():
        a=report["results"]["all"][label]
        require(a["n"]==len(values) and a["mean_excess"]==float(mean(values)) and a["correct"]==sum(v==0 for v in values))
    require(report["paired"]["mean"]==float(mean(nets)) and report["paired"]["median"]==float(median(nets)))
    result=dict(blocks=len(uniform),positions=len(loss),menu_decisions=oner,unordered_intervals=96,true_native_fields=len(raw)//8,
        candidate_array_manifests=len(r["candidates"]),covered=covered,certified_switches=switches,
        minimum_hypergeometric_coverage_all_371_parameters=float(min_cover),result_sha256=digest("results.json"))
    print(json.dumps(result,indent=2));return result

if __name__=="__main__":run()
