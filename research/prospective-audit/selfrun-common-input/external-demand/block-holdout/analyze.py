"""Finite-population analysis of the registered menus, using only signed compact receipts (stdlib)."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from math import comb
from statistics import mean,median
import gzip
import struct

from plan import HERE,NAMES,MENUS,read,freeze,file_hash

GAMMA=F(1,10000)

def hypergeom(N,n,k):
    """Invert both exact 0.025 tails, retaining equality. Parameter is an integer total."""
    denom=comb(N,n)
    keep=[]
    for K in range(k,N-n+k+1):
        lo=max(0,n+K-N);hi=min(n,K)
        weights={j:comb(K,j)*comb(N-K,n-j) for j in range(lo,hi+1)}
        assert sum(weights.values())==denom
        if sum(v for j,v in weights.items() if j<=k)*40>=denom and sum(v for j,v in weights.items() if j>=k)*40>=denom:
            keep.append(K)
    assert keep==list(range(keep[0],keep[-1]+1))
    return dict(successes=k,total=N,sample=n,integer_limits=[keep[0],keep[-1]],fraction_limits=[keep[0]/N,keep[-1]/N])

def scores():
    rev=read(HERE/"reveal.json");blob=gzip.decompress((HERE/"native-fields.f64.gz").read_bytes())
    assert file_hash(HERE/"native-fields.f64.gz")==rev["gzip_sha256"]
    assert sha256(blob).hexdigest()==rev["uncompressed_sha256"] and len(blob)==len(rev["rows"])*len(NAMES)*96
    assert rev["fields"][0]=="kld" and tuple(rev["candidates"])==NAMES
    return {(c,j):{name:F(struct.unpack_from("<d",blob,(k*len(NAMES)+idx)*96)[0]) for idx,name in enumerate(NAMES)}
            for k,(c,j,_) in enumerate(rev["rows"])}

def tally():
    plan=read(HERE/"draw.json");signed=read(HERE/"predictions.json");rev=read(HERE/"reveal.json")
    assert file_hash(HERE/"predictions.json")==rev["prediction_sha256"]
    public=read(HERE/"public-panel.json")["choices"];sealed=read(HERE/"sealed.json")["blocks"]
    assert len(signed["blocks"])==16 and signed["family"]==96
    truth=scores()
    allmenus=[];blocks=[];pair_status=Counter();costs=Counter()
    for c in plan["blocks"]:
        js=plan["frames"][str(c)]["positions"];order=plan["frames"][str(c)]["pilot"]
        receipt=sealed[str(c)];predictions=signed["blocks"][str(c)]
        assert set(js)==set(order) and receipt["exact_positions"]==order[:len(receipt["exact_positions"])]
        def means(subset,menu):
            return {name:mean(truth[c,j][name] for j in subset) for name in menu}
        def choose(vals):
            return min(vals,key=lambda k:(vals[k],k))
        def prefix_choice(js,menu,pub):
            return choose(means(js,menu)) if js else pub
        blockout=[];oracle_reversal=False;point_errors=[]
        for i,menu in enumerate(MENUS):
            card=public[i];pred=predictions[str(i)];loss=means(js,menu);opt=choose(loss)
            point=pred["point_choice"];op=pred["operational"];minimum=loss[opt]
            oracle_reversal|=loss[card]-minimum>GAMMA
            differences={}
            for key,p in pred["pairs"].items():
                a,b=key.split("/");actual=loss[a]-loss[b]
                estimate,lo,hi=map(F,(p["point"],p["lo"],p["hi"]))
                event=lo<=actual<=hi
                pair_status["covered" if event else "missed"]+=1
                point_errors.append(abs(estimate-actual))
                differences[key]=dict(truth=float(actual),estimate=float(estimate),interval=[float(lo),float(hi)],covered=event)
            policies=dict(public=card,operational=op,point=point,large_file=min(menu,key=lambda k:(-plan["weights"][k]["size"],k)),
                          old_block_pilot=rev["pilot"]["choices"][i],exact_same_bytes=prefix_choice(receipt["exact_positions"],menu,card),
                          literal_same_bytes=prefix_choice(order[:receipt["raw_rows_under_count_bytes"]],menu,card),
                          literal_common_cap=prefix_choice(order[:1],menu,card),native_full=opt)
            policies.update({f"native_{n}":prefix_choice(order[:n],menu,card) for n in (1,4,16,32)})
            if i<3:policies["targeted_publisher"]=menu[0]
            else:policies.update({"always_"+k:k for k in menu})
            excess={label:loss[k]-minimum for label,k in policies.items()}
            allmenus.append((i,excess))
            blockout.append(dict(menu=i,truth={k:str(v) for k,v in loss.items()},optimum=opt,
                policies=policies,excess={k:str(v) for k,v in excess.items()},public_to_operational=str(loss[card]-loss[op]),
                strict=pred["strict"],gamma=pred["gamma"],decision=pred["decision"],pairs=differences))
        improvement=mean(F(x["public_to_operational"]) for x in blockout)
        for key in ("writer_source_bytes","bytes","exact_bytes","exact_examined_source_bytes"):
            costs[key]+=receipt[key]
        blocks.append(dict(chunk=c,menus=blockout,net=str(improvement),oracle_reversal=oracle_reversal,
                           mean_absolute_point_error=float(mean(point_errors)),exact_prefix=len(receipt["exact_positions"]),
                           literal_prefix=receipt["raw_rows_under_count_bytes"]))
    paired=[F(b["net"]) for b in blocks]
    n=len(blocks);counts=Counter((x>0)-(x<0) for x in paired);k=counts[1]+counts[-1]
    sign_p=min(F(1),F(2*sum(comb(k,i) for i in range(min(counts[1],counts[-1])+1)),2**k)) if k else F(1)
    def group(indices):
        dic=defaultdict(list)
        for i,es in allmenus:
            if i in indices:
                for label,val in es.items():dic[label].append(val)
        return {lab:dict(n=len(xs),correct=sum(x==0 for x in xs),mean_excess=float(mean(xs)),worst_excess=float(max(xs))) for lab,xs in dic.items()}
    options=[m for b in blocks for m in b["menus"]]
    d99=dict(public_improvements=counts[1],public_worsenings=counts[-1],ties=counts[0],mean=float(mean(paired)),median=float(median(paired)),
          positive_fraction=hypergeom(370,16,counts[1]),oracle_reversals=hypergeom(370,16,sum(b["oracle_reversal"] for b in blocks)),
          leave_one_out_means=[float(mean(paired[:i]+paired[i+1:])) for i in range(n)],descriptive_iid_fair_sign_two_sided=float(sign_p))
    return dict(registration="d263a65",blocks=blocks,paired=d99,
                switches=sum(m["decision"]=="switch" for m in options),withheld=sum(m["decision"]=="withheld" for m in options),
                strict=sum(m["strict"] for m in options),gamma=sum(m["gamma"] for m in options),
                improving_switches=sum(m["decision"]=="switch" and F(m["public_to_operational"])>0 for m in options),
                pair_interval_counts=dict(pair_status),physical_bytes=dict(costs),
                results={label:group(indices) for label,indices in dict(all=range(4),april=range(3),october=[3],april1=[0],april2=[1],april3=[2]).items()})

if __name__=="__main__":
    out=tally();freeze(HERE/"results.json",out)
    print(out["paired"]);print(out["pair_interval_counts"],out["switches"],out["strict"],out["gamma"])
