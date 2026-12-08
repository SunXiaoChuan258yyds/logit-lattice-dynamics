"""Recompute both single-file and local regrets from the signed binary64 row-score receipts (standard library)."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from math import atan,comb,cos,pi,sin,sqrt,tan
from pathlib import Path
from statistics import mean,median
import gzip
import json

HERE=Path(__file__).resolve().parent
A,B,C="oct-bartowski","unsloth","i1"
NAMES=(A,B,C);GAMMA=F(1,10000)
def read(f):return json.loads((HERE/f).read_bytes())
def sha(data):return sha256(data).hexdigest()

def student(df):
    """Invert the symmetric Student CDF by its cos^(df-1) integral after the tangent substitution."""
    def integral(x):
        n=df-1;r=x if n%2==0 else sin(x)
        for k in range(2 if n%2==0 else 3,n+1,2):r=(sin(x)*cos(x)**(k-1)+(k-1)*r)/k
        return r
    lo=0.;hi=pi/2
    target=.95*integral(hi)
    for _ in range(60):
        mid=(lo+hi)/2
        if integral(mid)<target:lo=mid
        else:hi=mid
    return sqrt(df)*tan((lo+hi)/2)

def hyper(N,n,x):
    den=comb(N,n);ok=[]
    for K in range(x,N-n+x+1):
        weights={k:comb(K,k)*comb(N-K,n-k) for k in range(max(0,K+n-N),min(K,n)+1)}
        if min(sum(v for k,v in weights.items() if k<=x),sum(v for k,v in weights.items() if k>=x))*40>=den:ok.append(K)
    return [min(ok),max(ok)]

def summary():
    sample=read("sample.json");source=read("source.json")
    old=sample["excluded"];pool=[i for i in range(386) if i not in old];words=iter(sample["actual_srs_words"])
    srs=[]
    for n in range(354,322,-1):
        v=next(words)
        while v>=65536-65536%n:v=next(words)
        srs.append(pool.pop(v%n))
    assert srs==sample["blocks"] and next(words,None) is None and len(set(srs))==32
    assert len(source["segments"])==256 and sum(x["bytes"] for x in source["segments"])==508567552
    receipts={};scores={};digests={};cost={}
    for name in NAMES:
        rec=read(name+".json");file=(HERE/rec["ledger"]).read_bytes();raw=gzip.decompress(file)
        assert sha(file)==rec["ledger_sha256"] and sha(raw)==rec["uncompressed_sha256"]
        assert rec["weight_oid"]==sample["candidates"][name]["sha256"] and rec["fields"][0]=="kld" and rec["dense_arrays_written"]==0
        chunks=json.loads(raw);assert [r["chunk"] for r in chunks]==srs
        for block in chunks:
            c=block["chunk"];rows=block["positions"]
            assert block["model_sha256"]==rec["weight_oid"] and block["independent_scalar_checks"]==12
            assert [r["position"] for r in rows]==sample["positions"][str(c)]
            assert all(len(r["fields"])==12 and len(bytes.fromhex(r["row_sha256"]))==32 for r in rows)
            scores[c,name]=mean(F(r["fields"][0]) for r in rows)
            digests[c,name]=sha(b"".join(bytes.fromhex(r["row_sha256"]) for r in rows))
        receipts[name]=rec["ledger_sha256"]
        cost[name]=dict(test_cpu=rec["tests_decode_cpu"],test_wall=rec["tests_decode_wall"],test_score_wall=rec["tests_scoring_wall"],
                        test_score_cpu=rec["tests_scoring_cpu"],old147_cpu=rec["old_pilot"]["forward_cpu"],old147_wall=rec["old_pilot"]["forward_wall"],
                        model_open_wall=rec["model_open_wall"],weight_hash_read_bytes=rec["weight_bytes"],
                        local_native_compressed_read_bytes=sum(b["native_encoded_read_bytes"] for b in chunks))
    blocks=[];ds=[];winners=Counter();avg_local={k:[] for k in NAMES}
    for c in srs:
        means={k:scores[c,k] for k in NAMES};delta=means[A]-means[B];ds.append(delta)
        best=min(NAMES,key=lambda k:(means[k],k));winners[best]+=1
        local={k:means[k]-means[best] for k in NAMES}
        for k in NAMES:avg_local[k].append(local[k])
        blocks.append(dict(chunk=c,means={k:str(v) for k,v in means.items()},contrast=str(delta),local_winner=best,
                           local_excess={k:str(v) for k,v in local.items()},vector_hash_streams={k:digests[c,k] for k in NAMES}))
    n=len(ds);N=354;d=mean(ds);q=student(n-1)
    assert abs(q-2.0395134463964077)<1e-11
    variance=sum((x-d)**2 for x in ds)/(n-1);se=sqrt(float(variance*(N-n)/(N*n)))
    ci=[float(d)-q*se,float(d)+q*se]
    means={k:mean(scores[c,k] for c in srs) for k in NAMES};best=min(NAMES,key=lambda k:(means[k],k))
    positive=sum(x>GAMMA for x in ds);limits=hyper(N,n,positive)
    points={"frozen_count":F(".00032131146"),"zero":F(0),"published_quantdiff":F("-.004961")}
    return dict(registration="d891ed1",signed_sample="ff6b8d7",scope="Three fixed October files, one file for all sampled blocks. Native binary64 KLD averaged exactly over positions then blocks.",
        fixed_choice=B,free_choice=A,position_truth="Native UCRT scalar b13032",native_ledger_sha256=receipts,blocks=blocks,
        overall=dict(candidate_means={k:str(v) for k,v in means.items()},single_best=best,
                     single_file_excess={k:str(means[k]-means[best]) for k in NAMES},mean_contrast=str(d),median_contrast=str(median(ds)),
                     panel="material improvement" if d>GAMMA else "material reversal" if d< -GAMMA else "within margin",
                     finite_population_se=se,df=n-1,t=q,approximate_95=ci,broad_positive=ci[0]>float(GAMMA),broad_negative=ci[1]<-float(GAMMA),
                     leave_one_out=[str((n*d-x)/(n-1)) for x in ds],material_benefit_blocks=positive,material_harm_blocks=sum(x< -GAMMA for x in ds),
                     exact_hypergeom_total_limits=limits,exact_hypergeom_fraction_limits=[v/N for v in limits],
                     local_winner_counts={k:winners[k] for k in NAMES},mean_local_regret={k:str(mean(v)) for k,v in avg_local.items()},
                     worst_local_regret={k:str(max(v)) for k,v in avg_local.items()},
                     locked_point_errors={k:dict(predicted=str(p),signed_error=str(p-d),absolute_error=str(abs(p-d))) for k,p in points.items()}),
        cost=cost,shared_source=dict(paid_bytes=source["successful_bytes"],observed_failed_bytes=source["observed_failed_bytes"],disk_bytes=source["compressed_bytes"],
                                   calls=source["successful_requests"],failures=source["failed_requests"],wall=source["acquisition_wall"],cpu=source["acquisition_cpu"]))

def main():
    out=summary();path=HERE/"results.json";raw=(json.dumps(out,indent=2,allow_nan=False)+"\n").encode()
    if path.exists():assert path.read_bytes()==raw
    else:path.write_bytes(raw)
    m=out["overall"];print(m["panel"],float(F(m["mean_contrast"])),m["approximate_95"],m["single_best"],m["local_winner_counts"])
if __name__=="__main__":main()
