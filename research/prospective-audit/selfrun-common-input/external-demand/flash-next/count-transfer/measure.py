"""Compute exact moments and realized risks on each prespecified fixed candidate pair."""
from fractions import Fraction as F
import math
import sys

from transfer import (COUNT, D, EXTERNAL, HERE, LABELS, MASS_UNIT, N, Q, SAMPLE, V, counts,
                      kernel, levels, load, logits, nearest, np, oracle, records, row_samples, save, stream)
from evaluate import dot_counts, exact, ticks
from study import sum_samples

GAMMA = F(1,10000)
REPEATS = 128


def frac(r):
    return F(int(r["numerator"]),int(r["denominator"]))


def risk(g, estimate):
    return abs(g) if (g<0 and estimate>0) or (g>0 and estimate<=0) else F(0)


def bound(g,m,v):
    if g==0:
        probability=F(0)
    elif v==0:
        probability=F(bool(risk(g,m)))
    elif g*m>0:
        probability=v/(v+m*m)
    else:
        probability=F(1)
    return dict(wrong_choice_probability_upper=exact(probability),expected_excess_upper=exact(abs(g)*probability),
                upper_at_most_gamma=abs(g)*probability<=GAMMA,rmse_to_scalar=math.sqrt(v+(m-g)**2))


def summarize(g,m,v,values):
    errs=[x-g for x in values]
    regrets=[risk(g,x) for x in values]
    n=len(values)
    return dict(native=exact(g),expectation=exact(m),bias=exact(m-g),variance=exact(v),sd=math.sqrt(v),
                first_physical=exact(values[0]),draws=n,estimated_contrasts=[float(x) for x in values],
                mean_signed_error=float(sum(errs)/n),mean_absolute_error=float(sum(map(abs,errs))/n),
                max_absolute_error=float(max(map(abs,errs))),ties=sum(x==0 for x in values),
                strict_flips=sum(x*g<0 for x in values),mean_regret=float(sum(regrets)/n),
                regret_over_gamma=sum(x>GAMMA for x in regrets),**bound(g,m,v))


def single(key,row,zall,extract,normalizer,ks):
    ids,p,mass,base,res=levels(extract(row["raw"],V))
    ca,cb=(normalizer(zall[n]) for n in ("A","B"))
    za,zb=(zall[n] for n in ("A","B"))
    t=row["target"]
    assert all(float(np.float32(c-z[t]))==row["truth"][name]["nll"] for name,c,z in (("A",ca,za),("B",cb,zb)))
    g=F(row["truth"]["A"]["kld"])-F(row["truth"]["B"]["kld"])
    vals=np.r_[za[ids],zb[ids],np.float32(ca),np.float32(cb),za.min(),za.max(),zb.min(),zb.max()]
    nonzero=vals[vals!=0]
    shift=max(0,min(149,24-int(np.frexp(nonzero)[1].min()))) if len(nonzero) else 0
    ints=ticks(vals,shift)
    # Integer coefficients remain well inside the signed dtype on the registered arrays.
    if ints.dtype!=object and int(np.abs(ints).max()) >= 2**58:
        ints=ints.astype(object)
    dc,dd,alo,ahi,blo,bhi=map(int,ints[-6:])
    dc-=dd
    u=ints[len(ids):2*len(ids)]-ints[:len(ids)]
    eta=blo+bhi-alo-ahi
    centered=2*u-eta
    dot=sum(int(w)*int(z) for w,z in zip(p,u))
    second=sum(int(w)*int(z)**2 for w,z in zip(p,u))
    unit=MASS_UNIT<<shift
    m=F(mass*dc+dot,unit)
    count_var=F(sum(int(r)*(D-int(r))*int(v)**2 for r,v in zip(res,centered)),(D*Q*(1<<(shift+1)))**2)
    category_factor=F(mass*second-dot**2,unit**2)
    assert category_factor>=0
    count_const=Q*mass*(2*dc+eta)
    def count_losses(y):
        products=dot_counts(y.astype("i8"),centered)
        return [F(count_const+MASS_UNIT*int(j),2*unit*Q) for j in products]
    rg=stream(*key)
    rand=[]
    for _ in range(REPEATS//8):
        rand.extend(count_losses(counts(rg,base,res,8)))
    near=count_losses(nearest(base,res)[None,:])
    result={"count":(g,m,count_var,rand),"nearest":(g,near[0],F(0),near)}
    draws=row_samples(*key,p,mass,max(ks))
    for label,k in zip(LABELS[2:],ks):
        products=sum_samples(u,draws[:,:k]) if mass else [0]*REPEATS
        values=[F(mass*(k*dc+int(x)),unit*k) for x in products]
        result[label]=(g,m,category_factor/k,values)
    return result


def qwen():
    count=load(COUNT/"results.json")
    sampled=load(SAMPLE/"results.json")["results"]
    out={}
    for x in count["pairs"]:
        key="/".join(x["pair"])
        g,m,v=map(frac,[x["machine"],x["linear_expectation"],x["variance"]])
        def record(g,m,v,r):
            return dict(native=exact(g),expectation=exact(m),sd=math.sqrt(v),variance=exact(v),
                        draws=r["draws"],strict_flips=r["strict_flips"],ties=r["ties"],
                        regret_over_gamma=r["regret_over_gamma"],mean_absolute_error=r["mean_absolute_error"],
                        mean_regret=float(abs(g)*(r["strict_flips"]+(r["ties"] if g>0 else 0))/r["draws"]),
                        **bound(g,m,v))
        out[key]={"count":record(g,m,v,x)}
        near=frac(x["physical_nearest"]["contrast"])
        out[key]["nearest"]=summarize(g,near,F(0),[near])
        for label,cap in zip(LABELS[2:],[a["bytes"] for a in count["archives"]]):
            s,=[r for r in sampled if r["pair"]==x["pair"] and r["cap"]==cap]
            assert frac(s["truth"])==g and frac(s["expectation"])==m
            out[key][label]=record(g,m,frac(s["variance"]),dict(**s,draws=128))
    return out


def run():
    origin,valid,rows,old=records()
    arrays=logits(valid,rows)
    archives=load(HERE/"archives.json")
    assert archives["frame_sha256"]==origin
    ks=[archives["archives"][n]["k"] for n in LABELS[2:]]
    sys.path.insert(0,str(oracle.ROOT/"research/prospective-audit/native/orbits"))
    from check_cpp_writer import compiled_writer
    observed={}
    with kernel() as (extract,norm,meta),oracle.compiled_oracle() as scorer,compiled_writer(oracle.SOURCE,oracle.ZIG) as (writer,writer_meta):
        assert meta==archives["runtime"] and scorer.metadata["dll_sha256"]==old["oracle"]["dll_sha256"]
        for key,row in rows.items():
            z=arrays[key]
            assert writer(z["teacher"]).tobytes()==row["raw"]
            for who in ("A","B"):
                new=scorer.score(z[who],row["raw"],row["target"])
                assert all(float(new[k]).hex()==float(row["truth"][who][k]).hex() for k in oracle.NAMES)
            observed[key]=single(key,row,z,extract,norm,ks)
    scopes={}
    groups={"all":list(rows)}
    groups.update({rows[key]["case"]:[a for a in rows if a[0]==key[0]] for key in rows})
    for label,keys in groups.items():
        scope={}
        for method in LABELS:
            g,m,v,samples=zip(*(observed[key][method] for key in keys))
            n=len(keys)
            values=[sum(col)/n for col in zip(*samples)]
            scope[method]=summarize(sum(g)/n,sum(m)/n,sum(v)/n**2,values)
        scopes[label]=dict(rows=len(keys),methods=scope)
    result=dict(registration="7873e29",conditioning_clarification="742a47a",frame_sha256=origin,
                native_from_teacher_bit_exact_rows=N,original_native_fields_bit_exact=2*N*len(oracle.NAMES),
                published_candidate_labels=["turboderp EXL3","XeStrata"],archives=archives["archives"],
                exact_effective_archive_bytes=archives["exact_effective_archive_bytes"],scopes=scopes,
                qwen35_4b_reanalysis=qwen(),runtime=meta,writer_sha256=writer_meta["row_dll_sha256"])
    save(HERE/"results.json",result)
    for name,item in scopes["all"]["methods"].items():
        print(name,item["native"]["value"],item["sd"],item["strict_flips"],item["expected_excess_upper"]["value"],flush=True)


if __name__=="__main__":
    run()

