"""Independent finite vertices, second-moment grids and dense scale diagnostics."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from decimal import Decimal,localcontext
from basis import HERE,RAW,STUDY,WIT,arrays,np,read,save,source
from tail_moment import upper,paid_rows,encode
from trust import ConditionalTail
import math

def fixture():
    paid=np.array([0,1]);mask=np.array([False,False,True,True,True,True])
    ref=np.array([.25,.25,.0625,.1875,.15625,.09375])
    box=SimpleNamespace(lower=np.array([.25,.25,0.,0.,0.,0.]),upper=np.full(6,.25),minimum=1.,maximum=1.)
    row=dict(box=box,mask=mask,ids=paid,lp=np.log(ref[paid]).astype("<f4"))
    cases=0
    moment_checks=0
    for tail in [(-4,0,1,6),(1,1,1,1),(-9,-7,-8,-5),(2,-2,-2,2)]:
        d=np.array((3.,-4.,*tail),float)
        oracle=ConditionalTail(row,d,ref,ref,0.)
        for R in (0,math.log(2),math.log(4),3):
            with localcontext() as ctx:
                ctx.prec=70
                A=Decimal.from_float(float(R)).exp()
                for factors in product((Decimal(1),A),repeat=4):
                    ww=[Decimal.from_float(float(t))*s for t,s in zip(ref[mask],factors)]
                    true=Decimal(-1)/4+Decimal(1)/2*sum(x*y for x,y in zip(ww,tail))/sum(ww)
                    assert Decimal.from_float(oracle.upper(R))>=true
                    cases+=1
        for word in (.065,.085,.125):
            bound=F(upper(row,np.float32(word),d))
            for vals in product(range(5),repeat=4):
                if sum(vals)!=8 or sum(x*x for x in vals)>F(float(np.float32(word)))*256:continue
                e=-F(1,4)+sum(F(x*y,16) for x,y in zip(vals,tail))
                assert bound>=e
                moment_checks+=1
    return dict(tilt_vertices=cases,moment_lattice_cases=moment_checks)

def measured():
    m,t,ids=arrays();h,z=source();h=h[12:].astype(float);z=z[12:]
    g=read(RAW/"verified.json")
    norms={}
    # Solve the row Gram equations directly; this calculation does not use the fitted SVD factors.
    for w,rec in g.items():
        diff=np.load(RAW/(w+"-winner.npy")).astype(float)-z
        gram=h@h.T
        from_gram=float(np.sqrt(np.sum(np.linalg.solve(gram,diff)*diff)))
        assert abs(from_gram-rec["selected"]["norm"])<1e-7
        norms[w]=from_gram
    arc=read(RAW/"trust.json")
    measured=read(RAW/"scale.json")
    moment=read(RAW/"moment.json")
    bare=read(WIT/"verified.json")["menus"]
    for w,rec in g.items():
        assert all(f["identical"] for f in rec["files"][6:])
        assert all(rec["certified_kl"][x["winner"]][1]+1e-4 < min(rec["certified_kl"][n][0] for n in k.split("/") if n!=x["winner"]) for k,x in rec["menus"].items())
    for w,s in arc["menus"].items():
        assert all(max(arc["directed"][pair]["swaps"].values())<0 for pair in s["pairs"])
    assert norms["ddd-dug"]<measured["common-Q4_0"]["frobenius"]<norms["ugd-udg"]
    assert [sum(bool(t["eligible"]) for t in moment["modes"][mode]["decisions"].values()) for mode in ("offset","avx2")]==[0,1]
    from market_score import certified_softmax
    native_mom=[]
    for i,paid in enumerate(ids):
        mask=np.ones(len(z[i]),bool);mask[paid]=False
        p,err,_=certified_softmax(z[i])
        # All observed exponents lie above the clipping threshold.
        assert z[i].max()-z[i].min()<512
        true_upper=np.nextafter(np.sum((p[mask]*(1+2*err))**2)*(1+2**-34),np.inf)
        assert true_upper <= moment["words"][i]
        native_mom.append(float(true_upper))
    # Second full-data certificate: explicit sorted-prefix fractional extrema for
    # approximate weights, then evaluate the signed dual residual with math.fsum
    # and independent source/partition enclosures. Check both critical contrasts.
    rows=paid_rows("avx2")
    from qeval_bounds import prepare_pair
    checked={}
    for a,b,radius in (("ddd","dug",2.5197),("ugd","udg",3.1783)):
        with localcontext() as ctx:
            ctx.prec=72
            A=math.nextafter(float(Decimal.from_float(radius).exp()),math.inf)
        values=[]
        for i,row in enumerate(rows):
            x=m[a][i];y=m[b][i]
            c=prepare_pair(x,y,certified_softmax(x)[2],certified_softmax(y)[2])
            vals=c.d[row["mask"]]
            mid,rel,_=certified_softmax(z[i])
            weights=mid[row["mask"]]
            ix=np.argsort(-vals)
            sw,sd=math.fsum(weights),math.fsum(weights*vals)
            s=np.r_[0,np.cumsum(weights[ix])];d=np.r_[0,np.cumsum((weights*vals)[ix])]
            trial=float(np.max((sd+(A-1)*d)/(sw+(A-1)*s)))
            slopes=vals-trial
            factors=np.where(slopes>=0,A,1.)
            numerator=math.fsum(factors*weights*slopes)
            scale=max(1.,abs(trial),float(np.max(np.abs(vals))))
            cushion=scale*A*sw*(4*rel+2**-40)
            mu=math.nextafter(trial+max(0.,numerator+cushion)/(sw*(1-2*rel-2**-40)),math.inf)
            box=row["box"];ids=row["ids"];dhead=c.d[ids]-mu
            hh=math.fsum(np.where(dhead>=0,box.upper[ids],box.lower[ids])*dhead)
            hh+=scale*box.box_maximum*2**-39
            values.append(mu+hh/(box.minimum if hh>=0 else box.maximum)+c.offset[1]+scale*2**-38)
        mean=math.fsum(values)/len(values)+1e-12
        assert mean<0
        checked[a+"/"+b]=dict(radius=radius,upper=mean)
    return dict(separate_fit_norms=norms,independent_moment_uppers=native_mom,independent_directed_upper=checked)

if __name__=="__main__":
    result=dict(fixture=fixture(),data=measured())
    save(RAW/"check.json",result)
    print(result["fixture"],result["data"]["separate_fit_norms"])
