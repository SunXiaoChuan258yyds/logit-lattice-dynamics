"""Issue categorical confidence intervals from one charged histogram per estimate and the candidate arrays."""
from fractions import Fraction as F
from functools import lru_cache
import argparse
import json
from pathlib import Path

from categorical_wire import HERE, SOURCES, augmented, files, unpack
from certificate import GAMMA, error_terms, guard, log_upper, sqrt_upper
from evaluate import candidate_arrays, exact, ticks
from reader import AuditedInputs, CROSS, FLASH, FLASH_NAMES, FLASH_RAW, PAIRS, RAW, kernel, load, np, sha

GRID=10**18


def ceil_grid(x):
    return F(-(-x.numerator*GRID//x.denominator),GRID)


def action(point,noise,machine):
    # Retain the point exactly. Round endpoint display outward on a 10^-18 lattice.
    lo=-ceil_grid(-point+noise+machine)
    hi=ceil_grid(point+noise+machine)
    eligible=[key for key,ok in (("A",hi<GAMMA),("B",lo>-GAMMA)) if ok]
    choice=("B" if point>0 else "A") if len(eligible)==2 else (eligible[0] if eligible else None)
    return dict(sampling_radius=exact(noise),lower=exact(lo),upper=exact(hi),
                strict_winner="A" if hi<0 else "B" if lo>0 else None,gamma_choice=choice)


def coefficients(za,zb,v,endpoint,m,normalizer):
    if any(z.shape!=(v,) or z.dtype!=np.dtype("<f4") or not np.isfinite(z).all() for z in (za,zb)):
        raise ValueError("Expected two complete finite FP32 candidate rows")
    ca,cb=normalizer(za),normalizer(zb)
    if not np.isfinite([ca,cb]).all():
        raise ValueError("Nonfinite normalizer")
    terms=[error_terms(endpoint,float(z.min()),float(z.max()),c,m,v) for z,c in ((za,ca),(zb,cb))]
    d=0
    for z in (za,zb):
        nonzero=z[z!=0]
        if len(nonzero):
            d=max(d,min(149,24-int(np.frexp(nonzero)[1].min())))
    u=ticks(zb,d)-ticks(za,d)
    unit=1<<d
    lo,hi=F(int(u.min()),unit),F(int(u.max()),unit)
    return u,unit,(hi+lo)/2,hi-lo,F(ca)-F(cb),sum(x for x,_ in terms),sum(y for _,y in terms)


def observed(row,coefs):
    _,mass,r,counts=row
    m=F(mass,1<<47)
    u,unit,center,width,delta_c,err,abs_sum=coefs
    if r==0:
        if m!=0:
            raise ValueError("Positive mass requires draws")
        return (F(0),)*5+(0,err,abs_sum)
    if sum(counts.values())!=r:
        raise ValueError("Draw count disagrees with histogram")
    s1=s2=0
    for token,k in counts.items():
        ui=int(u[token])
        s1+=k*ui
        s2+=k*ui**2
    s1=F(s1,unit)
    s2=F(s2,unit**2)
    scale=m/r
    point=m*delta_c+scale*s1
    hoeff=(m*width)**2/r
    sx=scale*(s1-r*center)
    sx2=scale**2*(s2-2*center*s1+r*center**2)
    return point,hoeff,sx,sx2,scale*width,r,err,abs_sum


@lru_cache(None)
def log_factor(multiplier,family):
    return log_upper(multiplier*family)


def intervals(rows, families=(1,64,128)):
    n=len(rows)
    point,hoeff,sx,sx2,_,total,errs,bounds=map(sum,zip(*rows))
    point/=n
    eps=(errs+guard(n+2)*bounds)/n
    scale=F(total,n)
    width=scale*max(row[4] for row in rows)
    var=scale**2*(sx2-sx**2/total)/(total-1) if total>1 else F(0)
    assert var>=0
    methods={}
    for family in families:
        h=sqrt_upper(hoeff*log_factor(40,family)/(2*n*n))
        if not width:
            e=F(0)
        elif total==1:
            # Deterministic full-width bound on the difference between one value and its mean.
            e=ceil_grid(width)
        else:
            log=log_factor(80,family)
            e=sqrt_upper(2*var*log/total)+ceil_grid(7*width*log/(3*(total-1)))
        methods[str(family)]={"hoeffding":action(point,h,eps),"empirical_bernstein":action(point,e,eps)}
    return dict(rows=n,draws=total,point=exact(point),machine_guard=exact(eps),range=float(width),
                observed_scaled_variance=float(var),hoeffding_coefficient=float(hoeff/n**2),intervals=methods)


def open_study(audit,source):
    v,n,_=SOURCES[source]
    msg={}
    notes={}
    for label in files(source):
        path=augmented(source,label)
        audit.allowed.add(path.resolve())
        data=path.read_bytes()
        old,end,origin,rows,rate,_=unpack(data,v,n)
        if label.isnumeric() and rate!=int(label):
            raise ValueError("Unexpected histogram rate")
        msg[label]=(rows,end,origin)
        notes[label]=dict(bytes=len(data),unaugmented_bytes=len(old),sha256=sha(data),unaugmented_sha256=sha(old),
                          rate_or_draws=rate,active_logprob_upper_hex=end.hex(),source_sha256=origin)
    return msg,notes


def score(msg,v,candidate,groups,normalizer):
    first=next(iter(msg.values()))
    rows,endpoint,origin=first
    if any((end,src)!=(endpoint,origin) or set(others)!=set(rows) for others,end,src in msg.values()):
        raise ValueError("Different source frames")
    computed={label:{} for label in msg}
    for key,(target,mass,_,_) in rows.items():
        za,zb=candidate(key)
        coefs=coefficients(za,zb,v,endpoint,F(mass,1<<47),normalizer)
        for label,(others,_,_) in msg.items():
            other=others[key]
            if other[:2]!=(target,mass):
                raise ValueError("Row mass or target mismatch")
            computed[label][key]=observed(other,coefs)
    return {name:{label:intervals([stored[k] for k in keys]) for label,stored in computed.items()}
            for name,keys in groups.items()}


def study():
    audit=AuditedInputs()
    audit.allowed.difference_update((HERE/(source+".qcert")).resolve() for source in SOURCES)
    audit.extensions.update({".mwc",".catcert"})
    requests={}
    archives={}
    with kernel() as (_,norm,meta):
        records,archives["qwen"]=open_study(audit,"qwen")
        v,_,_=SOURCES["qwen"]
        keys=list(next(iter(records.values()))[0])
        for a,b in PAIRS:
            arrays=[]
            for name in (a,b):
                index=load(CROSS/"forwards"/(name+".json"))
                folder=RAW/"candidate-rows"/name
                audit.allowed.update((folder/r["file"]).resolve() for r in index["arrays"])
                arrays.append(candidate_arrays(index,folder))
            def candidates(key):
                c,j=key
                return tuple(arr[c][0][arr[c][1][j]] for arr in arrays)
            requests["qwen/"+a+"-"+b]=score(records,v,candidates,{"all":keys},norm)["all"]
        records,archives["flash"]=open_study(audit,"flash")
        rows,_,origin=next(iter(records.values()))
        v,_,_=SOURCES["flash"]
        frame=load(FLASH/"frame.json")
        assert sha((FLASH/"frame.json").read_bytes())==origin
        mapping=(FLASH_RAW/"vocab.json").read_bytes()
        assert sha(mapping)==frame["vocab_sha256"]
        valid=np.asarray(json.loads(mapping)["valid_token_ids"])
        assert len(valid)==v
        flash={}
        for name in FLASH_NAMES:
            manifest=load(FLASH/(name+"-rows.json"))
            assert manifest["frame_sha256"]==origin
            for row in manifest["rows"]:
                case,j=row["case"],row["scored_index"]
                path=FLASH_RAW/"rows"/name/(case+"-"+str(j)+".bin")
                audit.allowed.add(path.resolve())
                blob=path.read_bytes()
                assert sha(blob)==row["payload_sha256"]
                z=np.frombuffer(blob,"<f4")[valid]
                assert sha(z.tobytes())==row["valid_sha256"]
                flash[int(case.split("_r")[1]),j,name]=z
        groups={"all":list(rows)}
        for case in frame["docs"]:
            groups[case]=[k for k in rows if k[0]==int(case.split("_r")[1])]
        scoped=score(records,v,lambda key:tuple(flash[key+(name,)] for name in FLASH_NAMES),groups,norm)
        requests.update({"flash/"+key:item for key,item in scoped.items()})
    assert len(requests)==14 and sum(map(len,requests.values()))==64 and audit.seen==audit.allowed
    return dict(registration="010d043",nominal_alpha=".05",family_sizes=[1,64,128],archives=archives,
                runtime=meta,requests=requests,read_input_paths=audit.record())


def native_pair(archive,manifest_a,folder_a,manifest_b,folder_b,normalizer):
    """Single-file fixed menu using regular complete-vocabulary candidate forward manifests."""
    _,end,origin,rows,_,v=unpack(archive.read_bytes())
    arrays=[candidate_arrays(load(index),folder) for index,folder in ((manifest_a,folder_a),(manifest_b,folder_b))]
    def candidates(key):
        chunk,j=key
        return tuple(arr[chunk][0][arr[chunk][1][j]] for arr in arrays)
    return score({"received":(rows,end,origin)},v,candidates,{"all":list(rows)},normalizer)["all"]["received"]


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native-pair",nargs=5,type=Path,
                     metavar=("ARCHIVE","A_MANIFEST","A_DIR","B_MANIFEST","B_DIR"))
    args=cli.parse_args()
    if args.native_pair:
        with kernel() as (_,norm,_):
            print(json.dumps(native_pair(*args.native_pair,norm),indent=2))
    else:
        result=study()
        (HERE/"categorical-intervals.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
        print("64 archive/request pairs,",len(result["read_input_paths"]),"charged or candidate-only inputs.")
