"""Aggregate exact categorical draws as integers, serialize using the original QCOUNT01 packet codecs, and score."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import groupby
from pathlib import Path
import math
import struct
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from sampler import BUDGETS,CROSS,MASS_UNIT,REPEATS,WEIGHTS,V,kernel,levels,load,np,save,source
from evaluate import candidates,exact,ticks
from writer import HEADER,frame,packet

RATES=(310400,155200,77600)
GAMMA=F(1,10000)


def alias(ticks):
    n=len(ticks)
    mass=sum(map(int,ticks))
    scaled=[n*int(x) for x in ticks]
    small=[i for i,x in enumerate(scaled) if x<mass]
    large=[i for i,x in enumerate(scaled) if x>=mass]
    cut=[mass]*n
    other=list(range(n))
    while small and large:
        a=small.pop(); b=large.pop()
        cut[a],other[a]=scaled[a],b
        scaled[b]-=mass-scaled[a]
        (small if scaled[b]<mass else large).append(b)
    assert all(scaled[i]==mass for i in small+large)
    check=[0]*n
    for i,(threshold,alt) in enumerate(zip(cut,other)):
        check[i]+=threshold
        check[alt]+=mass-threshold
    assert check==[n*int(x) for x in ticks]
    return np.array(cut,dtype=np.uint64),np.array(other,dtype=np.uint32)


def rates(mass):
    return {q:max(1,round(F(q*mass,MASS_UNIT))) if mass else 0 for q in RATES}


def sample(c,pos,rep,cut,other,mass,size):
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261210,c,pos,rep])))
    n=len(cut)
    counts=np.zeros(n,dtype=np.int64)
    previous=0
    for q in reversed(RATES):
        at=size[q]
        if at>previous:
            column=rng.integers(0,n,size=at-previous,dtype=np.uint32)
            coin=rng.integers(0,mass,size=at-previous,dtype=np.uint64)
            counts+=np.bincount(np.where(coin<cut[column],column,other[column]),minlength=n)
        assert int(counts.sum())==at
        yield q,counts
        previous=at


def menu_summary(draws,truth):
    error=[x-truth for x in draws]
    wrong=sum((x>0)!=(truth>0) for x in draws)
    return dict(mean_absolute_error=float(sum(map(abs,error))/len(error)),
        mean_signed_error=float(sum(error)/len(error)),strict_flips=sum(v*truth<0 for v in draws),
        ties=sum(v==0 for v in draws),regret_over_gamma=wrong if abs(truth)>GAMMA else 0,
        first=exact(draws[0]),limits=[float(sorted(draws)[i]) for i in (3,124)],draws=list(map(float,draws)))


def run():
    registered=load(CROSS/"ranges.json")
    pairs=[tuple(x) for x in load(CROSS/"objects.json")["pairs"]]
    baseline=load(WEIGHTS/"results.json")
    names=[n for pair in pairs for n in pair]
    obj=candidates(names)
    counts_archive=load(WEIGHTS/"archives.json")
    buffers={q:[bytearray(HEADER.pack(b"QCOUNT01",2,q,16)) for _ in range(REPEATS)] for q in RATES}
    chunks={}; variances={}; truth={}; expected={}; sample_counts=[]; first_losses={}
    start=time.monotonic()
    with kernel() as (weights,norm,env):
        assert env==counts_archive["runtime"]
        for chunk,group in groupby(source(),key=lambda r:r[0]):
            rows=list(group)
            h=frame(chunk,[r[1] for r in rows],[r[2] for r in rows],registered["native_hub_sha256"],V)
            for files in buffers.values():
                for buf in files:buf.extend(h)
            for c,pos,target,raw,active in rows:
                ids,w,mass,_,_=levels(weights(raw,V))
                assert len(ids)==active and c==chunk
                cut,alt=alias(w)
                size=rates(mass)
                sample_counts.append(dict(chunk=c,position=pos,target=target,mass_ticks=mass,draw_counts=size))
                data={}
                for n in names:
                    arrays,scores,_=obj[n]
                    aa,ii=arrays[c]
                    z=aa[ii[pos]]
                    C=norm(z)
                    actual=scores[c,pos]
                    assert actual["target"]==target and float(np.float32(C-z[target]))==actual["nll"]
                    data[n]=(z[ids],C,F(actual["kld"]))
                coeff={}
                for pair in pairs:
                    a,b=pair
                    za,ca,ta=data[a];zb,cb,tb=data[b]
                    components=np.r_[za,zb,np.float32(ca),np.float32(cb)]
                    nonzero=components[components!=0]
                    shift=max(0,min(149,24-int(np.frexp(nonzero)[1].min()))) if len(nonzero) else 0
                    d=ticks(zb,shift)-ticks(za,shift)
                    dc=int(ticks([ca],shift)[0])-int(ticks([cb],shift)[0])
                    unit=MASS_UNIT<<shift
                    weighted=sum(int(p)*int(x) for p,x in zip(w,d))
                    weighted_sq=sum(int(p)*int(x)**2 for p,x in zip(w,d))
                    truth[pair]=truth.get(pair,F(0))+ta-tb
                    expected[pair]=expected.get(pair,F(0))+F(mass*dc+weighted,unit)
                    for q,r in size.items():
                        variances[q,pair]=variances.get((q,pair),F(0))+(F(mass*weighted_sq-weighted**2,unit**2*r) if r else 0)
                        chunks.setdefault((q,pair,c),[F(0)]*REPEATS)
                    if size[RATES[0]]*int(np.max(np.abs(d),initial=0))>=2**62:
                        d=d.astype(object)
                    coeff[pair]=dc,d,unit
                for rep in range(REPEATS):
                    for q,counts in sample(c,pos,rep,cut,alt,mass,size):
                        native_packet=packet(mass,ids,counts)
                        original_length,=struct.unpack_from("<I",native_packet)
                        assert original_length==len(native_packet)-4
                        buf=buffers[q][rep]
                        buf.extend(struct.pack("<II",original_length+4,size[q]))
                        buf.extend(native_packet[4:])
                        r=size[q]
                        for pair,(dc,d,unit) in coeff.items():
                            mid=int(np.dot(counts,d))
                            loss=F(mass*(r*dc+mid),unit*r) if r else F(0)
                            chunks[q,pair,c][rep]+=loss
                        if rep==0:
                            positive=np.flatnonzero(counts)
                            for n in names:
                                z,C,_=data[n]
                                dot=sum(F(float(z[i]))*int(counts[i]) for i in positive)
                                L=F(mass,MASS_UNIT)*(F(C)-dot/r) if r else F(0)
                                first_losses[q,n]=first_losses.get((q,n),F(0))+L
            print("encoded chunk",c,"elapsed",round(time.monotonic()-start,1),flush=True)
    byq={}
    for q in RATES:
        identities=[];lengths=[]
        for rep,buf in enumerate(buffers[q]):
            buf.extend(sha256(buf).digest())
            identities.append(sha256(buf).hexdigest())
            lengths.append(len(buf))
            if rep==0:
                path=HERE/f"first-{q}.mwc"
                if path.exists() and path.read_bytes()!=buf:raise ValueError("Existing archive differs")
                path.write_bytes(buf)
        byq[q]=dict(archive_first=f"first-{q}.mwc",wire_sha256=identities,wire_bytes=lengths,menus=[],
                    first_physical_losses={n:exact(first_losses[q,n]/64) for n in names})
    fallback=counts_archive["archives"][1]
    nearest=(WEIGHTS/fallback["file"]).read_bytes()
    assert len(nearest)==fallback["bytes"] and sha256(nearest).hexdigest()==fallback["sha256"]
    menu_draws={}
    for q in RATES:
        for idx,pair in enumerate(pairs):
            refs=baseline["pairs"][idx]
            T=truth[pair]/64
            assert exact(T)==refs["machine"] and exact(expected[pair]/64)==refs["linear_expectation"]
            per_chunk={str(c):[x/4 for x in chunks[q,pair,c]] for c in registered["chunks"]}
            draws=[sum(x[r] for x in per_chunk.values())/16 for r in range(REPEATS)]
            assert draws[0]==(first_losses[q,pair[0]]-first_losses[q,pair[1]])/64
            menu_draws[q,pair]=draws
            var=variances[q,pair]/64**2
            byq[q]["menus"].append(dict(pair=pair,native=exact(T),linear=refs["linear_expectation"],variance=exact(var),sd=math.sqrt(var),
                chunk_draws={c:list(map(float,x)) for c,x in per_chunk.items()},**menu_summary(draws,T)))
    capped={}
    for cap in BUDGETS:
        selections=[next((q for q in RATES if byq[q]["wire_bytes"][rep]<=cap),0) for rep in range(REPEATS)]
        sizes=[byq[q]["wire_bytes"][rep] if q else len(nearest) for rep,q in enumerate(selections)]
        hashes=[byq[q]["wire_sha256"][rep] if q else fallback["sha256"] for rep,q in enumerate(selections)]
        assert max(sizes)<=cap
        menus=[]
        for idx,pair in enumerate(pairs):
            v=baseline["pairs"][idx]["physical_nearest"]["contrast"]
            terminal=F(int(v["numerator"]),int(v["denominator"]))
            selected=[menu_draws[q,pair][rep] if q else terminal for rep,q in enumerate(selections)]
            menus.append(dict(pair=pair,**menu_summary(selected,truth[pair]/64)))
        capped[cap]=dict(selection=selections,wire_sha256=hashes,wire_bytes=sizes,menus=menus)
    save(HERE/"results.json",dict(registration="ed038708cd270b7e69fd0fa80a29b268436193bc",seed=20261210,repeats=128,
         numpy=np.__version__,rows=sample_counts,runtime=env,fixed=byq,capped=capped))
    for cap,m in capped.items():
        print(cap,{q:m["selection"].count(q) for q in (*RATES,0)},[(x["mean_absolute_error"],x["strict_flips"]) for x in m["menus"]])


if __name__=="__main__":
    run()
