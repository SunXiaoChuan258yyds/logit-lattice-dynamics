"""One candidate-blind FP32 word and a purely packet-based directed upper bound."""
from basis import RAW,STUDY,WIT,WORK,bm,np,read,verifier
from qeval_bounds import physical
from verified_storage import pair_sum
import math

up=lambda a:np.nextafter(a,np.inf)
dn=lambda a:np.nextafter(a,-np.inf)

def sum_up(x):
    # A depth-16 binary64 reduction plus an absolute subnormal allowance.
    a=np.asarray(x,float)
    return float(up(pair_sum(a)+up(2.**-42*pair_sum(np.abs(a))+np.finfo(float).tiny)))

def encode(z, paid):
    """Certified upper rounding of the true omitted probability second moment (4 bytes)."""
    _,hi,_,_=verifier.probabilities(z.astype(float),verifier.weight_table())
    mask=np.ones(len(z),bool);mask[paid]=False
    bound=sum_up(up(hi[mask]**2))
    f=np.float32(bound)
    if float(f)<bound:f=np.nextafter(f,np.float32(np.inf))
    return f

def paid_rows(mode):
    meta=read(WIT.parent/"lfm350-packets.json")
    rows=[]
    for i in range(6):
        doc=f"doc{i+7:02d}"
        records=bm.read_doc(WORK/"packets"/(doc+".pure"),"pure",doc,2,65536,meta["rows_sha256"],meta["files"][doc]["pure"])
        for (ids,lp,tail),_,_ in records:
            box=physical(ids,lp,tail,65536,mode)
            mask=np.ones(65536,bool);mask[ids]=False
            rows.append(dict(ids=ids,lp=lp,mask=mask,box=box))
    return rows

def head(row,d,a):
    b=row["box"]; ids=row["ids"]
    slope=up(d[ids]-a)
    num=sum_up(up(slope*np.where(slope>=0,b.upper[ids],b.lower[ids])))
    den=b.minimum if num>=0 else b.maximum
    return float(up(a+up(num/den)))

def price(x,mass,moment,cap):
    # Prices can be inexact. The final upper bound is checked independently at the chosen prices.
    v=np.sort(x)
    n=len(v)
    first=np.r_[0.,np.cumsum(v)]
    second=np.r_[0.,np.cumsum(v*v)]
    def at(beta):
        l,h=v[0]-2*beta*cap,v[-1]
        for _ in range(36):
            a=(l+h)*.5
            i,j=np.searchsorted(v,[a,a+2*beta*cap])
            p=(first[j]-first[i]-(j-i)*a)/(2*beta)+(n-j)*cap
            if p>mass:l=a
            else:h=a
        a=(l+h)*.5
        i,j=np.searchsorted(v,[a,a+2*beta*cap])
        q=(second[j]-second[i]-2*a*(first[j]-first[i])+(j-i)*a*a)/(4*beta*beta)+(n-j)*cap**2
        return a,q
    l,h=-10.,30.
    for _ in range(36):
        t=(l+h)*.5
        a,q=at(2.**t)
        if q>moment:l=t
        else:h=t
    beta=2**((l+h)*.5)
    return at(beta)[0],beta

def upper(row,word,d):
    """Input is a public row, its candidate-blind four-byte word and a future contrast."""
    b=row["box"]; ids=row["ids"]; mask=row["mask"]
    cap=float(up(b.upper[mask].max()/b.minimum))
    # A rough tail-mass estimate selects dual prices only.
    guess=float(np.clip(1-np.exp(row["lp"].astype(float)).sum(),1e-10,cap*mask.sum()))
    a,beta=price(d[mask],guess,float(word),cap)
    x=np.maximum(0.,up(d[mask]-a))
    cutoff=float(up(up(2*beta)*cap))
    interior=up(up(x*x)/(4*beta))
    saturated=up(up(cap*x)-dn(dn(beta*cap)*cap))
    phi=np.where(x>=cutoff,saturated,interior)
    return float(up(up(head(row,d,a)+up(beta*float(word)))+sum_up(phi)))
