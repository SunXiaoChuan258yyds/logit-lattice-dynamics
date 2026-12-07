"""Write a candidate-independent total-weight sidecar, or read two full-word cache rows for a paired bound."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
NATIVE=HERE.parents[1]
sys.path[:0]=[str(NATIVE),str(NATIVE/"max_condition")]
from peak_support import PeakBox, candidate_parts
from native_intervals import exp_hat,pair_sum
from panel_io import WIRE,digest,lower_mean

MAGIC=b"TMASSv1\0"
HEADER=struct.Struct("<8sII32s")
GAMMA=.0001


def require(ok,message):
    if not ok:
        raise ValueError(message)


def outward(x,direction):
    return math.nextafter(float(x),math.inf if direction else -math.inf)


def round_f32(x,up):
    rounded=np.float32(x)
    if (up and float(rounded)<x) or (not up and float(rounded)>x):
        rounded=np.nextafter(rounded,np.float32(math.inf if up else -math.inf))
    return rounded


def certified_mass(z):
    """An outer interval for sum exp(z-floor-16), computed without platform exp or log."""
    require(z.dtype.str=="<f4" and 1<=len(z)<=2**24 and np.isfinite(z).all() and np.max(np.abs(z))<=4096,
            "Sidecar writer domain: finite FP32, |z_i|<=4096, V<=2^24")
    b=max(z.min(),np.float32(z.max()-np.float32(16)))
    x=z.astype(np.float64)-float(b)-16.
    near=x>=-64
    require(near.any() and x.max()<=64,"Unsupported exponent range")
    vals=np.zeros(len(z),dtype=np.float64)
    vals[near]=exp_hat(x[near])
    total=pair_sum(vals)
    left=outward(total*(1-2**-36),False)
    right=outward(total*(1+2**-36)+int((~near).sum())*2**-92,True)
    return round_f32(left,False),round_f32(right,True),int((~near).sum())


def packet(path):
    data=path.read_bytes()
    require(len(data)>=WIRE.size,"Missing native row header")
    magic,n,v,meta=WIRE.unpack_from(data)
    require(magic==b"R16A" and n>=1 and 2<=v<=2**24 and len(data)==WIRE.size+n*(8+2*(v+v%2)),
            "Invalid full-word packet length or metadata")
    raw=np.frombuffer(data,dtype="<u2",offset=WIRE.size).reshape(n,4+v+v%2)
    return data,n,v,meta.hex(),raw


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes((json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n").encode())


def write_sidecar(args):
    wall,cpu=time.perf_counter(),time.process_time()
    physical,n,v,k,raw=packet(args.packet)
    h=hashlib.sha256(physical).digest()
    manifest=json.loads(args.manifest.read_bytes())
    enrolled=[c for c in manifest["cells"].values() if c["native_sha256"]==h.hex()]
    require(len(enrolled)==1 and manifest["meta_sha256"]==k and manifest["teacher_sha256"]==digest(args.teacher),
            "Teacher/node correspondence differs from the original capture receipt")
    z=np.load(args.teacher,mmap_mode="r",allow_pickle=False)
    ids=enrolled[0]["absolute_rows"]
    require(z.dtype.str=="<f4" and z.shape[1]==v and len(ids)==n and len(set(ids))==n,"Unaligned teacher")
    masses=np.empty((n,2),dtype="<f4")
    tails=0
    for i,j in enumerate(ids):
        row=z[j]
        peak=row.max()
        floor=max(row.min(),np.float32(peak-np.float32(16)))
        expected=np.float32(np.float32(peak-floor)/np.float32(65535))
        require(expected==raw[i,:4].view("<f4")[0],"Teacher scale differs from native row")
        lo,hi,far=certified_mass(row)
        masses[i]=[lo,hi]
        tails+=far
    out=HEADER.pack(MAGIC,n,v,h)+masses.tobytes()
    args.sidecar.parent.mkdir(parents=True,exist_ok=True)
    if args.sidecar.exists() and args.sidecar.read_bytes()!=out:
        raise ValueError("A different sidecar exists")
    args.sidecar.write_bytes(out)
    return {"stage":"supplemental teacher-side write after dense reveal","native_sha256":h.hex(),
            "teacher_sha256":manifest["teacher_sha256"],"sidecar_sha256":hashlib.sha256(out).hexdigest(),
            "rows":n,"vocab":v,"header_bytes":HEADER.size,"endpoint_bytes":masses.nbytes,"file_bytes":len(out),
            "discarded_exponents_below_minus64":tails,"cpu_seconds":time.process_time()-cpu,
            "wall_seconds":time.perf_counter()-wall}


def header_radius(exp_error,log_error,v):
    """Conservative absolute error in log total mass under the two stated libm contracts."""
    require(0<=exp_error<=.01 and 0<=log_error<=.01 and v<=2**24,"Unsupported error contract")
    # Float32 subtraction near [-64,0], uniform relative exp error, total far tail,
    # and the C++ left-to-right binary64 summation. -log(1-delta) <= delta/(1-delta).
    e=exp_error
    rel=(e+2**-18)/(1-2**-18)+v*2**-79
    seq=v*2**-53/(1-v*2**-53)
    delta=rel+seq+rel*seq
    return outward((delta/(1-delta)+log_error+2**-20+2**-18+2**-18)*(1+2**-45)+2**-52,True)


def header_mass(header,radius):
    h=float(header)
    require(math.isfinite(h) and abs(h)<=64 and abs(-16-h)+radius<64,"Unsupported stored lower header")
    x=np.asarray([-16-h-radius,-16-h+radius])
    vals=exp_hat(x)*np.array([1-2**-43,1+2**-43])
    return outward(vals[0],False),outward(vals[1],True)


class MassSupport:
    """Three dual prices enclose the exact box-and-total fractional LP."""
    def __init__(self,d,lo,hi,order):
        self.d,self.lo,self.hi=d,lo,hi
        self.ordered=d[order]
        cap=(hi-lo)[order]
        self.m0=pair_sum(lo)
        self.hmass=outward(pair_sum(hi)*(1+2**-43),True)
        self.lmass=outward(self.m0*(1-2**-43),False)
        self.breaks=self.m0+np.cumsum(cap)
        initial=pair_sum(d*lo)
        values=initial+np.cumsum(cap*self.ordered)
        hits=np.flatnonzero(values>=self.ordered*self.breaks)
        # The first marginal that cannot improve the running average is excluded.
        j=int(hits[0]) if len(hits) else len(d)
        self.root=float(values[j-1]/self.breaks[j-1] if j else initial/self.m0)
        self.norm=max(abs(float(d.min())),abs(float(d.max())))
        self.stored={}

    def residual(self,k):
        if k not in self.stored:
            slopes=self.d-k
            h=pair_sum(np.where(slopes>=0,self.hi,self.lo)*slopes)
            err=2**-40*(self.norm+abs(k)+1)*self.hmass
            self.stored[k]=outward(h+err,True)
        return self.stored[k]

    def upper(self,mass):
        L,U=max(self.lmass,mass[0]),min(self.hmass,mass[1])
        if L>U:
            return None  # Empty anchor branch.
        prices=[self.root]
        for x in (L,U):
            j=min(int(np.searchsorted(self.breaks,x)),len(self.d)-1)
            prices.append(float(self.ordered[j]))
        bounds=[]
        for k in prices:
            residual=self.residual(k)
            bounds.append(outward(k+outward(residual/(L if residual>=0 else U),True),True))
        return min(float(self.ordered[0]),*bounds)


def bounds(row,logits_a,logits_b,masses):
    s=float(row[:4].view("<f4")[0])
    return bounds_from_codes(s,row[4:4+len(logits_a)],16,logits_a,logits_b,masses)


def bounds_from_codes(scale,codes,bits,logits_a,logits_b,masses):
    box=PeakBox(scale,codes,bits)
    require(box.lo is not None,"Unadmitted scale")
    d,of=candidate_parts(logits_a,logits_b)
    order=np.argsort(d,kind="stable")
    answers={name:[] for name in masses}
    for anchor,floor in zip(box.eligible,box.anchor):
        lo=box.lo.copy()
        lo[anchor]=floor
        plus=MassSupport(d,lo,box.hi,order[::-1])
        minus=MassSupport(-d,lo,box.hi,order)
        for name,mass in masses.items():
            high=plus.upper(mass)
            low=minus.upper(mass)
            if high is not None and low is not None:
                answers[name].append([outward(of[0]-low,False),outward(of[1]+high,True)])
    out={}
    for name,intervals in answers.items():
        require(intervals,"No feasible branch for mass source "+name)
        out[name]=[min(i[0] for i in intervals),max(i[1] for i in intervals)]
    return out,int(len(box.eligible))


def read_query(args):
    wall,cpu=time.perf_counter(),time.process_time()
    data,n,v,k,raw=packet(args.packet)
    signature=hashlib.sha256(data).digest()
    expected=None
    if args.meta is not None:
        meta=json.loads(args.meta.read_bytes())
        require(digest(args.meta)==k and len(meta["rows"])==n and meta["valid"]==v and
                all(a in meta["names"] for a in (args.left,args.right)),"Candidate metadata mismatch")
        documents=[r["id"] for r in meta["rows"]]
        contract={"mode":"legacy-meta","sha256":digest(args.meta)}
    else:
        path=args.descriptor or HERE/"fullword-inputs.json"
        desc=json.loads(path.read_bytes())
        require(set(desc)=={"rows","vocab","paid_packet_sha256","paid_header_tag","ordered_article_ids",
                            "candidate_sha256"},"Unexpected descriptor fields")
        ids=desc["ordered_article_ids"]
        require(isinstance(ids,list) and len(set(ids))==len(ids) and all(isinstance(x,str) for x in ids),
                "Invalid article order")
        documents=[doc for doc in ids for _ in range(4)]
        expected=desc["candidate_sha256"]
        require(desc["paid_packet_sha256"]==signature.hex() and desc["paid_header_tag"]==k and
                desc["vocab"]==v and len(documents)==desc["rows"]==n and
                set(expected)=={args.left,args.right},"Paid packet or candidate mismatch")
        contract={"mode":"paid-words-and-common-inputs","sha256":digest(path)}
    arrays={}
    candidate_hashes={}
    for name in (args.left,args.right):
        require(name.isascii() and name.replace("-","").replace("_","").isalnum() and name!="teacher","Candidate ID")
        path=args.candidates/(name+".npy")
        arr=np.load(path,mmap_mode="r",allow_pickle=False)
        require(arr.dtype.str=="<f4" and arr.shape==(n,v),"Candidate shape mismatch")
        arrays[name]=arr
        candidate_hashes[name]=digest(path)
    require(expected is None or expected==candidate_hashes,"Candidate hash differs from descriptor")
    supplemental=None
    side_info={}
    if args.sidecar:
        physical=args.sidecar.read_bytes()
        require(HEADER.unpack_from(physical)==(MAGIC,n,v,signature) and len(physical)==HEADER.size+8*n,
                "Mass sidecar is not bound to this full-word packet")
        supplemental=np.frombuffer(physical,dtype="<f4",offset=HEADER.size).reshape(n,2)
        require(np.isfinite(supplemental).all() and np.all(supplemental[:,0]>0) and
                np.all(supplemental[:,0]<=supplemental[:,1]),"Invalid outward mass endpoints")
        side_info={"sidecar_sha256":hashlib.sha256(physical).hexdigest(),"supplemental_bytes":len(physical)}
    require(supplemental is not None or args.error,"Supply a sidecar or a pair of error contracts")
    records=[]
    radii={e:header_radius(*e,v) for e in (args.error or [])}
    for i in range(n):
        hdr=float(raw[i,:4].view("<f4")[1])
        masses={f"header_exp_{e:g}_log_{l:g}":header_mass(hdr,rad) for (e,l),rad in radii.items()}
        if supplemental is not None:
            masses["supplemental"]=list(map(float,supplemental[i]))
        interval,anchors=bounds(raw[i],arrays[args.left][i],arrays[args.right][i],masses)
        records.append({"row":i,"scored_document":documents[i],"anchor_count":anchors,
                        "mass_intervals":masses,"pair_bounds":interval})
    means={name:[lower_mean([r["pair_bounds"][name][j] for r in records],j==1) for j in (0,1)]
           for name in records[0]["pair_bounds"]}
    return {"stage":"reader","orientation":[args.left,args.right],"gamma":GAMMA,"rows":n,"vocab":v,
            "native_sha256":signature.hex(),"native_read_bytes":len(data),**side_info,
            "teacher_packet_bytes":len(data)+side_info.get("supplemental_bytes",0),
            "candidate_sha256":candidate_hashes,"meta_sha256":k,"input_contract":contract,"header_log_mass_radii":{
                f"header_exp_{e:g}_log_{l:g}":r for (e,l),r in radii.items()},"rows_observed":records,
            "mean_signed_pair_bounds":means,
            "certified_actions":{m:[action for action,risk in ((args.left,hi),(args.right,-lo)) if risk<=GAMMA]
                                 for m,(lo,hi) in means.items()},
            "wall_seconds":time.perf_counter()-wall,"cpu_seconds":time.process_time()-cpu}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="op",required=True)
    w=sub.add_parser("write")
    r=sub.add_parser("read")
    for parser,fields in [(w,("teacher","manifest","packet","sidecar","receipt")),
                          (r,("candidates","packet","receipt"))]:
        for field in fields:
            parser.add_argument("--"+field,type=Path,required=True)
    inputs=r.add_mutually_exclusive_group()
    inputs.add_argument("--descriptor",type=Path,help="Public two-candidate descriptor; default: fullword-inputs.json")
    inputs.add_argument("--meta",type=Path,help="Legacy capture metadata input for historical command lines")
    r.add_argument("--sidecar",type=Path)
    r.add_argument("--error",type=float,nargs=2,action="append",metavar=("EXP_REL","LOG_ABS"))
    r.add_argument("--left",default="rom")
    r.add_argument("--right",default="static")
    args=ap.parse_args()
    if args.op=="write":
        report=write_sidecar(args)
    else:
        args.error=list(map(tuple,args.error or []))
        report=read_query(args)
    save(args.receipt,report)
    print(report.get("mean_signed_pair_bounds",{"sidecar_bytes":report.get("file_bytes")}),flush=True)
