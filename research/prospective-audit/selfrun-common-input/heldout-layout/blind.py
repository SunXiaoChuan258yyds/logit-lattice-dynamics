"""Read sealed files and candidate logits only. Freeze both panels' menu choices."""
import argparse
import itertools
import math
import os
import sys
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np
from inputs import FAMILIES,HERE,REG,ROOT,STUDY,WORK,binding,read,save,sha
from acquire import RECIPES
MIX=STUDY/"census/mixed-record"
sys.path.insert(0,str(MIX))
from mixed_record import decode,feasible,point_weights,r
from qeval_bounds import physical,prepare_pair,read_records
spec=spec_from_file_location("bitmap",MIX/"bitmap/run.py")
bm=module_from_spec(spec)
spec.loader.exec_module(bm)
PAIRS=list(itertools.combinations(RECIPES,2))
MODES=("offset","avx2")
SCOPES={"python":range(12),"rfc":range(12,24)}


def rank(decisions,points):
    d={}
    for names in itertools.combinations(RECIPES,3):
        def eligible(pairs):
            upper={n:0. for n in names}
            for a,b in itertools.combinations(names,2):
                l,h=pairs[a+"/"+b]
                upper[a]=max(upper[a],h)
                upper[b]=max(upper[b],-l)
            return [n for n in sorted(names,key=lambda n:(upper[n],n)) if upper[n]<=r.GAMMA]
        d["/".join(names)]=dict(eligible={k:eligible(p) for k,p in decisions.items()},
                            picks={k:min(names,key=lambda n:(values[n],n)) for k,values in points.items()})
    return d


def point_sparse(args,runtime,cand_lp):
    torch,api=runtime
    ids,logs,tail=args
    head=api["CachedPosition"](torch.from_numpy(ids.astype("int64").copy()).unsqueeze(0),
            torch.from_numpy(logs.copy()).unsqueeze(0),torch.from_numpy(np.array([tail],dtype="float32")))
    return {a:float(api["topk_kl"](head,t)[0].item()) for a,t in cand_lp.items()}


def run(f,lock):
    def guard(event,args):
        if event=="open" and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(args[0]))
            if p.name.lower()=="teacher.npy" or p.name.lower().endswith("-reveal.json"):
                raise PermissionError("Blind reader attempted to access a prohibited input: "+str(p))
    sys.addaudithook(guard)
    binding(HERE/(f+"-packets.json"),lock)
    dest=WORK/f
    src=dest/"packets"
    rec=read(HERE/(f+"-packets.json"))
    obj=read(HERE/(f+"-objects.json"))
    v,rows,docs,rhash=r.identity(dest,f,fixture=True)
    assert rhash==rec["rows_sha256"] and v==FAMILIES[f][1] and obj["packet_lock"]==lock
    arrays,hashes=r.checked_arrays(dest,RECIPES,(24,v),rhash,"candidates-capture.json")
    assert all(sha(dest/(a+"-capture.json"))==obj["recipes"][a]["capture_sha256"] for a in RECIPES)
    runtime=r.qeval(r.QEV)
    out=[]
    byte_scope={}
    for i,(doc,idxs) in enumerate(docs.items()):
        files=rec["files"][doc]
        # The progressive reader fills the same backing buffer for both depths.
        native={str(b):(heads,codes.copy()) for b,heads,codes in r.native_rows(src,doc,2,v,rhash,files["native"])}
        pure={"id"+b:read_records(src/(doc+".q"+b),rows_sha=rhash,doc=doc,n=2,v=v,bits=int(b),receipt=files["topk"][b]) for b in ("4","8")}
        pure["bitmap"]= [x[0] for x in bm.read_doc(src/(doc+".pure"),"pure",doc,2,v,rhash,files["pure"])]
        mixed={"idmix":list(decode(src/(doc+".mix8"),doc,2,v,rhash,files["intmixed"])),
               "bitmapmix":[x[0] for x in bm.read_doc(src/(doc+".mixed"),"mixed",doc,2,v,rhash,files["mixed"])]}
        sizes=dict(native4=files["native"]["4"]["bytes"],native8=files["native"]["8"]["bytes"],
                   id4=files["topk"]["4"]["bytes"],id8=files["topk"]["8"]["bytes"],
                   bitmap=files["pure"]["bytes"],bitmapmix=files["mixed"]["bytes"],idmix=files["intmixed"]["bytes"])
        byte_scope[doc]=sizes
        for j,idx in enumerate(idxs):
            z={a:arrays[a][idx] for a in RECIPES}
            norms={a:r.certified_softmax(x)[2] for a,x in z.items()}
            lp={a:r.normalized(x.astype(float)) for a,x in z.items()}
            tlp={a:runtime[0].from_numpy(x.copy()).log_softmax(-1).unsqueeze(0) for a,x in z.items()}
            cert,point={},{}
            for bit,(hdr,codes) in native.items():
                k="native"+bit
                scale=float(hdr[j][0])
                cert[k]=r.PeakBox(scale,codes[j],int(bit))
                if cert[k].lo is None:
                    mass=np.full(v,1/v)
                else:
                    lo,hi=r.weight_table(scale,int(bit))
                    mass=lo[codes[j]]+hi[codes[j]]
                    mass/=mass.sum()
                point[k]={a:-float(np.dot(mass,logq)) for a,logq in lp.items()}
            for fmt,packet in pure.items():
                args=packet[j]
                point[fmt]=point_sparse(args,runtime,tlp)
                for m in MODES:
                    cert[fmt+"."+m]=physical(*args,v,m)
            for fmt,packet in mixed.items():
                args=packet[j]
                mass=point_weights(*args)
                assert abs(math.fsum(mass)-1.)<1e-12 and np.min(mass)>=0
                point[fmt]={a:-float(np.dot(mass,logq)) for a,logq in lp.items()}
                for m in MODES:
                    cert[fmt+"."+m]=feasible(*args,m)
            pairs={k:{} for k in cert}
            for a,b in PAIRS:
                contrast=prepare_pair(z[a],z[b],norms[a],norms[b])
                name=a+"/"+b
                for k,box in cert.items():
                    value=r.pair_from_parts(box,contrast.d,contrast.offset) if k.startswith("native") else box.pair(contrast)
                    assert value[0]<=value[1] and all(map(math.isfinite,value))
                    pairs[k][name]=value
            out.append(dict(row=idx,bounds=pairs,points=point))
        print(f,doc,"ok",flush=True)
    assert len(out)==24
    rowpath=dest/"blind-rows.json"
    save(rowpath,out)
    scopes={}
    for label,idxs in SCOPES.items():
        bounds={k:{key:r.intervals([out[i]["bounds"][k][key] for i in idxs]) for key in first}
                for k,first in out[0]["bounds"].items()}
        points={k:{a:r.mean([out[i]["points"][k][a] for i in idxs]) for a in RECIPES} for k in out[0]["points"]}
        ids=sorted({rows[i]["doc"] for i in idxs})
        scopes[label]=dict(rows=list(idxs),documents=ids,bounds=bounds,points=points,
                    decisions=rank(bounds,points),bytes={k:sum(byte_scope[d][k] for d in ids) for k in sizes})
    save(HERE/(f+"-forecast.json"),dict(family=f,registration=REG,packet_lock=lock,rows_sha256=rhash,
        per_row_sha256=sha(rowpath),candidates=hashes,objects_sha256=sha(HERE/(f+"-objects.json")),
        scopes=scopes))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("--lock",required=True)
    args=p.parse_args()
    run(args.family,args.lock)
