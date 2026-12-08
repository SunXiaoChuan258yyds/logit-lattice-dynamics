"""Apply the archived scalar producer's total-mass enclosure to three paid records."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import struct
import sys
import time

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
STUDY=HERE.parents[1]
MIX=HERE.parent/"mixed-record"
NORMAL=STUDY.parent/"native/fullword/normalizer"
sys.path[:0]=[str(MIX),str(NORMAL),str(HERE.parent/"qeval-certificate")]
from mixed_record import decode, feasible, r, tables
from qeval_bounds import prepare_pair
from normalizer import MassSupport, header_mass, header_radius, outward
from compare import menu_inventory

spec=importlib.util.spec_from_file_location("bitmap_format",MIX/"bitmap/run.py")
bitmap=importlib.util.module_from_spec(spec)
spec.loader.exec_module(bitmap)
MODES=("offset","avx2")
SEAL="8d26b67ff960944eac63d709c112f81221eaf6c6"
ABLATION="9d697685a6dc48bc3ce5cf019c142a81735a1abf"
CONTRACT={"ucrtbase_sha256":"dedb7611e1abc1ff3852dcac3d4c93a048d729e25b061973b9969f22698f14ca",
          "row_dll_sha256":"c98a335ab34b589bcfe23b4f3fc69e8d53bbf97f2ce6846577a6128057d792b1",
          "upstream_source_sha256":"393eebf0974352aa5906aaef5051d1350090492b9102c60c1ce75b1aec65bd24",
          "compiler_mode":"source-compiled scalar b13032 writer, Windows UCRT expf and log"}


def intersect(a,b):
    result=[max(a[0],b[0]),min(a[1],b[1])]
    if result[0]>result[1]:
        raise ArithmeticError("Incompatible interval observations")
    return result


class HeaderBox:
    def __init__(self,kind,scale,h,codes,head,producer,use_header):
        self.kind=kind
        self.fallback={}
        bits=8 if kind=="native" else 4
        v=len(codes)
        self.base=r.PeakBox(scale,codes,bits)
        if kind!="native":
            self.fallback={m:feasible(scale,codes,*head,m) for m in MODES}
        radius=header_radius(6e-6,1e-7,v)
        self.reason=("producer fingerprint" if not producer else "unadmitted native scale" if self.base.lo is None
                     else "unadmitted second header" if use_header and not (math.isfinite(h) and abs(h)<=64 and abs(-16-h)+radius<64)
                     else None)
        self.trace={"scale":scale,"second_header":h,"reason":self.reason}
        if self.reason:
            return
        low,high=self.base.lo,self.base.hi
        _,bins,floor=tables(scale,bits)
        peak=float(bins[-1])
        mass=header_mass(h,radius) if use_header else [0.,outward(v*peak,True)]
        if kind=="native":
            self.masses={"native":mass}
        else:
            relative=self.fallback["offset"]
            assert np.array_equal(relative.lower,self.fallback["avx2"].lower)
            assert np.array_equal(relative.upper,self.fallback["avx2"].upper)
            low=np.maximum(low,np.nextafter(relative.lower*floor,0.))
            high=np.minimum(high,np.nextafter(relative.upper*peak,np.inf))
            self.masses={m:intersect(mass,[outward(floor*box.minimum,False),outward(peak*box.maximum,True)])
                         for m,box in self.fallback.items()}
        if np.any(low>high):
            raise ArithmeticError("Empty coordinate box")
        anchors=[i for i in self.base.eligible if high[i]>=floor]
        if not anchors:
            raise ArithmeticError("No compatible maximum")
        self.high=high
        self.branches=[]
        for i in anchors:
            branch=low.copy()
            branch[i]=max(branch[i],floor)
            self.branches.append(branch)
        self.trace.update(header_mass=list(mass) if use_header else None,used_mass=self.masses,peak_band=[floor,peak],
                          native_peak_candidates=len(self.base.eligible),surviving_peaks=len(anchors))

    def pair(self,contrast):
        if self.reason:
            if self.kind=="native":
                return {"native":r.pair_from_parts(self.base,contrast.d,contrast.offset)}
            return {m:self.fallback[m].pair(contrast) for m in MODES}
        over=defaultdict(list)
        for lower in self.branches:
            plus=MassSupport(contrast.d,lower,self.high,contrast.order[::-1])
            minus=MassSupport(-contrast.d,lower,self.high,contrast.order)
            for mode,mass in self.masses.items():
                top=plus.upper(mass)
                bottom=minus.upper(mass)
                if (top is None)!=(bottom is None):
                    raise ArithmeticError("Inconsistent branch feasibility")
                if top is not None:
                    over[mode].append([outward(contrast.offset[0]-bottom,False),outward(contrast.offset[1]+top,True)])
        if set(over)!=set(self.masses):
            raise ArithmeticError("No feasible maximum branch")
        return {m:[min(x[0] for x in boxes),max(x[1] for x in boxes)] for m,boxes in over.items()}


def mixed_rows(path,kind,doc,n,v,rowhash,receipt):
    raw=path.read_bytes()
    if kind=="indexed":
        rows=list(decode(path,doc,n,v,rowhash,receipt))
        stride=8+v//2+12*(v//24)
    else:
        rows=[x[0] for x in bitmap.read_doc(path,"mixed",doc,n,v,rowhash,receipt)]
        stride=bitmap.shape(v,"mixed")[2]
    assert len(raw)==r.WIRE.size+n*stride and hashlib.sha256(raw).hexdigest()==receipt["sha256"]
    for j,(scale,codes,ids,lp) in enumerate(rows):
        s,h=struct.unpack_from("<ff",raw,r.WIRE.size+j*stride)
        assert s==scale
        yield s,h,codes,(ids,lp)


def inputs(work,panel,family):
    census=panel=="census"
    root=work/family if census else work/"natural"/panel/family
    d=work/"census"/family if census else root
    forecasts=STUDY/"census/records" if census else STUDY/"natural/records"/panel
    original=r.read(forecasts/(family+"-forecast.json"))
    packetfile=STUDY/"records"/family/"packets.json" if census else forecasts/(family+"-packets.json")
    assert r.digest(packetfile)==original["packets_sha256"]
    packets=r.read(packetfile)
    indexed=r.read(MIX/"records"/(panel+"-"+family+".json"))
    bm=r.read(MIX/"bitmap"/(panel+"-"+family+".json"))
    v,rows,docs,rhash=r.identity(root,family)
    assert rhash==packets["rows_sha256"]==original["rows_sha256"]==indexed["rows_sha256"]==bm["rows_sha256"]
    assert original["candidate_sha256"]==indexed["candidates"]==bm["candidates"]
    assert indexed["protocol"]=="af7cf9da76faad30cf3b56a602ba085827177dbb" and bm["seal"]==bitmap.SEAL
    assert packets["qeval_sha256"]==r.digest(r.QEV)
    candidates={}
    for name,h in original["candidate_sha256"].items():
        path=d/(name+".npy")
        assert r.digest(path)==h
        candidates[name]=np.load(path,mmap_mode="r",allow_pickle=False)
        assert candidates[name].dtype.str=="<f4" and candidates[name].shape==(len(rows),v)
    return root,original,packets,indexed,bm,v,docs,rhash,candidates


def run(work,panel,family,out,use_header=True):
    wall,cpu=time.perf_counter(),time.process_time()
    root,original,packets,indexed,bm,v,docs,rhash,candidates=inputs(work,panel,family)
    valid=all(packets["writer"].get(k)==val for k,val in CONTRACT.items())
    menus=menu_inventory(panel,original)
    pairs=sorted({tuple(sorted(p)) for m in menus.values() for p in itertools.combinations(m,2)})
    entries={}
    for doc,ix in docs.items():
        native=list(r.native_rows(root/"packets",doc,len(ix),v,rhash,packets["docs"][doc]["native"]))[-1]
        assert native[0]==8
        rawrows={"native":[(float(h[0]),float(h[1]),c,None) for h,c in zip(native[1],native[2],strict=True)]}
        idxdir=work/"mixed-record"/(panel+"-"+family)
        bmdir=work/"bitmap-control"/panel/family
        receipts={"native":packets["docs"][doc]["native"]["8"],"indexed":indexed["packets"][doc],"bitmap":bm["packets"][doc]["mixed"]}
        rawrows["indexed"]=list(mixed_rows(idxdir/(doc+".mix8"),"indexed",doc,len(ix),v,rhash,receipts["indexed"]))
        rawrows["bitmap"]=list(mixed_rows(bmdir/(doc+".mixed"),"bitmap",doc,len(ix),v,rhash,receipts["bitmap"]))
        assert all(rec["bytes"]<=receipts["native"]["bytes"] for rec in receipts.values())
        entry={"receipts":receipts,"rows":[]}
        for j,i in enumerate(ix):
            # These cross-record equalities audit a transcode. Each box uses only its own decoded fields.
            for kind in ("indexed","bitmap"):
                assert struct.pack("<ff",*rawrows[kind][j][:2])==struct.pack("<ff",*rawrows["native"][j][:2])
                assert np.array_equal(rawrows[kind][j][2],rawrows["native"][j][2]>>4)
            boxes={k:HeaderBox(k,*x[j],valid,use_header) for k,x in rawrows.items()}
            z={a:arr[i] for a,arr in candidates.items()}
            parts={a:r.certified_softmax(x)[2] for a,x in z.items()}
            values=defaultdict(dict)
            for a,b in pairs:
                key=a+"/"+b
                c=prepare_pair(z[a],z[b],parts[a],parts[b])
                for k,box in boxes.items():
                    for mode,interval in box.pair(c).items():
                        values["native" if k=="native" else k+"_"+mode][key]=interval
            entry["rows"].append({"index":i,"trace":{k:b.trace for k,b in boxes.items()},"bounds":dict(values)})
        entries[doc]=entry
        print(panel,family,doc,round(time.perf_counter()-wall,2),flush=True)
    obj={"protocol":SEAL,"panel":panel,"family":family,"rows_sha256":rhash,"candidates":original["candidate_sha256"],
         "producer":{k:packets["writer"].get(k) for k in CONTRACT},"producer_admitted":valid,
         "log_mass_radius":header_radius(6e-6,1e-7,v),"vocab":v,"documents":entries,
         "seconds":{"wall":time.perf_counter()-wall,"cpu":time.process_time()-cpu}}
    if not use_header:
        obj["ablation"]=ABLATION
    out.parent.mkdir(parents=True,exist_ok=True)
    raw=gzip.compress(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode(),mtime=0)
    with out.open("xb") as f:
        f.write(raw)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("panel",choices=("census","panel1","panel2"))
    p.add_argument("family",choices=("smol135","qwen05"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--without-mass-header",action="store_true")
    a=p.parse_args()
    run(a.work,a.panel,a.family,a.out,not a.without_mass_header)
