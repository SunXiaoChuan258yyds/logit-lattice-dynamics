"""Re-emit physical b13032/qeval bitmap documents for a preregistered set of teacher permutations."""
import argparse
from collections import defaultdict
import ctypes
import gzip
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
MIX=HERE.parent
STUDY=MIX.parents[1]
sys.path.insert(0,str(MIX))
from mixed_record import r,tables
from market_score import opened_bounds

spec=importlib.util.spec_from_file_location("physical_bitmap",MIX/"bitmap/run.py")
bitmap=importlib.util.module_from_spec(spec)
spec.loader.exec_module(bitmap)
FORMATS=("pure","mixed")
SEAL="37b312917d42c8aab5a0bd1699276b3498e89142"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def weights_and_order(original,info,seed):
    rank=np.empty(len(original),dtype=np.int64)
    rank[np.random.Generator(np.random.PCG64(seed)).permutation(len(original))]=np.arange(len(original))
    proxy=np.exp(original.astype(float)-float(original.max()))
    pure,mixed=info["pure"],info["mixed"]
    in_pure=np.zeros(len(original),dtype=bool)
    in_mixed=in_pure.copy()
    in_pure[pure[1]]=True
    in_mixed[mixed[1]]=True
    known=np.full(len(original),np.nan)
    known[pure[1]]=pure[2]
    return proxy,rank,in_pure,in_mixed,known


def proposals(z,info,seed,direction):
    proxy,rank,in_pure,in_mixed,known=weights_and_order(z,info,seed)
    scale,codes,_,_=info["mixed"][0]
    lower,upper,_=tables(scale,4)
    admitted=(in_pure & ~in_mixed) if direction=="A" else (~in_pure & ~in_mixed)
    ids=np.flatnonzero(admitted)
    possible=[]
    aliases=defaultdict(list)
    for mod in (1,8,32,256):
        groups=defaultdict(list)
        for i in ids:
            groups[(int(i%mod),int(codes[i]) if direction=="A" else 0)].append(int(i))
        pairs=[]
        for vals in groups.values():
            order=sorted(vals,key=lambda i:(-float(z[i]),int(rank[i])))
            for hi,lo in zip(order[:len(order)//2],reversed(order),strict=False):
                if not z[hi]>z[lo]:
                    continue
                if direction=="A":
                    if not known[hi]>known[lo]:
                        continue
                elif not (codes[hi]>codes[lo] and lower[codes[hi]]>upper[codes[lo]]):
                    continue
                pairs.append((hi,lo))
        pairs.sort(key=lambda p:(-(proxy[p[0]]-proxy[p[1]]),p[0],p[1]))
        requests=[("single-"+str(j+1),pairs[j:j+1]) for j in range(min(8,len(pairs)))]
        sizes=sorted({min(len(pairs),4096),*(2**k for k in range(13) if 2**k<=len(pairs))}-{0})
        requests.extend(("prefix-"+str(n),pairs[:n]) for n in sizes)
        for label,group in requests:
            group=tuple(sorted(group))
            if group not in aliases:
                possible.append(group)
            aliases[group].append([mod,label])
    return [(g,aliases[g]) for g in possible]


def native_fields(words,v):
    return (4,np.stack([w[:4].view("<f4") for w in words]),np.stack([(w[4:4+v]>>12).astype("u1") for w in words]))


def reemit(tmp,z,words,rhash,runtime):
    n,v=z.shape
    fields=native_fields(words,v)
    data={}
    for fmt in FORMATS:
        p=tmp/(fmt+".bin")
        rec,_=bitmap.write_doc(p,fmt,"doc01",range(n),v,rhash,z,fields,runtime)
        data[fmt]=p.read_bytes()
        assert rec["sha256"]==sha(data[fmt])
        p.unlink()
    return data


def gap(z0,z1,hi,lo):
    pos=np.zeros(len(z0),dtype=np.float32)
    pos[hi]=.25
    pos[lo]=-.25
    neg=-pos
    parts0=r.certified_softmax(neg)[2]
    parts1=r.certified_softmax(pos)[2]
    minus,plus=neg.astype(float),pos.astype(float)
    return [list(opened_bounds(r.certified_softmax(z),minus,plus,parts0,parts1)) for z in (z0,z1)]


def envelope(original,exchanged):
    lower=min(original[0],-exchanged[1])
    assert lower>0
    # Probabilities were permuted: true gaps have identical magnitudes.
    def floor(x):
        return math.nextafter(x,0.)
    return {str(n):{"signed_mass_violation_lower":floor(2*lower/n),
                    "directed_TV_distance_lower":floor(lower/n),"deterministic_regret_gap_lower":floor(lower/n),
                    "lottery_regret_gap_lower":floor(lower/(2*n))} for n in (1,2,24)}


def family_job(family,work,tmp,emit,provenance,runtime,output):
    wall,cpu=time.perf_counter(),time.process_time()
    seed=20261208+int(family=="qwen05")
    root=work/family
    bm_dir=work/"bitmap-control/census"/family
    meta=r.read(MIX/"bitmap"/("census-"+family+".json"))
    native_meta=r.read(STUDY/"records"/family/"packets.json")
    for k in ("row_dll_sha256","unchanged_core_sha256","ucrtbase_sha256","upstream_source_sha256","compiler_mode"):
        assert provenance[k]==native_meta["writer"][k]
    v,_,docs,rhash=r.identity(root,family)
    assert rhash==meta["rows_sha256"]==native_meta["rows_sha256"] and meta["seal"]==bitmap.SEAL
    assert r.digest(root/"teacher.npy")==meta["teacher_sha256"]==native_meta["teacher_sha256"]
    assert r.digest(r.QEV)==native_meta["qeval_sha256"]
    teacher=np.load(root/"teacher.npy",mmap_mode="r",allow_pickle=False)
    base=np.array(teacher[:2],dtype="<f4")
    assert base.shape==(2,v) and np.isfinite(base).all()
    digests={fmt:[] for fmt in FORMATS}
    for doc in docs:
        for fmt in FORMATS:
            rec=meta["packets"][doc][fmt]
            p=bm_dir/(doc+"."+fmt)
            assert r.digest(p)==rec["sha256"] and p.stat().st_size==rec["bytes"]
            digests[fmt].append(rec["sha256"])
    words=[emit(x) for x in base]
    level=next(r.native_rows(root/"packets","doc01",2,v,rhash,native_meta["docs"]["doc01"]["native"]))
    fields=native_fields(words,v)
    assert np.array_equal(level[1].view("u4"),fields[1].view("u4")) and np.array_equal(level[2],fields[2])
    expected={fmt:(bm_dir/("doc01."+fmt)).read_bytes() for fmt in FORMATS}
    assert reemit(tmp,base,words,rhash,runtime)==expected
    info={fmt:bitmap.read_doc(bm_dir/("doc01."+fmt),fmt,"doc01",2,v,rhash,meta["packets"]["doc01"][fmt])[0] for fmt in FORMATS}
    crt=ctypes.CDLL("ucrtbase.dll")
    assert crt._controlfp(0,0)==0x8001f and crt.fegetround()==0
    result={"family":family,"seed":seed,"protocol":SEAL,"doc":"doc01","position":0,"rowhash":rhash,
            "teacher_npy_sha256":meta["teacher_sha256"],"original_row_fp32_sha256":sha(base[0].tobytes()),
            "qeval_source_sha256":native_meta["qeval_sha256"],"writer":{k:provenance[k] for k in
            ("row_dll_sha256","ucrtbase_sha256","upstream_source_sha256","zig_version","compiler_mode")},
            "environment":{"torch":runtime[0].__version__,"numpy":np.__version__,"torch_threads":runtime[0].get_num_threads(),
                           "cpu_capability":runtime[0].backends.cpu.get_cpu_capability(),"fe_round":crt.fegetround()},
            "all_document_hashes":digests,"doc01_receipts":meta["packets"]["doc01"],"cases":{}}
    for direction,kept in (("A","mixed"),("B","pure")):
        proposals_for_row=proposals(base[0],info,seed,direction)
        case={"protected":kept,"attempts":[],"best":{}}
        result["cases"][direction]=case
        for trial,(group,alternates) in enumerate(proposals_for_row):
            coords=np.asarray(group,dtype="<i4")
            hi,lo=coords.T
            assert len(set(itertools.chain.from_iterable(group)))==2*len(group)
            alternative=base.copy()
            alternative[0,hi]=base[0,lo]
            alternative[0,lo]=base[0,hi]
            changed=reemit(tmp,alternative,[emit(alternative[0]),words[1]],rhash,runtime)
            equal={fmt:changed[fmt]==expected[fmt] for fmt in FORMATS}
            receipt={"trial":trial,"proposals":alternates,"pairs":len(group),"coordinate_sha256":sha(coords.tobytes()),
                     "alternative_row_sha256":sha(alternative[0].tobytes()),"byte_equal":equal,
                     "doc01_sha256":{fmt:sha(changed[fmt]) for fmt in FORMATS}}
            if equal[kept]:
                original,swapped=gap(base[0],alternative[0],hi,lo)
                receipt.update(original_KL_minus_plus=original,exchanged_KL_minus_plus=swapped)
                if original[0]>0 and swapped[1]<0:
                    receipt["lower_bounds"]=envelope(original,swapped)
                    assert not equal["mixed" if kept=="pure" else "pure"]
                    for subset in (("single","all") if len(group)==1 else ("all",)):
                        incumbent=case["best"].get(subset)
                        if incumbent is None or receipt["lower_bounds"]["1"]["signed_mass_violation_lower"]>incumbent["lower_bounds"]["1"]["signed_mass_violation_lower"]:
                            case["best"][subset]={**receipt,"coordinates":coords.tolist()}
            case["attempts"].append(receipt)
        case["successes"]=sum("lower_bounds" in x for x in case["attempts"])
        case["complete_proposals_before_deduplication"]=sum(len(x["proposals"]) for x in case["attempts"])
        print(family,direction,len(case["attempts"]),case["successes"],flush=True)
    result["seconds"]={"cpu":time.process_time()-cpu,"wall":time.perf_counter()-wall}
    raw=gzip.compress(json.dumps(result,separators=(",",":"),sort_keys=True,allow_nan=False).encode(),mtime=0)
    with (output/(family+".json.gz")).open("xb") as stream:
        stream.write(raw)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--zig",type=Path,default=r.ZIG)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    runtime=r.qeval(r.QEV)
    runtime[0].set_num_interop_threads(1)
    with r.compiled_writer(r.WRITER,args.zig.resolve()) as (emit,provenance), tempfile.TemporaryDirectory(prefix="bitmap-physical-") as tmp:
        for family in ("smol135","qwen05"):
            family_job(family,args.work,Path(tmp),emit,provenance,runtime,args.out)
