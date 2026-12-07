"""Build a real binary32 alternative that reproduces the complete purchased Qwen 12-bit prefix."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from prefix12 import visible
from normalizer import HERE,WIRE,candidate_parts,digest,lower_mean,require,save
sys.path.insert(0,str(HERE.parent))
from redistribute import code_edges,waterfill,row_score,compiled_writer,replay
from progressive import pack_part


def matches(full,header,high):
    return full[:4].tobytes()==header and np.array_equal(full[4:4+len(high)]>>4,high)


def run(work,source,zig):
    wall,cpu=time.perf_counter(),time.process_time()
    decoded,arrays,items,binding=visible(work)
    raw=work/"capture/teacher.npy"
    manifest=json.loads((work/"native/packet-manifest.json").read_bytes())
    true_sha=digest(raw)
    require(true_sha==manifest["teacher_sha256"],"Source teacher receipt")
    zs=np.load(raw,mmap_mode="r",allow_pickle=False)
    require(zs.shape==(len(items),binding["vocab"]) and zs.dtype.str=="<f4","Source teacher shape")
    hasher=hashlib.sha256()
    body=[bytearray() for _ in range(5)]
    rows=[]
    with compiled_writer(source,zig) as (cpp,build):
        for i,z in enumerate(zs):
            (s,h),high=decoded[i]
            header=np.array([s,h],dtype="<f4").tobytes()
            py=lambda x:np.frombuffer(replay.encode_source_row(x),"<u2")
            require(matches(py(z),header,high) and matches(cpp(z),header,high),"Original prefix mismatch")
            d,offset=candidate_parts(arrays["rom"][i],arrays["static"][i])
            pos,_=row_score(z,d,offset)
            peak=z.max()
            floor=np.float32(peak-np.float32(16))
            require(z.min()<=floor,"Requires a clipped row")
            lower,upper=code_edges(s,floor,peak,np.float32(peak-100))
            # Every 12-bit cell is the union of precisely sixteen consecutive full-word code bins.
            lo=lower[high<<4]
            hi=upper[(high<<4)|15]
            eligible=np.flatnonzero(high==4095)
            j=eligible[np.argmin(d[eligible])]
            lo[j]=hi[j]=peak
            order=np.argsort(d,kind="stable")
            target=np.exp(z.astype("f8")-float(peak)).sum()
            selected=z
            chosen=None
            ntried=0
            for rho in (0.,-2**-26,2**-26,-2**-23,2**-23,-2**-21,2**-21,-2**-20,2**-20):
                alt=waterfill(lo,hi,order,peak,target,rho)
                if alt is None:
                    continue
                ntried+=1
                if matches(py(alt),header,high) and matches(cpp(alt),header,high):
                    selected,chosen=alt,rho
                    break
            left,right=py(selected),cpp(selected)
            require(matches(left,header,high) and matches(right,header,high),"Final witness failed either writer")
            observed=left[4:4+len(high)]>>4
            for idx,(level,step) in enumerate(((4,4),(6,2),(8,2),(12,4)),1):
                body[idx].extend(pack_part((observed>>(12-level))&((1<<step)-1),step))
            body[0].extend(left[:4].tobytes())
            signed,_=row_score(selected,d,offset)
            hasher.update(selected.tobytes())
            rows.append({"row":i,"document":items[i]["id"],"header_hex":header.hex(),"selected_offset":chosen,
                         "tried":ntried,"source_interval":pos,"witness_interval":signed,
                         "source_row_sha256":hashlib.sha256(z.tobytes()).hexdigest(),
                         "witness_row_sha256":hashlib.sha256(selected.tobytes()).hexdigest(),
                         "source_cpp_and_numpy_match":True,"witness_cpp_and_numpy_match":True})
    fixed=WIRE.pack(b"RBP1",len(items),binding["vocab"],bytes.fromhex(binding["meta_sha256"]))
    prefix=hashlib.sha256(fixed)
    for part in body:
        prefix.update(part)
    require(prefix.hexdigest()==binding["prefix12_sha256"] and len(fixed)+sum(map(len,body))==binding["prefix12_read_bytes"],
            "Witness repacked teacher prefix differs from actual file")
    means={name:[lower_mean([r[name][j] for r in rows],j==1) for j in (0,1)]
           for name in ("source_interval","witness_interval")}
    return {"scope":"12-bit existential witnesses for both pinned native writers","orientation":["rom","static"],
            "input_teacher_npy_sha256":true_sha,"physical_paid_prefix_sha256":prefix.hexdigest(),
            "altered_teacher_float32_sha256":hasher.hexdigest(),"inputs":binding,**means,
            "accepted_rows":sum(r["selected_offset"] is not None for r in rows),"rows":rows,"cpp":build,
            "cpu_seconds":time.process_time()-cpu,"wall_seconds":time.perf_counter()-wall}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("work","source","zig","output"):
        ap.add_argument("--"+key,type=Path,required=True)
    a=ap.parse_args()
    report=run(a.work,a.source,a.zig.resolve())
    save(a.output,report)
    print(report["source_interval"],report["witness_interval"],report["accepted_rows"],flush=True)
