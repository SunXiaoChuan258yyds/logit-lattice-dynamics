"""Time the public 3-pair native request with all six real candidate outputs."""
import argparse
from collections import defaultdict
import hashlib
import random
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np

from acquire import HERE, PAIRS, RAW, load, save
from codec import pack, retained, unpack
from encode import load_frame
from serving import bits, compiled_oracle, score, service_pack, service_read


def open_packet(mode,packet,v):
    if mode=="service":
        return service_read(packet,v)
    if mode=="raw":
        return packet
    return unpack(packet,v)


def writer_bench(directory,c,jj,targets,v,mode):
    if mode=="raw":
        # The external evaluator already owns and can seek its native reference.
        return dict(wall_s=0.0,cpu_s=0.0)
    start,cs=perf_counter(),process_time()
    for j,t in zip(jj,targets):
        source=(RAW/"packets"/str(c)/f"{j}.raw").read_bytes()
        if mode=="service":
            result=service_pack(source,t,v)
        elif mode=="native":
            result=pack(source)
        else:
            canon,_=retained(source,t,v)
            result=pack(canon)
        (directory/f"{c}-{j}.test").write_bytes(result)
    return dict(wall_s=perf_counter()-start,cpu_s=process_time()-cs)


def system_cpu():
    """Return Windows aggregate busy and total 100 ns ticks, without process identities."""
    import ctypes
    import os
    if os.name != "nt":
        return None
    values = [ctypes.c_ulonglong() for _ in range(3)]
    if not ctypes.windll.kernel32.GetSystemTimes(*(ctypes.byref(x) for x in values)):
        return None
    idle,kernel,user = [x.value for x in values]
    return kernel+user-idle,kernel+user


def run(output_path=None):
    m,tokens=load_frame()
    v=m["vocabulary"]
    names=[n for pair in PAIRS for n in pair]
    repeat=3
    rng=random.Random(20261208)
    manifests={n:load(HERE/"forwards"/(n+".json")) for n in names}
    truths={}
    for n in names:
        obj=load(HERE/"scores"/(n+".json"))
        truths[n]={(a["chunk"],a["position"]):a for a in obj["rows"]}
    results=[]
    cpu_begin=system_cpu()
    with compiled_oracle() as oracle, TemporaryDirectory(dir=RAW,prefix="service-timing-") as tmp:
        from pathlib import Path
        output_dir=Path(tmp)
        chunks=m["chunks"].copy()
        for rep in range(repeat):
            rng.shuffle(chunks)
            for c in chunks:
                jj=m["sample"][str(c)]
                targets=[int(tokens[c,j+1]) for j in jj]
                zs={}
                for n in names:
                    f,=[a for a in manifests[n]["arrays"] if a["chunk"]==c]
                    a=np.load(RAW/"candidate-rows"/n/f["file"],mmap_mode="r",allow_pickle=False)
                    # Page in all common candidate outputs before measuring reference scoring.
                    zs[n]=[a[f["positions"].index(j)].copy() for j in jj]
                modes=["raw","native","effective","service"]
                rng.shuffle(modes)
                for mode in modes:
                    writer=writer_bench(output_dir,c,jj,targets,v,mode)
                    layout=(RAW/"packets"/str(c))
                    # Use a warm filesystem cache for every scorer, including the original.
                    paths=[layout/f"{j}.{mode}" for j in jj]
                    for path in paths:
                        path.read_bytes()
                    orders=["separate","shared"]
                    rng.shuffle(orders)
                    for reuse in orders:
                        start,cs=perf_counter(),process_time()
                        opened=([open_packet(mode,q.read_bytes(),v) for q in paths] if reuse=="shared" else None)
                        ran=[]
                        single_client_s={}
                        for n in names:
                            client_start=perf_counter()
                            for k,(j,t,q) in enumerate(zip(jj,targets,paths)):
                                record=opened[k] if opened is not None else open_packet(mode,q.read_bytes(),v)
                                ran.append((n,j,score(oracle,mode,record,zs[n][k],t)))
                            single_client_s[n]=perf_counter()-client_start
                        wall,cpu=perf_counter()-start,process_time()-cs
                        for n,j,found in ran:
                            expected=truths[n][c,j]
                            if any(np.float64(x).tobytes()!=np.float64(expected[k]).tobytes() for k,x in found.items()):
                                raise ValueError("Timed scorer changed output")
                        results.append(dict(repeat=rep,chunk=c,mode=mode,reuse=reuse,writer=writer,
                                            wall_s=wall,cpu_s=cpu,candidate_scores=len(ran),
                                            client_wall_s=single_client_s))
            print("Finished timed repetition",rep+1,flush=True)
        cpu_end=system_cpu()
        host_busy=(None if not cpu_begin or not cpu_end or cpu_end[1]<=cpu_begin[1] else
                   (cpu_end[0]-cpu_begin[0])/(cpu_end[1]-cpu_begin[1]))
        if output_path is None:
            output_path=HERE/"timing"/"actual-menu.json"
            if output_path.exists():
                from datetime import datetime
                output_path=RAW/"timing"/("actual-menu-repeat-"+datetime.now().strftime("%Y%m%d-%H%M%S")+".json")
        save(output_path,dict(host_busy_fraction=host_busy,cpu_threads_per_scoring_call=1,mode="warm buffered local I/O",
            repetitions=repeat,seed=20261208,oracle=oracle.metadata,runs=results))
    print(len(results),"paired batch timings",output_path)


if __name__=="__main__":
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path)
    run(parser.parse_args().output)
