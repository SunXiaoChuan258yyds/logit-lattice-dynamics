"""Score a physically captured candidate with an independent C++ implementation."""
import argparse
import hashlib
import struct

import numpy as np

from acquire import HERE, RAW, load, save
from codec import unpack
from encode import load_frame, source_rows
from forward import file_sha
from serving import bits, compiled_oracle, score, service_read


def reveal(name):
    m,tokens=load_frame()
    manifest=load(HERE/"forwards"/(name+".json"))
    cache={}
    out=[]
    stream=hashlib.sha256()
    v=m["vocabulary"]
    with compiled_oracle() as oracle:
        for c,j,row in source_rows(m):
            if c not in cache:
                f,= [f for f in manifest["arrays"] if f["chunk"]==c]
                path=RAW/"candidate-rows"/name/f["file"]
                assert file_sha(path)==f["sha256"]
                cache[c]=(np.load(path,allow_pickle=False,mmap_mode="r"),{pos:k for k,pos in enumerate(f["positions"])})
            arr,idx=cache[c]
            z=arr[idx[j]]
            t=int(tokens[c,j+1])
            d=RAW/"packets"/str(c)
            base=oracle.score(z,row,t)
            expected=bits(base)
            for fmt in ("native","effective","service"):
                packet=(d/f"{j}.{fmt}").read_bytes()
                opened=service_read(packet,v) if fmt=="service" else unpack(packet,v)
                if expected!=bits(score(oracle,fmt,opened,z,t)):
                    raise ValueError(f"Native parity failure on {name},{c},{j},{fmt}")
            stream.update(expected)
            out.append(dict(chunk=c,position=j,target=t,**base))
        save(HERE/"scores"/(name+".json"),dict(candidate=name,oracle=oracle.metadata,rows=out,
            native_fields_sha256=stream.hexdigest(), independently_checked_wires=["native","effective","service"]))
    print(name,len(out),"real candidate rows: all 12 fields bit-identical",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    reveal(p.parse_args().name)
