"""Hash named tensors (excluding GGUF header, inter-tensor padding and file order). No inference."""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLOCK = {0: (1,4), 1:(1,2), 2:(32,18), 3:(32,20), 6:(32,22), 7:(32,24),
         8:(32,34), 10:(256,84),11:(256,110),12:(256,144),13:(256,176),14:(256,210),30:(1,2)}
SCALAR = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode("utf-8")


def h(value):
    return hashlib.sha256(value).hexdigest()


def inspect(path):
    with path.open("rb") as f:
        def num(fmt):
            return struct.unpack("<"+fmt,f.read(struct.calcsize("<"+fmt)))[0]
        def string():
            return f.read(num("Q")).decode("utf-8")
        def meta(kind):
            if kind==8: return string()
            if kind==9:
                sub,n=num("I"),num("Q")
                return [meta(sub) for _ in range(n)]
            return num(SCALAR[kind])
        assert f.read(4)==b"GGUF" and num("I")==3
        nt,nm=num("Q"),num("Q")
        values={}
        for _ in range(nm):
            key=string()
            values[key]=meta(num("I"))
        table={}
        for _ in range(nt):
            k=string()
            shape=[num("Q") for _ in range(num("I"))][::-1]
            kind,rel=num("I"),num("Q")
            size,b=BLOCK[kind]
            assert math.prod(shape)%size==0
            assert k not in table
            table[k]=dict(shape=shape,dtype=kind,bytes=math.prod(shape)//size*b,relative=rel)
        alignment=values.get("general.alignment",32)
        start=(f.tell()+alignment-1)//alignment*alignment
        for t in table.values():
            t["offset"]=start+t.pop("relative")
            f.seek(t["offset"])
            raw=f.read(t["bytes"])
            assert len(raw)==t["bytes"]
            t["sha256"]=h(raw)
    sig={k:{kk:vv for kk,vv in v.items() if kk!="offset"} for k,v in table.items()}
    return h(canonical(sig)),table,values


def path_for(a):
    return HERE/"weights"/(a["sha256"]+(".gguf" if a["filename"].endswith(".gguf") else ".safetensors"))


def summarize(i):
    families=json.loads((HERE/"frozen-assets.json").read_bytes())
    fam=families[i]
    rows=[]
    for a in fam["candidates"]+[fam["reference"]]:
        path=path_for(a)
        if not path.exists():
            continue
        sig,tbl,vals=inspect(path)
        tok={k:h(canonical(v)) for k,v in vals.items() if k.startswith("tokenizer.")}
        arch=vals["general.architecture"]
        config={k:v for k,v in vals.items() if k.startswith(arch+".")}
        rows.append(dict(repo=a["repo"],filename=a["filename"],sha256=a["sha256"],tensor_sha256=sig,
                         tensor_count=len(tbl),table=tbl,tokenizer_fields=tok,graph_config=config,
                         architecture=arch,graph_config_sha256=h(canonical(config))))
    out=HERE/(fam["base"].split("/")[-1]+"-weights.json")
    out.write_text(json.dumps(rows,indent=2)+"\n",encoding="utf-8")
    for row in rows:print(row["repo"],row["sha256"][:12],row["tensor_sha256"][:12],row["tensor_count"],row["architecture"])
    

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family",type=int)
    summarize(p.parse_args().family)
