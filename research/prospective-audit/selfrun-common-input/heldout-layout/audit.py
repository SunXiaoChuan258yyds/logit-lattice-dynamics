"""Verify the locked aggregates with the original captures; optionally re-quantize every object."""
import argparse
import hashlib
import itertools
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from inputs import FAMILIES,HERE,REG,STUDY,ROOT,WORK,binding,read,save,sha


def verify(f,lock):
    obj=read(HERE/(f+"-objects.json"))
    rec=read(HERE/(f+"-packets.json"))
    fr=read(HERE/(f+"-forecast.json"))
    re=read(HERE/(f+"-reveal.json"))
    binding(HERE/(f+"-forecast.json"),lock)
    assert re["forecast_lock"]==lock and sha(HERE/(f+"-forecast.json"))==re["forecast_sha256"]
    base=WORK/f
    rows=read(base/"rows.json")
    assert sha(base/"rows.json")==fr["rows_sha256"]==rec["rows_sha256"]
    docs=read(WORK/"documents.json")
    assert sha(WORK/"documents.json")==read(HERE/"inputs.json")["documents_sha256"]
    for a,b in zip(docs,read(HERE/"inputs.json")["sources"],strict=True):
        assert b["normalized_excerpt_sha256"]==hashlib.sha256(a["text"].encode()).hexdigest()
    roster=sorted(obj["recipes"])
    for a in roster:
        o=obj["recipes"][a]
        assert sha(base/(a+".npy"))==fr["candidates"][a]
        baseline=obj["baseline"]
        changed={k for k in o["tensor_payload_sha256"] if baseline["tensor_payload_sha256"][k]!=o["tensor_payload_sha256"][k]}
        assert changed==set(o["promoted"]) and len(changed)==FAMILIES[f][0]
        assert all(baseline["tensor_types"][k]=="Q4_0" and o["tensor_types"][k]=="Q8_0" for k in changed)
        assert sha(base/(a+"-quantize.log"))==o["log_sha256"]
    assert len({obj["recipes"][a]["gguf_bytes"] for a in roster})==1
    for d,fs in rec["files"].items():
        for name,key,ext in (("pure",None,".pure"),("mixed",None,".mixed"),("intmixed",None,".mix8"),
                              ("native","8",".native"),("topk","4",".q4"),("topk","8",".q8")):
            r=fs[name] if key is None else fs[name][key]
            path=base/"packets"/(d+ext)
            assert sha(path)==r["sha256"] and path.stat().st_size==r["bytes"]
        native=(base/"packets"/(d+".native")).read_bytes()
        cut=fs["native"]["4"]
        assert hashlib.sha256(native[:cut["bytes"]]).hexdigest()==cut["sha256"]
    assert sha(base/"dense-rows.json")==re["dense_rows_sha256"] and sha(base/"blind-rows.json")==fr["per_row_sha256"]
    a={k:np.load(base/(k+".npy"),allow_pickle=False,mmap_mode="r") for k in ["teacher",*roster]}
    for label,s in fr["scopes"].items():
        # A separate extended-precision softmax + logsumexp contraction computes every panel loss.
        # On Windows NumPy longdouble may equal binary64; the recorded formal enclosures remain separate.
        def logp(t):
            z=np.asarray(t,dtype=np.longdouble)
            z-=z.max()
            return z-np.log(np.sum(np.exp(z),dtype=np.longdouble))
        idx=s["rows"]
        truth={x:[] for x in roster}
        for i in idx:
            lp=logp(a["teacher"][i]); mass=np.exp(lp)
            for n in roster:
                truth[n].append(float(np.sum(mass*(lp-logp(a[n][i])),dtype=np.longdouble)))
        loss={n:math.fsum(vals)/len(idx) for n,vals in truth.items()}
        assert max(abs(loss[n]-re["scopes"][label]["kl"][n]) for n in roster)<5e-13
        for names in itertools.combinations(roster,3):
            key="/".join(names)
            win=min(names,key=loss.get)
            assert re["scopes"][label]["winners"][key]==win
            for rule,pair in s["bounds"].items():
                def up(a,b):
                    if a==b:return 0
                    if a<b:return pair[a+"/"+b][1]
                    return -pair[b+"/"+a][0]
                good=sorted(((max(up(x,b) for b in names),x) for x in names))
                valid=[x for t,x in good if t<=0.0001]
                assert valid==s["decisions"][key]["eligible"][rule]
                assert (len(valid)>0)==(key in re["scopes"][label]["certified_sets"][rule])
                assert all(loss[x]-loss[win]<=0.0001 for x in valid)
    print(f,"verified",len(roster),"distinct files; 24 rows; 2 x 84 menu choices")


def regenerate(f):
    from acquire import BIN,SOURCE,inspect,menus
    o=read(HERE/(f+"-objects.json"))
    ref=SOURCE/(f+"-teacher.gguf")
    assert sha(ref)==o["reference_sha256"]
    for name,key in menus.EXECUTABLES.items():assert sha(BIN/name)==key
    for name,s in {"baseline":o["baseline"],**o["recipes"]}.items():
        with tempfile.TemporaryDirectory(dir=WORK/f) as tmp:
            out=Path(tmp)/"model.gguf"
            with (Path(tmp)/"quantize.log").open("wb") as io:
                cmd=[BIN/"llama-quantize.exe",*s["quantizer_options"],ref,out,"Q4_0","4"]
                subprocess.run(cmd,stdout=io,stderr=subprocess.STDOUT,check=True)
            assert out.stat().st_size==s["gguf_bytes"] and sha(out)==s["sha256"]
            tab=inspect(out,tensor_table=True)
            assert {n:t["sha256"] for n,t in tab.items()}==s["tensor_payload_sha256"]
        print("regenerated",f,name,flush=True)


def inventory():
    entries=[]
    for p in sorted(WORK.rglob("*")):
        if p.is_file():
            entries.append(dict(path=p.relative_to(WORK).as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
    assert not any(x["path"].endswith(".gguf") for x in entries)
    save(HERE/"raw-manifest.json",dict(base="../selfrun-common-input/heldout-layout",files=entries,
         bytes=sum(x["bytes"] for x in entries),file_count=len(entries)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--lock",required=True)
    p.add_argument("--regenerate",action="store_true")
    p.add_argument("--inventory",action="store_true")
    args=p.parse_args()
    for f in FAMILIES:
        verify(f,args.lock)
        if args.regenerate:regenerate(f)
    if args.inventory:inventory()
