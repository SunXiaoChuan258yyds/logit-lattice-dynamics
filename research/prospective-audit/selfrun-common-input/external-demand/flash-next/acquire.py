"""Pin official metadata and read only registered single-row byte ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
RAW=ROOT.parent/"flash-next-raw"
REV="5294aa9ab94b0956742fc4c6528c21c1c3c08e42"
REPO="jyohukuchan/qwen38-flash-next-bf16-logits"
BASE="https://huggingface.co/datasets/"+REPO+"/resolve/"+REV+"/"
DIRS={"teacher":"reference","A":"candidate-turboderp-exl3-3.05bpw","B":"candidate-xestrata"}
STRIDE=248320*4
DIG=lambda b:hashlib.sha256(b).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p,x):
    b=(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode()
    if p.exists():
        assert p.read_bytes()==b,p
    else:
        p.parent.mkdir(exist_ok=True,parents=True)
        p.write_bytes(b)


def gitlock(name,rev):
    p=HERE/name
    assert subprocess.check_output(["git","-C",str(ROOT),"show",rev+":"+p.relative_to(ROOT).as_posix()])==p.read_bytes()


def client(proxy):
    s=requests.Session()
    if proxy:s.proxies.update(https=proxy)
    s.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=.3,status_forcelist=[429,500,502,503,504])))
    return s


def frame(proxy):
    s=client(proxy)
    RAW.mkdir(exist_ok=True)
    def fetch(n):
        r=s.get(BASE+n,timeout=45);r.raise_for_status()
        p=RAW/n;p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists():assert p.read_bytes()==r.content
        else:p.write_bytes(r.content)
        return r.json()
    manifest=fetch("manifest.json"); objects={v["path"]:v for v in manifest["files"]}
    j=s.get("https://huggingface.co/api/datasets/"+REPO+"/revision/"+REV+"?blobs=true",timeout=30)
    j.raise_for_status();hub={v["rfilename"]:v for v in j.json()["siblings"]}
    full={a["id"]:a for a in fetch("corpus/all-cases.json")["cases"]}
    wiki={a["id"]:a for a in fetch("corpus/wiki2-scored-inputs.json")["cases"]}
    valid=fetch("vocab.json")["valid_token_ids"]
    assert len(valid)==248077 and valid==sorted(set(valid)) and valid[-1]<248320
    models={key:{a["id"]:a for a in fetch(folder+"/manifest.json")["cases"]} for key,folder in DIRS.items()}
    out={}
    for n in range(10):
        case="wiki2_r"+str(n); one=wiki[case]["token_ids"]; both=full[case]["token_ids"]
        assert len(one)==2048 and len(both)==2103 and both[55:]==one
        first=sorted(range(2048),key=lambda x: hashlib.sha256(f"flash-next-wiki-v1|{case}|{x}".encode()).digest())[:4]
        entry=dict(positions=sorted(first),files={})
        for key,folder in DIRS.items():
            rec=models[key][case]; ids=one if key=="A" else both
            expected=[DIG(json.dumps(ids,separators=(",",":")).encode()),DIG(struct.pack("<"+"i"*len(ids),*ids))]
            assert rec["input_token_ids_sha256"].removeprefix("sha256:") in expected
            assert rec["positions"]==list(range(len(ids))) and rec["shape"]==[len(ids),248320] and rec["nonfinite_count"]==0
            name=folder+"/"+rec["logits_file"]; info=objects[name]; alt=hub[name]
            assert info["sha256"]==alt["lfs"]["sha256"] and alt["size"]==info["bytes"]==len(ids)*STRIDE
            entry["files"][key]=dict(**info,input_sha256=rec["input_token_ids_sha256"],row_offset=0 if key=="A" else 55)
        out[case]=entry
    for k in ("vocab.json","corpus/all-cases.json","corpus/wiki2-scored-inputs.json"):
        if k in objects:assert DIG((RAW/k).read_bytes())==objects[k]["sha256"]
    save(HERE/"frame.json",dict(repo=REPO,revision=REV,manifest_sha256=DIG((RAW/"manifest.json").read_bytes()),
        vocab_sha256=DIG((RAW/"vocab.json").read_bytes()),valid_size=248077,actual_cols=248320,
        teacher_model=manifest["teacher_model"],teacher_revision=manifest["teacher_revision"],docs=out))


def capture(who,proxy,lock):
    gitlock("frame.json",lock)
    if who!="teacher":gitlock("predictions.json",lock)
    f=read(HERE/"frame.json"); valid=np.array(read(RAW/"vocab.json")["valid_token_ids"])
    assert DIG((RAW/"vocab.json").read_bytes())==f["vocab_sha256"]
    def one(task):
        case,i=task; src=f["docs"][case]["files"][who]
        row=i+src["row_offset"]; start=row*STRIDE;end=start+STRIDE-1
        dest=RAW/"rows"/who/(case+"-"+str(i)+".bin")
        dest.parent.mkdir(exist_ok=True,parents=True)
        if not dest.exists():
            s=client(proxy)
            # The varying query key prevents byte-range caches from serving an adjacent row.
            with s.get(BASE+src["path"]+"?download=true&registered_row="+str(row),
                       headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},
                       stream=True,timeout=(15,100)) as resp:
                assert resp.status_code==206 and resp.headers["Content-Range"]==f"bytes {start}-{end}/{src['bytes']}",(
                    resp.status_code,resp.headers.get("Content-Range"),case,row)
                data=resp.raw.read(STRIDE+1);assert len(data)==STRIDE
            tmp=dest.with_suffix(".new");tmp.write_bytes(data);tmp.replace(dest)
        blob=dest.read_bytes();assert len(blob)==STRIDE
        v=np.frombuffer(blob,dtype="<f4")[valid];assert v.shape==(248077,) and np.isfinite(v).all()
        return dict(case=case,scored_index=i,physical_index=row,bytes=[start,end],payload_sha256=DIG(blob),valid_sha256=DIG(v.tobytes()))
    tasks=[(case,i) for case,v in f["docs"].items() for i in v["positions"]]
    with ThreadPoolExecutor(5) as p:
        rec=list(p.map(one,tasks))
    save(HERE/(who+"-rows.json"),dict(frame_sha256=DIG((HERE/"frame.json").read_bytes()),rows=rec,unique_payload_bytes=STRIDE*len(rec)))


def matrix(who,case):
    f=read(HERE/"frame.json")
    ids=np.array(read(RAW/"vocab.json")["valid_token_ids"])
    logs=read(HERE/(who+"-rows.json"))["rows"]
    out=[]
    for r in logs:
        if r["case"]!=case:continue
        x=(RAW/"rows"/who/(case+"-"+str(r["scored_index"])+".bin")).read_bytes();assert DIG(x)==r["payload_sha256"]
        a=np.frombuffer(x,"<f4")[ids];assert DIG(a.tobytes())==r["valid_sha256"];out.append(a)
    assert len(out)==4
    return np.stack(out)


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("stage",choices=["frame",*DIRS]);a.add_argument("--lock");a.add_argument("--proxy")
    opt=a.parse_args()
    if opt.stage=="frame":frame(opt.proxy)
    else:capture(opt.stage,opt.proxy,opt.lock)
