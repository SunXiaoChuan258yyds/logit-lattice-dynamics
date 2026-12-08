"""Recover external workload specifications without performing model inference."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import requests

HERE = Path(__file__).resolve().parent
GIT = "7e061e6d0de295218f45dd65601acf947eafa666"
HARNESS = "risingpresage/quant-quality-harness"
GITROOT = f"https://raw.githubusercontent.com/{HARNESS}/{GIT}"
QHOME = "https://quantdiff.com"
SNAP = "v1.20261107"


def h(blob):
    return sha256(blob).hexdigest()


def save(path, obj):
    data=(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n").encode()
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError(f"Source evidence changed: {path}")
    else:
        path.write_bytes(data)


def collect(proxy=None):
    session=requests.Session()
    if proxy:
        session.proxies.update(https=proxy)
    def get(url):
        r=session.get(url,timeout=(15,60))
        r.raise_for_status()
        return r.content
    def fetch(url):
        data=get(url)
        return json.loads(data),dict(url=url,bytes=len(data),sha256=h(data))
    cfg,src=fetch(GITROOT+"/configs/qwen2.5-3b.json")
    report,receipt=fetch(GITROOT+"/results/quant_quality_qwen2.5-3b-instruct_20261101T234442Z.json")
    repo="bartowski/Qwen2.5-3B-Instruct-GGUF"
    rev="f302c64a2269a69fb27b2f9473b362f5bb8e78d8"
    hf,_=fetch(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true")
    assert hf["sha"]==rev
    objs={o["rfilename"]:o for o in hf["siblings"]}
    rows=[]
    for f,r in zip(cfg["quants"],report["results"],strict=True):
        o=objs[f["filename"]]
        assert f["name"]==r["quant"] and o["size"]==r["file_bytes"] and o["lfs"]["sha256"]==r["sha256"]
        rows.append(dict(quant=f["name"],filename=f["filename"],sha256=r["sha256"],bytes=o["size"],
                         url=f"https://huggingface.co/{repo}/resolve/{rev}/"+f["filename"],
                         timing=r["timing"],quality_fields=sorted(r["quality"]),commands=r["commands"]))
    save(HERE/"qwen-harness.json",dict(code_commit=GIT,code_license="MIT",config_source=src,report_source=receipt,
            generated_at=report["generated_at"],model_revision_for_matching_blobs=rev,models=rows,
            original_build=report["llama_cpp"],corpus=report["corpus"],teacher_wire=report["reference"],
            full_width=151936,binary_schema_bytes_check=2040*(2*151936+8)+4096*4+20,
            full_context_tokens=4096,scored_positions=2040,
            upstream_writer_url="https://github.com/ggml-org/llama.cpp/blob/60b06ab9a/tools/perplexity/perplexity.cpp"))
    assert report["reference"]["logits_bytes"]==2040*(2*151936+8)+4096*4+20
    export,exref=fetch(QHOME+"/data/export/manifest.json")
    assert export["version"]==SNAP
    x,xref=fetch(QHOME+"/data/export/quantdiff-full.json")
    expected,= [v for v in export["files"] if v["name"]=="quantdiff-full.json"]
    assert (xref["sha256"],xref["bytes"])==(expected["sha256"],expected["bytes"])
    models={m["id"]:m for m in x["models"]}
    quants={q["id"]:q for q in x["quants"]}
    runs={r["id"]:r for r in x["runs"]}
    html=get(QHOME+"/makers/")
    raw={}
    for name, body in re.findall(r'<h2 id="([^"]+)"[^>]*>(.*?)(?=<h2|$)',html.decode(),flags=re.S):
        ids=sorted(set(re.findall(r'href="/runs/([^/"]+)/"',body)))
        if not ids:
            continue
        members=[]
        for key in ids:
            r=runs[key]; q=quants[r["quant_id"]]; m=models[q["model_id"]]
            assert r["status"]=="ok" and not r["example"] and not q["example"]
            assert q["revision"] and q["sha256"] and q["size_bytes"]>0
            keepq=["id","repo","filename","revision","sha256","size_bytes","quant_type","publisher","model_id"]
            keeps=["kld_ctx","kld_chunks","kld_corpus","kld_corpus_sha256","kld_reference"]
            members.append(dict(quant={k:q[k] for k in keepq},
                  model={k:m[k] for k in ("id","base_repo","license","reference_dtype","reference_gguf")},
                  run_id=key,started_at=r["started_at"],finished_at=r["finished_at"],software=r["software"],
                  kld_command=r["settings"]["commands"][0],setting={k:r["settings"].get(k) for k in keeps},
                  run_url=f"{QHOME}/runs/{key}/",log_url=f"{QHOME}/logs/{key}/"+r["logs"]["kld"]))
        raw[name]=members
    assert sorted(len(v) for v in raw.values())==[2,2,3,3,3]
    corp=get(QHOME+"/data/repro/quantdiff-kld-v1.txt")
    assert all(item["setting"]["kld_corpus_sha256"]==h(corp) for members in raw.values() for item in members)
    save(HERE/"maker-menus.json",dict(license=export["license"],export_date=x["data_date"],manifest=exref,export=xref,
         website=QHOME+"/makers/",website_note="Live page not content-addressed. Each externally displayed group bound to sorted exact run IDs from the checksummed export.",
         kld_corpus=dict(url=QHOME+"/data/repro/quantdiff-kld-v1.txt",sha256=h(corp),bytes=len(corp)),
         groups=raw,external_group_count=len(raw),independent_publishers_within="same upstream checkpoints and often related quantizers"))
    pr,prref=fetch("https://api.github.com/repos/ggml-org/llama.cpp/pulls/4739")
    gist,gref=fetch("https://api.github.com/gists/0d51f739dc59254b4b2183e259c97d82")
    assert pr["head"]["sha"]=="9c11f61ff1d2fe1ab1007fcbc315ffdf966a6e27"
    script=gist["files"]["llama_kl.py"]
    save(HERE/"phi2-pr.json",dict(url=pr["html_url"],owner=pr["user"]["login"],created=pr["created_at"],
          closed=pr["closed_at"],merged=pr["merged"],head=pr["head"]["sha"],base=pr["base"]["sha"],
          gist_commit=gist["history"][0]["version"],gist=script["raw_url"],gist_file_sha256=h(script["content"].encode()),
          source_license="llama.cpp MIT; no separate Gist licence identified",files_have_bound_digest=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--proxy")
    collect(p.parse_args().proxy)

