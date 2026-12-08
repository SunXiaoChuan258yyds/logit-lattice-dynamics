"""Verify historical source identities and distinguish April and October model binaries."""
import argparse
import json
import re

from acquire import EXTERNAL,HERE,HUB,OWNER,RAW,REV,get,load,save,sha,session


def history(repo,relative_cutoff,proxy):
    url=f"{HUB}/api/models/{repo}/commits/main?limit=100"
    s=session(proxy)
    while url:
        response=s.get(url,timeout=(15,35))
        response.raise_for_status()
        for obj in response.json():
            if obj["date"]<=relative_cutoff:
                return {k:obj[k] for k in ("id","date","title")}
        url=response.links.get("next",{}).get("url")
    raise ValueError("No historical version at the requested date")


def audit(proxy):
    commits=json.loads(get(f"{HUB}/api/models/{OWNER}/commits/{REV}",proxy))
    score_commit,= [x for x in commits if x["title"]=="Generate Perplexity, KLD, ARC, HellaSwag, MMLU, Truthful QA and WinoGrande scores"]
    native_commit,= [x for x in commits if x["title"]=="Generate base model logits"]
    books=load(HERE.parent/"sources/maker-menus.json")
    maker={x["quant"]["publisher"]:x["quant"] for x in books["groups"]["qwen3.5-4b-q4_k_m"]}
    objs=load(HERE/"objects.json")["objects"]
    out={}
    for name,(repo,rev,filename) in EXTERNAL.items():
        h=history(repo,score_commit["date"],proxy)
        assert h["id"]==rev
        ref=objs[name]
        key=f"scores/Qwen3.5-4B-q4_k_m-{name}.ppx"
        data=get(f"{HUB}/{OWNER}/raw/{score_commit['id']}/{key}",proxy)
        assert sha(data)==load(HERE/"objects.json")["records"][key]["sha256"]
        metrics=re.findall(r"llama_model_loader: - type\s+(\w+):\s+(\d+) tensors",data.decode())
        assert sum(int(n) for _,n in metrics)==426
        octfile=maker[name]
        key2=f"scores/Qwen3.5-4B-Q4_K_M-{name}.md"
        detail=get(f"{HUB}/{OWNER}/raw/{REV}/{key2}",proxy)
        assert name in detail[:150].decode().lower()
        out[name]=dict(april_latest_before_score=h,april_pinned_file=ref,
            april_logged_tensor_counts=dict(metrics),april_score_sha256=sha(data),april_gguf_dump_sha256=sha(detail),
            october_file=octfile,same_april_reconstruction_and_october_sha=ref["sha256"]==octfile["sha256"],
            reference_scope="historical filename and references with matching model-loader tensor counts; April log omitted full candidate file digest")
    save(HERE/"published-history.json",dict(score_commit={k:score_commit[k] for k in ("id","date","title")},
        native_commit={k:native_commit[k] for k in ("id","date","title")},overlap=out))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--proxy")
    audit(p.parse_args().proxy)
