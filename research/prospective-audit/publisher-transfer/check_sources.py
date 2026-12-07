"""Capture public metadata, producer attribution and search failures. Reads no quality scores."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import argparse
import urllib.parse

import requests
from study import HERE,INPUTS,read,save


def collect(proxy):
    p={"https":proxy} if proxy else {}
    def get(url):
        r=requests.get(url,proxies=p,timeout=(8,25))
        return r
    def inspect(r):
        root=f"https://huggingface.co/{r['repo']}"
        u=f"{root}/raw/{r['revision']}/README.md"
        card=get(u);card.raise_for_status()
        text=card.content.decode()
        evidence=[line for line in text.splitlines() if line.lower().startswith(
            ("quantized_by:","## llamacpp imatrix","all quants made using imatrix","weighted/imatrix quants of","this is quantized version of"))]
        return dict(repo=r["repo"],revision=r["revision"],card_url=f"{root}/blob/{r['revision']}/README.md",
                    card_sha256=sha256(card.content).hexdigest(),
                    provenance=[dict(prefix=line[:65],line_sha256=sha256(line.encode()).hexdigest()) for line in evidence],
                    lists_bartowski_as_quantizer="quantized_by: bartowski" in text.lower(),
                    lists_mradermacher_as_quantizer="quantized_by: mradermacher" in text.lower(),
                    describes_own_conversion="created using llama.cpp" in text.lower())
    inv=read(INPUTS)
    stems=["Falcon3-1B-Instruct","TinyLlama-1.1B-Chat-v1.0","h2o-danube3-500m-base","h2o-danube3-500m-chat",
           "OLMo-1B-hf","stablelm-2-1_6b","phi-1_5","granite-3.3-2b-instruct","Falcon-H1-0.5B-Instruct",
           "Falcon-E-1B-Instruct","LFM2-350M","Pythia-410m","gpt2","LFM2-350M-Extract","LFM2-350M-Math",
           "granite-3.1-1b-a400m-instruct"]
    def probe(item):
        s,pub=item;prefix="LiquidAI_" if s in ("LFM2-350M-Extract","LFM2-350M-Math") and pub=="bartowski" else ""
        repo=f"{pub}/{prefix}{s}"+("-i1-GGUF" if pub=="mradermacher" else "-GGUF")
        r=get("https://huggingface.co/api/models/"+repo+"?blobs=true")
        d=r.json(); files=[dict(file=f["rfilename"],bytes=f["size"],sha256=(f.get("lfs") or {}).get("sha256")) for f in d.get("siblings",[])
                            if "/" not in f["rfilename"] and f["rfilename"].lower().endswith(("q4_k_m.gguf","f16.gguf"))]
        return dict(repo=repo,status=r.status_code,revision=d.get("sha"),matching_files=files)
    with ThreadPoolExecutor(12) as pool:
        evidence=list(pool.map(inspect,inv["catalogs"]))
        probes=list(pool.map(probe,[(s,pub) for s in stems for pub in ("bartowski","mradermacher","QuantFactory")]))
    save(HERE/"sources.json",dict(inputs=sha256(INPUTS.read_bytes()).hexdigest(),producer_cards=evidence,feasibility=probes))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--proxy");collect(p.parse_args().proxy)

