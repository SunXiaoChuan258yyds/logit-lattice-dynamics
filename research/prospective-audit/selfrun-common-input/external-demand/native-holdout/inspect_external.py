"""Recover candidate native object names and their supporting publisher documentation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import re
from urllib.parse import quote

from sources import HERE, HUB, RAW, query, read, save, sha


def collect(proxy):
    idx=read(HERE/"public-index.json")
    leads={}
    for key, record in idx.items():
        kind=key.split("/")[0]
        for row in record["entries"]:
            repo=row["id"]
            ds=kind=="datasets"
            if ((ds and ("kld" in repo.split("/")[1].lower() or re.search(r"reference-logits|bf16-logits|teacher-logits-cache|glm-4.7-358b-logits", repo,re.I)) and not re.search(r"tim-lawson|localized-ft|taywon|kldsjmf|ko-kldata|kld-10e",repo,re.I))
                    or (not ds and re.search(r"llama.cpp_wikitext_logits|full-ladder-kld",repo,re.I))):
                leads[kind,repo]=True
    def fetch(key):
        k,repo=key
        prefix=HUB+("/datasets/" if k=="datasets" else "/")+repo
        api=f"{HUB}/api/{k}/{repo}"
        j=query(api+"?blobs=true",proxy).json()
        rev=j["sha"];files=j["siblings"]
        candidates={}
        for x in files:
            name=x["rfilename"]
            if x.get("size",0)>=10**6 and re.search(r"logit|\.kld($|[.-])|base.*\.bin|ref.*\.bin|\.kldref",name,re.I):
                candidates[name]=dict(size=x["size"],sha256=x.get("lfs",{}).get("sha256"))
        card=next((x for x in files if x["rfilename"]=="README.md"),None)
        content=query(prefix+f"/raw/{rev}/README.md",proxy).content if card else b""
        path=RAW/"metadata"/(repo.replace("/","--")+".md")
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content)
        text=content.decode("utf8",errors="replace")
        lines=[n for n,line in enumerate(text.splitlines(),1) if re.search(r"kld|llama.perplex|kl-divergence|kullback|\.kld|reference logits",line,re.I)]
        return repo,dict(kind=k,revision=rev,card=prefix+f"/blob/{rev}/README.md",card_sha256=sha(content),
            objects=candidates, evidence_line_numbers=lines[:35],other_evidence=[x["rfilename"] for x in files if re.search(r"manifest|\.ppx|kld.*\.log|result|sha256",x["rfilename"],re.I)][:100])
    with ThreadPoolExecutor(6) as pool:
        data=dict(pool.map(fetch,sorted(leads)))
    save(HERE/"external-scan.json",data)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--proxy");collect(p.parse_args().proxy)
