"""Freeze exact public repository trees and disjoint held-out text identifiers before capture."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import requests

HERE = Path(__file__).resolve().parent
STEMS = {"smol135": "SmolLM2-135M-Instruct", "smol360": "SmolLM2-360M-Instruct",
         "qwen05": "Qwen2.5-0.5B-Instruct", "lfm350": "LFM2-350M-Extract"}
PUBLISHERS = ["bartowski", "mradermacher", "QuantFactory"]
REVISIONS = {
    "lfm350": ["83414d2d2023d5f1501e438e72a8667873f7e191", "2488faf4431a543a86cf6e1b8e098f76df2fb228", "d4c383902ba986ddfbec87e87dad36cb14dd3311"],
    "smol135": ["09816acd5d99df7be770d85ea30822623dab342c", "dc91499c6f39cc4082b132cd734c46a1a9b9ab9f", "476854d00ede130660aba430d15f9347ad2e7d0e"],
    "smol360": ["7be6f65f1db715fe5dc5a4634c0d459b4eed42ec", "abd9be9b40cd3a71f3fe8a57cf7139972c3f15ef", "10ac3ac5c618d6cdbe76c2845747feed4b5d71ac"],
    "qwen05": ["41ba88dbac95fed2528c92514c131d73eb5a174b", "5f80dd192084425c36cb9808868c0f34cbb2faf6", "be5d6f897c45491ea16c56f84f652010c6518507"]}
sha = lambda b: hashlib.sha256(b).hexdigest()


WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKI_PATH = "wikitext-103-raw-v1/test-00000-of-00001.parquet"
WIKI_SHA = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"


def documents(parquet, wiki):
    old=json.loads((HERE.parent/"external-tasks/inputs.json").read_bytes())["dataset"]
    assert sha(parquet.read_bytes())==old["sha256"] and sha(wiki.read_bytes())==WIKI_SHA
    texts=pq.read_table(parquet,columns=["text"])["text"].to_pylist()
    wtexts=pq.read_table(wiki,columns=["text"])["text"].to_pylist()
    first=[]
    title=None
    for i,raw in enumerate(wtexts):
        words=raw.split()
        if len(words)>2 and words[0]==words[-1]=="=" and words[1]!="=":
            title=i
        elif title is not None and len(words)>=40 and words[0]!="=":
            first.append((title,i))
            title=None
    assert len(first)>=48
    rows=[];pairs=[]
    for corpus in ("lambada","wiki"):
        for j in range(48):
            if corpus=="lambada":
                index=(2*j+1)*len(texts)//96; source=index
                text=texts[source];article=None
            else:
                article,source=first[(2*j+1)*len(first)//96]
                index=len(texts)+source
                text=" ".join(wtexts[source].split()[:33])
            ctx,target=text.rsplit(" ",1)
            rows.append(dict(index=index,source_row=source,article_title_row=article,corpus=corpus,
                             text_sha256=sha(text.encode()),context_sha256=sha(ctx.encode()),
                             target_sha256=sha((" "+target).encode()),panel=j//16+1))
            pairs.append((ctx,text))
    assert not set(d["index"] for d in rows[:48]).intersection(d["index"] for d in old["documents"])
    return rows,pairs,len(first)


def main(parquet, wiki, proxy):
    def fetch(item):
        fam, pub, rev = item
        stem = STEMS[fam]
        prefix="LiquidAI_" if fam=="lfm350" and pub=="bartowski" else ""
        repo = pub + "/" + prefix + stem + ("-i1-GGUF" if pub == "mradermacher" else "-GGUF")
        url = f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"
        response = requests.get(url, proxies={"https":proxy} if proxy else {}, timeout=(15,45))
        response.raise_for_status()
        tree = response.json()
        assert tree["sha"] == rev
        files = []
        for f in tree["siblings"]:
            file = f["rfilename"]
            label = file.lower()
            role = "out-of-frame"
            fid = None
            if "/" not in file and label.endswith("q4_k_m.gguf"):
                role, fid = "candidate", fam + "-" + pub.lower()
            if pub == "bartowski" and label.endswith(("-f16.gguf","-bf16.gguf")):
                role, fid = "teacher", fam + "-teacher"
            files.append(dict(file=file, bytes=f["size"], sha256=(f.get("lfs") or {}).get("sha256"),
                              git_blob=f["blobId"], role=role, id=fid))
        assert sum(f["role"]=="candidate" for f in files) == 1
        assert sum(f["role"]=="teacher" for f in files) == (pub=="bartowski")
        return dict(family=fam, publisher=pub, repo=repo, revision=rev, files=files,
                    card=f"https://huggingface.co/{repo}/blob/{rev}/README.md")
    jobs=[(k,p,r) for k in STEMS for p,r in zip(PUBLISHERS,REVISIONS[k])]
    with ThreadPoolExecutor(9) as pool:
        catalogs=list(pool.map(fetch,jobs))
    old=json.loads((HERE.parent/"external-tasks/inputs.json").read_bytes())["dataset"]
    docs,_,eligible=documents(parquet,wiki)
    owner={"qwen05":"Qwen","lfm350":"LiquidAI","smol135":"HuggingFaceTB","smol360":"HuggingFaceTB"}
    record=dict(base_models={k:owner[k]+"/"+s for k,s in STEMS.items()},
                catalogs=catalogs,dataset=dict(old,documents=docs),
                wiki=dict(repo="Salesforce/wikitext",revision=WIKI_REV,file=WIKI_PATH,sha256=WIKI_SHA,eligible_articles=eligible),
                cpu_reference="b13032",active_label="Q4_K_M",capacity_bytes=400000000)
    (HERE/"inputs.json").write_bytes((json.dumps(record,indent=2)+"\n").encode())


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquet",type=Path)
    p.add_argument("wiki",type=Path)
    p.add_argument("--proxy")
    a=p.parse_args()
    main(a.parquet,a.wiki,a.proxy)
