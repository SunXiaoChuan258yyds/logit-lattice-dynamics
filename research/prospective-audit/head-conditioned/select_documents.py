"""Select four preregistered documents from source parquets. No model, logits or outcomes are accessed."""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[2].parent
PRIOR=HERE.parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return (json.dumps(value,ensure_ascii=False,indent=2)+"\n").encode()


def select(lambada,wiki):
    first=(PRIOR/"external-tasks"/"inputs.json").read_bytes()
    second=(PRIOR/"publisher-transfer"/"inputs.json").read_bytes()
    old=json.loads(first)
    inv=json.loads(second)
    paths={"lambada":lambada,"wiki":wiki}
    expected={"lambada":inv["dataset"]["sha256"],"wiki":inv["wiki"]["sha256"]}
    parquet={k:digest(p.read_bytes()) for k,p in paths.items()}
    if parquet!=expected:
        raise ValueError("Source parquet digest differs")
    exclude={"lambada":set(),"wiki":set()}
    exclude_articles=set()
    for collection in (old,inv):
        for row in collection["dataset"]["documents"]:
            corpus=row.get("corpus","lambada")
            exclude[corpus].add(row.get("source_row",row["index"]))
            if row.get("article_title_row") is not None:
                exclude_articles.add(row["article_title_row"])
    used_ctx=set()
    used_text=set()
    result=[]
    private=[]
    for corpus,path in paths.items():
        data=pq.read_table(path,columns=["text"])["text"].to_pylist()
        candidates=[]
        article=None
        for i,raw in enumerate(data):
            if corpus=="wiki":
                words=raw.split()
                if len(words)>2 and words[0]==words[-1]=="=" and words[1]!="=":
                    article=i
                    continue
                if article is None or len(words)<40 or words[0]=="=":
                    continue
                current=article
                article=None
                if current in exclude_articles:
                    continue
                text=" ".join(words[:33])
            else:
                current=None
                text=raw
            if i in exclude[corpus] or " " not in text:
                continue
            ctx,target=text.rsplit(" ",1)
            if not ctx.strip() or not target.strip():
                continue
            order=digest(f"shared-head-native-v1|{corpus}|{i}".encode("ascii"))
            candidates.append((order,i,current,text,ctx,target))
        selected=0
        for order,i,current,text,ctx,target in sorted(candidates):
            ch=digest(ctx.encode())
            th=digest(text.encode())
            if ch in used_ctx or th in used_text:
                continue
            used_ctx.add(ch)
            used_text.add(th)
            result.append({"corpus":corpus,"source_row":i,"article_title_row":current,"order_sha256":order,
                           "context_sha256":ch,"text_sha256":th,"target_sha256":digest((" "+target).encode())})
            private.append(ctx)
            selected+=1
            if selected==2:
                break
        if selected!=2:
            raise ValueError("Insufficient eligible documents")
    return {"protocol_commit":"097a6ade97284006d2866f6aa43da518b2b8a183",
            "protocol_sha256":digest((HERE/"PROTOCOL.md").read_bytes()),
            "input_inventory_sha256":{"external":digest(first),"publisher":digest(second)},
            "source_sha256":parquet,"documents":result},private


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lambada",type=Path,default=BASE/"external-tasks/lambada.parquet")
    p.add_argument("--wiki",type=Path,default=BASE/"publisher-transfer/wiki.parquet")
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    doc,_=select(a.lambada,a.wiki)
    path=HERE/"document-lock.json"
    encoded=canonical(doc)
    if a.write:
        with path.open("xb") as f:
            f.write(encoded)
    elif path.read_bytes()!=encoded:
        raise ValueError("Registered document selection differs")
    print(digest(encoded),[(r["corpus"],r["source_row"],r["article_title_row"]) for r in doc["documents"]])
