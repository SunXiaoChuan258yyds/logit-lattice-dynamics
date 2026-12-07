"""Deterministic document-only lock for the fixed-head replication."""
import hashlib
import json
from pathlib import Path
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
BASE=STUDY.parents[1].parent

def H(b):
    return hashlib.sha256(b).hexdigest()

def select():
    hist=[json.loads((STUDY/d/"inputs.json").read_bytes()) for d in ("external-tasks","publisher-transfer")]
    four=json.loads((STUDY/"head-conditioned/document-lock.json").read_bytes())["documents"]
    previously=[*four,*hist[0]["dataset"]["documents"],*hist[1]["dataset"]["documents"]]
    forbidden={k:{r.get("source_row",r.get("index")) for r in previously if r.get("corpus","lambada")==k} for k in ("wiki","lambada")}
    articles={r.get("article_title_row") for r in previously}
    used, documents, contexts=set(),[],[]
    for corpus, path, key in [("lambada",BASE/"external-tasks/lambada.parquet","dataset"),("wiki",BASE/"publisher-transfer/wiki.parquet","wiki")]:
        assert H(path.read_bytes())==hist[1][key]["sha256"]
        ranked=[]
        title=None
        for i,text in enumerate(pq.read_table(path,columns=["text"])["text"].to_pylist()):
            current=None
            if corpus=="wiki":
                words=text.split()
                if len(words)>2 and words[0]==words[-1]=="=" and words[1]!="=":
                    title=i
                    continue
                if title is None or len(words)<40 or words[0]=="=":
                    continue
                current,title=title,None
                if current in articles:continue
                text=" ".join(words[:33])
            if i in forbidden[corpus] or " " not in text:continue
            c,t=text.rsplit(" ",1)
            if not c.strip() or not t.strip():continue
            priority=H(f"shared-head-holdout-v2|{corpus}|{i}".encode("ascii"))
            ranked.append((priority,i,current,c,t,text))
        picked=0
        for priority,i,current,c,t,text in sorted(ranked):
            ch,th=H(c.encode()),H(text.encode())
            if ch in used or th in used:continue
            used.update((ch,th));contexts.append(c)
            documents.append(dict(corpus=corpus,source_row=i,article_title_row=current,order_sha256=priority,
                                  context_sha256=ch,text_sha256=th,target_sha256=H((" "+t).encode())))
            picked+=1
            if picked==2:break
        assert picked==2
    return documents,contexts

if __name__=="__main__":
    docs,_=select()
    print(json.dumps(docs,indent=2))
