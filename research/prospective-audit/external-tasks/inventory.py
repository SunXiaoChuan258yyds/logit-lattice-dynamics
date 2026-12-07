"""Freeze publisher metadata, the two four-bit K variants and the LAMBADA test frame. No inference."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import requests

HERE=Path(__file__).resolve().parent
FAMILIES={"danube":("h2oai/h2o-danube3-500m-base","h2o-danube3-500m-base","1803e3f9ecba1ab5deb2d9354f932a2eb349840e","7ce8724708fb8b65805e1d7fa563164f328ff090"),
          "olmo":("allenai/OLMo-1B-hf","OLMo-1B-hf","5c66394b0f8d4eab971b357315c480e0f116e6e6","f0c0606a43f6d54643d4016868cf0a92e37855b8")}
DATA="900124bf3b8235c6daf21033af9948b3f07346c4"
PARQUET="99d8a9e54cda761c6340ddd4fa6feda7f846ffb0e716afa52968dea75495eea7"
HARNESS="d6de81643928d653435c431bae19945d41d32520"
QUANT="845648f8a0a74c018feeb2209df046b16cb7522a"


def sha(data):return hashlib.sha256(data).hexdigest()


def main(work,proxy):
    work.mkdir(parents=True,exist_ok=True)
    def get(url):
        r=requests.get(url,proxies={"https":proxy} if proxy else None,timeout=(20,45));r.raise_for_status();return r.content
    def release(t):
        family,style,repo,revision=t
        j=json.loads(get(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"))
        assert j["sha"]==revision
        rows=[]
        for f in j["siblings"]:
            name=f["rfilename"]; selected=None
            for fmt in ("Q4_K_S","Q4_K_M"):
                if name.lower().endswith(("-" if style=="i1" else ".")+fmt.lower()+".gguf"):
                    selected=fmt
            if style=="static" and name.lower().endswith(".f16.gguf"):selected="F16"
            rows.append({"file":name,"bytes":f["size"],"sha256":(f.get("lfs") or {}).get("sha256"),"git_blob":f.get("blobId"),
                         "role":"teacher" if selected=="F16" else "candidate" if selected else "out-of-frame",
                         "format":selected,"id":(family+"-"+("teacher" if selected=="F16" else style+"-"+selected.lower().replace("_","-"))) if selected else None})
        return {"family":family,"recipe":style,"repo":repo,"revision":revision,"files":rows}
    specs=[(k,s,"mradermacher/"+f[1]+("-i1" if s=="i1" else "")+"-GGUF",f[3 if s=="i1" else 2]) for k,f in FAMILIES.items() for s in ("static","i1")]
    src=f"https://huggingface.co/datasets/EleutherAI/lambada_openai/resolve/{DATA}/default/test/default.parquet"
    parquet=work/"lambada.parquet"
    if not parquet.exists():parquet.write_bytes(get(src))
    assert sha(parquet.read_bytes())==PARQUET
    texts=pq.read_table(parquet,columns=["text"])["text"].to_pylist()
    docs=[]
    for j in range(96):
        index=(2*j+1)*len(texts)//192; text=texts[index];ctx,word=text.rsplit(" ",1)
        assert ctx and word
        docs.append({"index":index,"panel":j//12+1,"text_sha256":sha(text.encode()),"context_sha256":sha(ctx.encode()),
                     "target_sha256":sha((" "+word).encode())})
    with ThreadPoolExecutor(4) as pool:releases=list(pool.map(release,specs))
    for fam in FAMILIES:
        for fmt in ("Q4_K_S","Q4_K_M"):
            assert len([f for r in releases if r["family"]==fam for f in r["files"] if f["format"]==fmt])==2
    yaml=f"https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/{HARNESS}/lm_eval/tasks/lambada/lambada_openai.yaml"
    quant=f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{QUANT}/tools/quantize/quantize.cpp"
    qual=get(quant)
    record={"base_models":{k:v[0] for k,v in FAMILIES.items()},"catalogs":releases,
            "quantizer":{"source":quant,"sha256":sha(qual),"aliases":{"Q4_K":"Q4_K_M"}},
            "dataset":{"repo":"EleutherAI/lambada_openai","split":"default/test","revision":DATA,"url":src,"sha256":PARQUET,
                       "source_rows":len(texts),"harness":yaml,"harness_sha256":sha(get(yaml)),"documents":docs}}
    (HERE/"inputs.json").write_bytes((json.dumps(record,indent=2,ensure_ascii=False)+"\n").encode())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--work",required=True,type=Path);p.add_argument("--proxy")
    a=p.parse_args();main(a.work,a.proxy)

