"""Compare the locked texts with token-only historical inputs in the historical tokenizer."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"experiments"))
from rank_native_api import Runtime, Model


def grams(ids):
    return {tuple(ids[j:j+32]) for j in range(len(ids)-31)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("dll","old-weight","corpus","capture","out"):
        parser.add_argument("--"+field,required=True,type=Path)
    parser.add_argument("--old",nargs="+",type=Path,required=True)
    a=parser.parse_args()
    inputs={row["id"]:row for group in json.loads(a.corpus.read_bytes()).values() for row in group["documents"]}
    locked=json.loads((a.capture/"token-panel.json").read_bytes())
    old={}
    for f in a.old:
        for row in json.loads(f.read_bytes())["cases"]:
            old[f.name+"/"+row["id"]]=grams(row["token_ids"][:128])
    model=Model(Runtime(a.dll),a.old_weight,threads=2,context_size=128,embeddings=False)
    pairs=[]
    try:
        for doc in locked:
            row=inputs[doc["id"]]
            if hashlib.sha256(row["text"].encode()).hexdigest()!=doc["text_sha256"]:
                raise ValueError("Locked text differs")
            now=grams(model.tokens(row["text"])[:128])
            for id0,oldset in old.items():
                if now&oldset:pairs.append([row["id"],id0,len(now&oldset)])
    finally:
        model.close()
    data={"novel_docs":len(locked),"historical_records":len(old),"wordpiece_span":32,
          "prefix_tokens":128,"old_files_sha256":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in a.old},
          "matched_pairs":pairs}
    a.out.write_bytes((json.dumps(data,indent=2)+"\n").encode())
