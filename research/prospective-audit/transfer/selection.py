"""Select and hash the 128 external documents using vocabularies only."""
import argparse
import hashlib
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as parquet

AUDIT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(AUDIT))
import corpus
from rank_native_api import Model, Runtime
from rank_native_gguf import digest_file

FAMILIES=("pythia-160m","granite-4.0-350m")
CHOICES=dict(zip(FAMILIES,("mradermacher-165563a1","unsloth-9a5a78f4")))
SALT="native-cache-transfer-128-v1|simplewiki|"


def token_hash(tokens):
    return hashlib.sha256(np.asarray(tokens,dtype="<i4").tobytes()).hexdigest()


def save(path,obj):
    raw=(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.read_bytes()!=raw:
        raise ValueError(f"Different sealed data already exist at {path}")
    path.write_bytes(raw)


def rows(path,columns):
    for batch in parquet.ParquetFile(path).iter_batches(batch_size=512,columns=columns):
        yield from batch.to_pylist()


def word_spans(text):
    words=text.casefold().split(None,191)[:191]
    return {" ".join(words[i:i+32]) for i in range(len(words)-31)}


def frame(path,prior):
    eligible=[]
    old_prefix={s.split(" ",3)[0]+" "+" ".join(s.split(" ",3)[1:3]) for s in prior}
    for item in rows(path,["id","text"]):
        words=item["text"].casefold().split(None,192)
        if len(words)<160:
            continue
        if any(" ".join(words[i:i+3]) in old_prefix and " ".join(words[i:i+32]) in prior
               for i in range(min(len(words)-31,160))):
            continue
        doc=str(item["id"])
        eligible.append((corpus.digest(SALT+doc),doc))
    if len(eligible)!=58770 or len({d for _,d in eligible})!=58770:
        raise ValueError(f"The frozen eligibility frame differs: {len(eligible)}")
    return sorted(eligible)


def load_old(captures,old_sources):
    originals=json.loads(old_sources.read_bytes())
    lookup={(tag,r["id"]):r for tag,desc in originals.items() for r in desc["documents"]}
    excluded=set()
    spans=set()
    prefixes={}
    receipts={}
    for family in FAMILIES:
        f=captures/family/"token-panel.json"
        meta_file=captures/family/"meta.json"
        meta=json.loads(meta_file.read_bytes())
        docs=json.loads(f.read_bytes())
        if len(docs)!=48 or CHOICES[family] not in meta["names"]:
            raise ValueError("Existing 48-document panel or target action mismatch")
        prefixes[family]={token_hash(r["token_ids"]) for r in docs}
        for r in docs:
            ref=lookup[r["corpus"],r["id"]]
            if corpus.digest(ref["text"])!=r["text_sha256"]:
                raise ValueError("Old text differs from captured source")
            if r["corpus"]=="simplewiki":
                excluded.add(r["id"])
            spans.update(word_spans(ref["text"]))
        receipts[family]={"token_panel_sha256":digest_file(f),"meta_sha256":digest_file(meta_file),
                          "weight":meta["teacher_gguf_sha256"],"names":meta["names"],"native_vocabulary":meta["valid"]}
    return excluded,spans,prefixes,receipts


def select(args):
    archive=args.sources/"simple.parquet"
    if digest_file(archive)!=corpus.MEMBERS["simple.parquet"][1]:
        raise ValueError("Simple Wikipedia snapshot digest mismatch")
    if digest_file(args.sources/"en_gum-ud-test.conllu")!=corpus.MEMBERS["en_gum-ud-test.conllu"][1]:
        raise ValueError("Prior exclusion corpus changed")
    _,prior=corpus.previous_spans(args.sources,args.old_gum_panel)
    ranked=frame(archive,prior)
    excluded,old_spans,seen,receipts=load_old(args.captures,args.old_sources)
    accepted=[]
    token_records={f:[] for f in FAMILIES}
    texts=set()
    rejected={"previous_id":0,"old_span":0,"full_text":0,"short":0,"token_prefix":0}
    runtime=Runtime(args.dll)
    with ExitStack() as cleanup:
        tokenizers={}
        for family in FAMILIES:
            path=args.library/"weights"/(receipts[family]["weight"]+".gguf")
            if digest_file(path)!=receipts[family]["weight"]:
                raise ValueError("Source vocabulary model differs")
            params=runtime.model_default_params()
            params.vocab_only=True
            params.n_gpu_layers=0
            handle=runtime.model_load_from_file(os.fsencode(path.resolve()),params)
            if not handle:
                raise RuntimeError(f"Vocabulary-only load failed: {family}")
            cleanup.callback(runtime.model_free,handle)
            tokenizers[family]=SimpleNamespace(api=runtime,vocab=runtime.model_get_vocab(handle))
        for start in range(0,len(ranked),400):
            block=ranked[start:start+400]
            want={d for _,d in block}
            byid={str(d["id"]):d for d in rows(archive,["id","text","title","url"]) if str(d["id"]) in want}
            for h,doc in block:
                r=byid[doc]
                text=r["text"]
                if doc in excluded:
                    rejected["previous_id"]+=1
                    continue
                if old_spans.intersection(word_spans(text)):
                    rejected["old_span"]+=1
                    continue
                checksum=corpus.digest(text)
                if checksum in texts:
                    rejected["full_text"]+=1
                    continue
                ids={f:Model.tokens(v,text)[:128] for f,v in tokenizers.items()}
                if any(len(v)!=128 for v in ids.values()):
                    rejected["short"]+=1
                    continue
                hashes={f:token_hash(v) for f,v in ids.items()}
                if any(hashes[f] in seen[f] for f in FAMILIES):
                    rejected["token_prefix"]+=1
                    continue
                texts.add(checksum)
                for f,v in ids.items():
                    seen[f].add(hashes[f])
                    token_records[f].append(v)
                accepted.append({"id":doc,"title":r["title"],"source_url":r["url"],
                                 "selection_sha256":h,"text_sha256":checksum,"token_prefix_sha256":hashes})
                if len(accepted)==128:
                    break
            if len(accepted)==128:
                break
    if len(accepted)!=128:
        raise ValueError("The registered external sample is incomplete")
    manifest={"corpus":"simplewiki","source_revision":corpus.WIKI_REV,"source_url":corpus.MEMBERS["simple.parquet"][0],
              "source_sha256":digest_file(archive),"attribution":"Simple English Wikipedia contributors; original article links retained",
              "eligible_frame":len(ranked),"salt":SALT,"positions":[64,80,96,112],"context":128,
              "old_gum_exclusion_panel_sha256":digest_file(args.old_gum_panel),"prior_simple_ids_excluded":len(excluded),
              "old_documents_sha256":digest_file(args.old_sources),"candidate_rejections_before_128th":rejected,
              "locked_choices":CHOICES,"original_captures":receipts,"articles":accepted}
    args.private_tokens.parent.mkdir(parents=True,exist_ok=True)
    if args.private_tokens.exists():
        with np.load(args.private_tokens,allow_pickle=False) as t:
            if any(not np.array_equal(t[f],token_records[f]) for f in FAMILIES):
                raise ValueError("The destination contains a different token sample")
    else:
        np.savez(args.private_tokens,**{f:np.asarray(v,dtype="<i4") for f,v in token_records.items()})
    save(args.manifest,manifest)
    print(json.dumps({"articles":len(accepted),"manifest_sha256":digest_file(args.manifest),"rejections":rejected}))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("sources","old-gum-panel","old-sources","captures","library","dll","manifest","private-tokens"):
        ap.add_argument("--"+key,type=Path,required=True)
    select(ap.parse_args())
