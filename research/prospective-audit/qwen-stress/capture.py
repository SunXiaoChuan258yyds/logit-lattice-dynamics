"""Prepare fixed Qwen inputs, capture six GGUF files once, or produce separate packets."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent
ROOT = AUDIT.parents[1]
sys.path.insert(0, str(ROOT/"experiments"))
from rank_native_api import Model, Runtime
from rank_native_gguf import digest_file

SOURCE = ROOT/"experiments/market_sources.json"
ARTICLES = AUDIT/"transfer/articles.json"
FAMILY = "qwen3.5-0.8b"
WIDTH = 248320
POSITIONS = [64,80,96,112]
NAMES = ["artemis","importance","rom","static","unsloth"]


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    data = (json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"Existing evidence differs: {path}")
    path.write_bytes(data)


def validate(condition, msg):
    if not condition:
        raise ValueError(msg)


def token_hash(seq):
    return hashlib.sha256(np.asarray(seq,dtype="<i4").tobytes()).hexdigest()


def texts_for(parquet_file, source, chosen):
    import pyarrow.parquet as pq
    validate(digest_file(parquet_file)==source["source_sha256"],"Pinned SimpleWiki parquet differs")
    wanted = {a["id"]:a["text_sha256"] for a in chosen}
    texts = {}
    for batch in pq.ParquetFile(parquet_file).iter_batches(batch_size=512,columns=["id","text"]):
        for article in batch.to_pylist():
            doc = str(article["id"])
            if doc in wanted:
                text = article["text"]
                validate(doc not in texts and hashlib.sha256(text.encode()).hexdigest()==wanted[doc],"Duplicate or mismatched text")
                texts[doc] = text
    validate(texts.keys()==wanted.keys(),"Missing fixed article")
    return texts


def prepare(args):
    inventory = read(SOURCE)
    source = read(ARTICLES)
    validate(digest_file(ARTICLES)=="4d01d936a9a25368898a166df22d19919ad9dede9a963896d6a3952636553c9e","Wrong prior 128-article manifest")
    chosen = source["articles"][:24]
    validate(len(source["articles"])==128 and len({r["id"] for r in chosen})==24,"Invalid 24 fixed IDs")
    validate(inventory["width"]==WIDTH and set(inventory["models"])=={"control",*NAMES},"Prior Qwen inventory changed")
    texts = texts_for(args.parquet,source,chosen)
    runtime = Runtime(args.dll)
    models = {}
    canonical = None
    # Each vocabulary is loaded without an inference context; no model output is requested.
    for tag in ["control",*NAMES]:
        repo,rev,upstream,size,sha = inventory["models"][tag]
        path = args.weights/(tag+".gguf")
        validate(path.stat().st_size==size and digest_file(path)==sha, f"Wrong GGUF: {tag}")
        with ExitStack() as cleanup:
            options = runtime.model_default_params()
            options.vocab_only = True
            options.n_gpu_layers = 0
            handle = runtime.model_load_from_file(os.fsencode(path.resolve()),options)
            validate(bool(handle),f"Vocabulary load failed: {tag}")
            cleanup.callback(runtime.model_free,handle)
            vocab = runtime.model_get_vocab(handle)
            validate(runtime.vocab_n_tokens(vocab)==WIDTH,"Native output width differs")
            tokenizer = SimpleNamespace(api=runtime,vocab=vocab)
            seqs = [Model.tokens(tokenizer,texts[r["id"]])[:128] for r in chosen]
        validate(all(len(seq)==128 for seq in seqs),"A fixed article is short; no substitution allowed")
        if canonical is None:
            canonical = seqs
        validate(canonical==seqs,f"Token prefix disagreement: {tag}")
        name = "teacher" if tag=="control" else tag
        models[name] = {"key":tag,"repo":repo,"revision":rev,"upstream_filename":upstream,"bytes":size,"sha256":sha}
    articles = [{**{k:r[k] for k in ("id","title","source_url","text_sha256")},
                 "token_prefix_sha256":token_hash(seq)} for r,seq in zip(chosen,canonical)]
    validate(len({r["token_prefix_sha256"] for r in articles})==24,"Repeated Qwen prefix")
    args.work.mkdir(parents=True,exist_ok=True)
    token_file = args.work/"private-tokens.npy"
    if token_file.exists():
        validate(np.array_equal(np.load(token_file,allow_pickle=False),canonical),"Private tokens differ")
    else:
        np.save(token_file,np.asarray(canonical,dtype="<i4"),allow_pickle=False)
    manifest = {"family":FAMILY,"selection":"first 24 of transfer/articles.json in its original order",
                "source_article_manifest_sha256":digest_file(ARTICLES),"source_revision":source["source_revision"],
                "source_url":source["source_url"],"source_sha256":source["source_sha256"],"attribution":source["attribution"],
                "runtime_sha256":digest_file(args.dll/"llama.dll"),"inventory_sha256":digest_file(SOURCE),
                "native_width":WIDTH,"original_token_id_analysis_width":inventory["valid"],"tokens_per_article":128,
                "positions":POSITIONS,"threads":4,"models":models,"articles":articles}
    save(args.manifest,manifest)
    print(f"Sealed {len(articles)} vocabulary-only prefixes and six full GGUF SHA-256s; manifest {digest_file(args.manifest)}")


def git_seal(rev, manifest):
    files = [manifest,HERE/"PROTOCOL.md",HERE/"capture.py",HERE/"evaluate.py",SOURCE,ARTICLES,
             AUDIT/"predict.py",AUDIT/"released_readers.py",AUDIT/"native/panel_writer.py",
             AUDIT/"native/panel_reader.py",AUDIT/"native/native_intervals.py",AUDIT/"native/panel_io.py",
             AUDIT/"native/progressive.py",AUDIT/"native/certify_native.py",ROOT/"experiments/market_score.py",
             ROOT/"experiments/market_capture.py",ROOT/"experiments/rank_native_api.py",ROOT/"experiments/rank_native_gguf.py",
             ROOT/"experiments/rank_consumer.py",ROOT/"experiments/verified_storage.py",ROOT/"experiments/paired_reference.py"]
    for path in files:
        relative = path.resolve().relative_to(ROOT).as_posix()
        cmd = ["git","-C",str(ROOT)]
        stored = subprocess.check_output([*cmd,"rev-parse",f"{rev}:{relative}"],text=True).strip()
        actual = subprocess.check_output([*cmd,"hash-object","--path="+relative,str(path)],text=True).strip()
        validate(actual==stored,"Working file differs from seal: "+relative)


def capture(args):
    git_seal(args.seal,args.manifest)
    manifest = read(args.manifest)
    validate(manifest["family"]==FAMILY and manifest["positions"]==POSITIONS and manifest["native_width"]==WIDTH,"Study metadata changed")
    validate(digest_file(args.dll/"llama.dll")==manifest["runtime_sha256"],"CPU runtime changed")
    docs = manifest["articles"]
    seqs = np.load(args.work/"private-tokens.npy",allow_pickle=False)
    validate(seqs.dtype.str=="<i4" and seqs.shape==(24,128) and all(token_hash(seq)==r["token_prefix_sha256"]
             for seq,r in zip(seqs,docs)),"Private token matrix differs from the registered manifest")
    folder = args.work/"capture"
    folder.mkdir(parents=True,exist_ok=True)
    stored = manifest["models"]
    meta = {"family":FAMILY,"names":NAMES,"valid":WIDTH,"positions":POSITIONS,"tokenizer_input_rows":24,
            "threads":4,"backend":"cpu","context":128,"runtime_sha256":manifest["runtime_sha256"],
            "manifest_sha256":digest_file(args.manifest),"distinct_tensor_candidates":{n:stored[n]["sha256"] for n in NAMES},
            "teacher_gguf_sha256":stored["teacher"]["sha256"],
            "rows":[{"corpus":"simplewiki","id":r["id"],"position":j} for r in docs for j in POSITIONS]}
    save(folder/"meta.json",meta)
    runtime = Runtime(args.dll)
    for name in ["teacher",*NAMES]:
        info = stored[name]
        weight = args.weights/(info["key"]+".gguf")
        validate(weight.stat().st_size==info["bytes"] and digest_file(weight)==info["sha256"],"Incorrect GGUF: "+name)
        dest,receipt = folder/(name+".npy"),folder/(name+"-capture.json")
        if dest.exists() or receipt.exists():
            validate(dest.exists() and receipt.exists(),"Incomplete prior capture: "+name)
            old = read(receipt)
            validate(old["array_sha256"]==digest_file(dest) and old["gguf_sha256"]==info["sha256"]
                     and old["meta_sha256"]==digest_file(folder/"meta.json"),"Existing capture differs")
            continue
        part = folder/(name+".partial.npy")
        validate(not part.exists(),"Unfinished forward pass: "+name)
        start = time.perf_counter()
        model = Model(runtime,weight,threads=4,context_size=128,embeddings=False)
        try:
            validate(model.v==WIDTH,"Unexpected native output width")
            out = np.lib.format.open_memmap(part,mode="w+",dtype="<f4",shape=(96,WIDTH))
            for i,seq in enumerate(seqs):
                z,_ = model.decode(seq,[j+1 for j in POSITIONS])
                validate(z.shape==(4,WIDTH) and np.isfinite(z).all(),"Nonfinite or incomplete model output")
                out[4*i:4*i+4] = z
            out.flush()
            del out
        finally:
            model.close()
        part.replace(dest)
        save(receipt,{"model":name,"gguf_sha256":info["sha256"],"meta_sha256":digest_file(folder/"meta.json"),
                      "array_sha256":digest_file(dest),"articles":24,"input_tokens":3072,"queried_positions":96,
                      "seconds":round(time.perf_counter()-start,4),"git_seal":args.seal})
        print(name,"24 articles, 96 positions",flush=True)


def pack(args):
    git_seal(args.seal,args.manifest)
    sys.path.insert(0,str(AUDIT))
    sys.path.insert(0,str(AUDIT/"native"))
    from market_score import certificate_packet
    from panel_writer import write
    from released_readers import write_packet
    from panel_io import digest
    folder = args.work/"capture"
    meta = read(folder/"meta.json")
    validate(meta["manifest_sha256"]==digest_file(args.manifest),"Capture input seal differs")
    teacher = folder/"teacher.npy"
    teacher_sha = digest(teacher)
    validate(teacher_sha==read(folder/"teacher-capture.json")["array_sha256"],"Teacher array receipt changed")
    array = np.load(teacher,mmap_mode="r",allow_pickle=False)
    validate(array.shape==(96,WIDTH) and array.dtype.str=="<f4","Teacher array shape")
    with (folder/"head512.bin").open("wb") as stream:
        for z in array:
            stream.write(certificate_packet(z,512).tobytes())
    write(folder/"meta.json",teacher,WIDTH,args.work/"native")
    qeval = args.work/"qeval128.bin"
    write_packet(array,"qeval",128,qeval,args.qeval_source)
    save(args.work/"packet-receipt.json",{"teacher_sha256":teacher_sha,"meta_sha256":digest(folder/"meta.json"),
         "strict_top512_sha256":digest(folder/"head512.bin"),"qeval128_sha256":digest(qeval),
         "qeval_source_sha256":digest(args.qeval_source),"native_manifest_sha256":digest(args.work/"native/packet-manifest.json")})
    print("Produced strict, progressive and qeval teacher packets")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    for name,func,fields in [("prepare",prepare,("parquet","weights","dll")),
                             ("capture",capture,("weights","dll")),("pack",pack,("qeval-source",))]:
        p = sub.add_parser(name)
        for k in ("manifest","work",*fields):
            p.add_argument("--"+k,type=Path,required=True)
        if name!="prepare":
            p.add_argument("--seal",required=True)
        p.set_defaults(func=func)
    args = parser.parse_args()
    args.func(args)
