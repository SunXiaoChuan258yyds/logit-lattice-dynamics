"""CPU-only, reproducible first-position capture and post-lock QA decoding."""
import argparse
import ctypes as C
import json
import os
import subprocess
import sys
import time

import numpy as np

from inputs import BASE, FAMILIES, HERE, PUBS, ROOT, WORK, read, save, sha

sys.path.insert(0, str(ROOT/"experiments"))
from rank_native_api import Batch, Model, Runtime
sys.path.insert(0, str(HERE.parent))
from capture import lexical_digest
DLL = BASE/"native-cache/bin"
INPUT = HERE/"inputs.json"
REF = HERE.parent.parent/"publisher-transfer/preflight.json"


def git_binding(lock, name):
    rel = (HERE/name).relative_to(ROOT).as_posix()
    body = subprocess.check_output(["git", "-C", str(ROOT), "show", lock + ":" + rel])
    assert body.replace(b"\r\n", b"\n") == (HERE/name).read_bytes().replace(b"\r\n", b"\n"), name
    subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", lock, "HEAD"], check=True)


def put_npy(p, x):
    if p.exists():
        assert np.array_equal(np.load(p, allow_pickle=False), x)
        return
    tmp = p.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.save(f, x, allow_pickle=False)
    os.replace(tmp, p)


def next_row(model, token):
    ids = np.array([token], dtype=np.int32)
    mask = np.array([1], dtype=np.int8)
    batch = Batch(1, ids.ctypes.data, None, None, None, None, mask.ctypes.data)
    if model.api.decode(model.context, batch):
        raise ValueError("Incremental decode failed")
    return np.ctypeslib.as_array(model.api.get_logits_ith(model.context, -1), shape=(model.v,)).copy()


def greedy(model, first):
    eog = model.api.dll.llama_vocab_is_eog
    eog.argtypes, eog.restype = [C.c_void_p, C.c_int32], C.c_bool
    piece = model.api.dll.llama_token_to_piece
    piece.argtypes = [C.c_void_p, C.c_int32, C.c_void_p, C.c_int32, C.c_int32, C.c_bool]
    piece.restype = C.c_int32
    tokens, raw = [], bytearray()
    z = first
    end = "cap"
    for i in range(16):
        assert np.isfinite(z).all()
        idx = int(np.argmax(z))
        tokens.append(idx)
        if eog(model.vocab, idx):
            end = "eog"
            break
        buf = C.create_string_buffer(8192)
        count = piece(model.vocab, idx, buf, len(buf), 0, True)
        assert 0 <= count <= len(buf)
        raw.extend(buf.raw[:count])
        if b"\n" in raw:
            end = "newline"
            break
        if i < 15:
            z = next_row(model, idx)
    return dict(ids=tokens, raw_hex=raw.hex(), text=raw.decode("utf-8", errors="replace"),
                answer=raw.split(b"\n",1)[0].decode("utf-8", errors="replace"), stop=end)


def capture(family, stage, reg, lock, threads):
    for file in ("inputs.json","PREREG.md"):
        git_binding(reg, file)
    if stage == "task":
        git_binding(lock, "forecasts.json")
    src = read(INPUT)
    ref = read(REF)
    assert sha(DLL/"llama.dll") == ref["dll"] and not ref["families"][family]["errors"]
    rt = Runtime(DLL)
    dest = WORK/family
    dest.mkdir(parents=True, exist_ok=True)
    ordered = ("teacher", *PUBS)
    frozen = None
    for name in ordered:
        key = family+"-"+name
        fp = BASE/"publisher-transfer/weights"/(key+".gguf")
        weight = src["weights"][key]
        assert sha(fp) == weight["sha256"] == ref["files"][key]["sha256"] and fp.stat().st_size == weight["bytes"]
        t = time.perf_counter()
        start = time.time()
        temp = src["rows"]
        # Tokenize before choosing an exact context allocation. No prompt truncation.
        vocabopt = rt.model_default_params()
        vocabopt.vocab_only = True
        vocabopt.n_gpu_layers = 0
        handle = rt.model_load_from_file(os.fsencode(fp), vocabopt)
        if not handle:
            raise ValueError("Vocabulary-only load failed")
        try:
            from types import SimpleNamespace
            helper = SimpleNamespace(api=rt, vocab=rt.model_get_vocab(handle))
            helper.v = rt.vocab_n_tokens(helper.vocab)
            docs = [dict(id=x["id"], title=x["title"], prompt_ids=Model.tokens(helper,x["prompt"]),
                         target_ids=Model.tokens(helper," "+x["answers"][0]["text"])) for x in temp]
            info = dict(family=family, width=helper.v, vocab_sha256=lexical_digest(helper), documents=docs,
                        rows=[dict(row=i, doc=x["id"],position0=len(x["prompt_ids"])-1,target_id=x["target_ids"][0]) for i,x in enumerate(docs)])
        finally:
            rt.model_free(handle)
        if frozen is None:
            frozen = info
        assert info == frozen
        save(dest/"rows.json", frozen)
        context = max(len(x["prompt_ids"])+max(16,len(x["target_ids"])) for x in docs)
        recfile = dest/(name+"-"+stage+".json")
        bind = dict(name=name,weight_sha256=sha(fp),weight_bytes=fp.stat().st_size, rows_sha256=sha(dest/"rows.json"),
                    inputs_sha256=sha(INPUT), registration=reg, forecast_lock=lock, llama_dll_sha256=ref["dll"],
                    threads=threads, context=context, script_sha256=sha(HERE/"capture_qa.py"), stage=stage)
        if recfile.exists():
            old=read(recfile)
            assert all(old[k]==v for k,v in bind.items())
            if stage=="first":
                assert old["first_logits_sha256"]==sha(dest/(name+".npy"))
            else:
                assert old["raw_task_sha256"]==sha(dest/(name+"-raw.json")) and old["gold_logits_sha256"]==sha(dest/(name+"-gold.npy"))
            continue
        model = Model(rt, fp, threads=threads, context_size=context, embeddings=False)
        first_rows, gold_rows, task = [], [], []
        try:
            for i,x in enumerate(docs):
                ids = x["prompt_ids"]
                z = model.decode(ids,[len(ids)])[0][0]
                assert z.dtype.str == "<f4" and np.isfinite(z).all()
                first_rows.append(z)
                if stage == "task":
                    result = greedy(model,z)
                    targets = x["target_ids"]
                    continuation = ids + targets[:-1]
                    if len(targets)>1:
                        remaining = model.decode(continuation,list(range(len(ids)+1,len(continuation)+1)))[0]
                        assert np.isfinite(remaining).all()
                        gold_rows.extend(remaining)
                    task.append(dict(id=x["id"],greedy=result,target_ids=targets))
        finally:
            model.close()
        first = np.stack(first_rows)
        if stage == "first":
            put_npy(dest/(name+".npy"),first)
            extra = dict(first_logits_sha256=sha(dest/(name+".npy")))
        else:
            assert np.array_equal(np.load(dest/(name+".npy"),allow_pickle=False),first)
            put_npy(dest/(name+"-gold.npy"),np.stack(gold_rows) if gold_rows else np.empty((0,first.shape[1]),dtype="<f4"))
            save(dest/(name+"-raw.json"),task)
            extra = dict(gold_logits_sha256=sha(dest/(name+"-gold.npy")),raw_task_sha256=sha(dest/(name+"-raw.json")))
        save(recfile,dict(**bind,**extra, started_epoch_utc=start,seconds=time.perf_counter()-t))
        print(family,name,stage,round(time.perf_counter()-t,1),flush=True)
    if stage=="first":
        for group, names in (("teacher",["teacher"]),("candidates",list(PUBS))):
            save(dest/(group+"-capture.json"),dict(rows_sha256=sha(dest/"rows.json"),
                array_sha256={n:sha(dest/(n+".npy")) for n in names}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("stage",choices=("first","task"))
    p.add_argument("--registration",required=True)
    p.add_argument("--lock")
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    capture(a.family,a.stage,a.registration,a.lock,a.threads)
