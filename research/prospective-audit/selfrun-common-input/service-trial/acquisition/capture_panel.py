"""Bind tokenizer frames without evaluating weights, then capture each separately locked stage."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

from sources import CAPTURES, HERE, ROOT, STUDY, TRIAL, WEIGHTS, WORK, read, save, sha
import live_worker as native

sys.path.insert(0, str(STUDY))
import capture

FAMILY = "gemma270"
REGISTRATION = "ab04696274d202a4fc8ce19fc82e6451434c62e1"
LLAMA = "003d86c9d40d9fb344d46de8265fd2ad64dbe2dd9e3661e1a0970e4c72675171"


def locked(path, rev):
    if not rev:
        raise ValueError(f"Commit required for {path.name}")
    subprocess.run(["git","-C",str(ROOT),"merge-base","--is-ancestor",rev,"HEAD"],check=True)
    rel = path.relative_to(ROOT).as_posix()
    frozen = subprocess.check_output(["git","-C",str(ROOT),"show",rev+":"+rel])
    if frozen.replace(b"\r\n",b"\n") != path.read_bytes().replace(b"\r\n",b"\n"):
        raise ValueError(f"Commit binding failed for {rel}")


def file_layout(path):
    # Hash each tokenizer key including its typed, length-prefixed original bytes.
    # The data section excludes GGUF metadata. Its digest distinguishes any files
    # whose stored tensor bytes differ even when full GGUF lengths coincide.
    fmt = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
    tokhash = hashlib.sha256()
    shapes, types = {}, Counter()
    with path.open("rb") as f:
        def num(typ):
            return struct.unpack("<"+typ, f.read(struct.calcsize("<"+typ)))[0]
        def string():
            return f.read(num("Q")).decode()
        def val(t):
            if t == 8:
                return string()
            if t == 9:
                child, n = num("I"), num("Q")
                if child == 8:
                    for _ in range(n):
                        f.seek(num("Q"),1)
                else:
                    f.seek(n*struct.calcsize("<"+fmt[child]),1)
                return None
            return num(fmt[t])
        if f.read(4) != b"GGUF" or num("I") != 3:
            raise ValueError("Expected GGUF v3")
        tensors, fields = num("Q"),num("Q")
        info = {}
        for _ in range(fields):
            start = f.tell()
            key = string()
            value = val(num("I"))
            if key in ("general.architecture","general.file_type","general.alignment"):
                info[key] = value
            if key.startswith("tokenizer."):
                end = f.tell()
                f.seek(start)
                tokhash.update(f.read(end-start))
        for _ in range(tensors):
            name = string()
            dims = [num("Q") for _ in range(num("I"))]
            shapes[name] = dims
            types[num("I")] += 1
            num("Q")
        alignment = info.get("general.alignment",32)
        tensor_start = ((f.tell()+alignment-1)//alignment)*alignment
        f.seek(tensor_start)
        payload = hashlib.sha256()
        for chunk in iter(lambda:f.read(4 << 20),b""):
            payload.update(chunk)
    return dict(architecture=info["general.architecture"],tensor_count=tensors,
                shapes_sha256=hashlib.sha256(json.dumps(shapes,sort_keys=True).encode()).hexdigest(),
                tokenizer_keys_sha256=tokhash.hexdigest(),data_section_sha256=payload.hexdigest(),
                tensor_types_by_id={str(k):v for k,v in sorted(types.items())},
                data_section_bytes=path.stat().st_size-tensor_start)


def raw_docs():
    sources = read(HERE/"sources.json")
    p = WORK/"documents.json"
    if sha(p) != sources["documents_sha256"] or read(p) != sources["documents"]:
        raise ValueError("Corpus binding failed")
    return sources, sources["documents"]


def frame():
    sources,docs = raw_docs()
    if sha(native.BIN/"llama.dll") != LLAMA:
        raise ValueError("Wrong native DLL")
    capture.VOCAB[FAMILY] = native.VOCABULARY
    CAPTURES.mkdir(parents=True,exist_ok=True)
    rt = native.Runtime(native.BIN)
    layouts = {}
    ref = None
    for name in native.ALIASES:
        path = WEIGHTS/(name+".gguf")
        obj = sources["objects"][name]
        if path.stat().st_size != obj["size"] or sha(path) != obj["sha256"]:
            raise ValueError("Weight binding failed for "+name)
        layouts[name] = file_layout(path)
        params = rt.model_default_params()
        params.vocab_only = True
        params.n_gpu_layers = 0
        handle = rt.model_load_from_file(os.fsencode(path.resolve()),params)
        if not handle:
            raise ValueError("Cannot open vocabulary for "+name)
        try:
            # Only the native tokenizer and token lookup APIs are called in this stage.
            m = native.Model.__new__(native.Model)
            m.api, m.model = rt, handle
            m.vocab = rt.model_get_vocab(handle)
            m.v = rt.vocab_n_tokens(m.vocab)
            if m.v != native.VOCABULARY:
                raise ValueError(f"Unexpected vocabulary width {m.v}")
            one = capture.input_rows(m,docs,FAMILY,sources["documents_sha256"])
        finally:
            rt.model_free(handle)
        if ref is None:
            ref = one
        elif ref != one:
            raise ValueError("Frozen tokenization differs for "+name)
    for key in ("architecture","tensor_count","shapes_sha256","tokenizer_keys_sha256"):
        if len({x[key] for x in layouts.values()}) != 1:
            raise ValueError("Cross-object mismatch for "+key)
    if len({x["data_section_sha256"] for x in layouts.values()}) != len(layouts):
        raise ValueError("Duplicated model tensor data")
    save(HERE/"rows.json",ref)
    save(CAPTURES/"rows.json",ref)
    binaries = {p.name:sha(p) for p in sorted(native.BIN.glob("*.dll"))
                if p.name == "llama.dll" or p.name == "libomp.dll" or p.name.startswith("ggml")}
    save(HERE/"tokenizer-audit.json",dict(registration=REGISTRATION,layouts=layouts,
         rows_sha256=sha(HERE/"rows.json"),sources_sha256=sha(HERE/"sources.json"),
         weights={a:o["sha256"] for a,o in sources["objects"].items()},
         native_binding_sha256=sha(ROOT/"experiments/rank_native_api.py"),
         runtime_version="b13032",runtime_binaries=binaries,vocabulary_only=True,
         context_size=max(64,max(len(d["text"].encode()) for d in docs)+16)))


def perform(name,input_lock,packet_lock):
    locked(TRIAL/"PROTOCOL.md",REGISTRATION)
    for target in ("sources.json","rows.json","tokenizer-audit.json","capture_panel.py","live_worker.py"):
        locked(HERE/target,input_lock)
    if name != "teacher":
        locked(TRIAL/"records/seal.json",packet_lock)
    sources,docs = raw_docs()
    schema = read(HERE/"tokenizer-audit.json")
    rows = read(HERE/"rows.json")
    path = WEIGHTS/(name+".gguf")
    obj = sources["objects"][name]
    if (sha(CAPTURES/"rows.json") != schema["rows_sha256"] or sha(path) != obj["sha256"]
        or sha(native.BIN/"llama.dll") != LLAMA or schema["native_binding_sha256"] != sha(ROOT/"experiments/rank_native_api.py")):
        raise ValueError("Capture prerequisites changed")
    cap = CAPTURES/(name+"-capture.json")
    out = CAPTURES/(name+".npy")
    binding = dict(family=FAMILY,alias=name,backend="llama.cpp CPU",registration=REGISTRATION,input_lock=input_lock,
        packet_lock=packet_lock if name!="teacher" else None,rows_sha256=schema["rows_sha256"],
        documents_sha256=sources["documents_sha256"],model_sha256=obj["sha256"],weight_bytes=obj["size"],
        llama_dll_sha256=LLAMA,threads=native.NTHREADS,live_worker_sha256=sha(HERE/"live_worker.py"))
    if cap.is_file():
        result = read(cap)
        if any(result.get(k)!=v for k,v in binding.items()) or result["sha256"]!=sha(out):
            raise ValueError("Incompatible prior capture for "+name)
        return result
    import datetime as dt
    import numpy as np
    start = dt.datetime.now(dt.timezone.utc).isoformat()
    matrix, runtime = native.forward(name,rows["documents"],schema["context_size"])
    if not np.isfinite(matrix).all() or matrix.shape != (24,native.VOCABULARY) or matrix.dtype.str!="<f4":
        raise ValueError("Invalid output array")
    before = time.perf_counter()
    capture.publish(out,lambda stream:np.save(stream,matrix,allow_pickle=False))
    write_s = time.perf_counter()-before
    result = dict(binding,file=out.name,shape=list(matrix.shape),dtype=matrix.dtype.str,
                  started_utc=start,runtime=runtime,bytes=out.stat().st_size,sha256=sha(out),write_s=write_s)
    result["array_sha256"] = {name:result["sha256"]}
    save(cap,result)
    print(name,matrix.shape,result["sha256"],flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("tokenize","teacher","candidates"))
    p.add_argument("--input-lock")
    p.add_argument("--packet-lock")
    args = p.parse_args()
    if args.stage == "tokenize":
        locked(TRIAL/"PROTOCOL.md",REGISTRATION)
        frame()
    elif args.stage == "teacher":
        receipt = perform("teacher",args.input_lock,None)
        save(HERE/"teacher-capture.json",receipt)
    else:
        results = {n:perform(n,args.input_lock,args.packet_lock) for n in native.ALIASES if n!="teacher"}
        index = dict(candidates=results,rows_sha256=sha(CAPTURES/"rows.json"),
                     array_sha256={n:v["sha256"] for n,v in results.items()})
        save(CAPTURES/"candidates-capture.json",index)
        save(HERE/"candidates-capture.json",index)
