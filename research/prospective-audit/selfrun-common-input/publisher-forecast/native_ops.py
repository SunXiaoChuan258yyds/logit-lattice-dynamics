"""Bind released tensors and tokenizer IDs, then capture selected logits on CPU."""
import argparse
import os
from pathlib import Path
import sys
import time

from assets import HERE, RAW, ROOT, STUDY, digest, read, save

REG = "5c6e8c8"
BIN = ROOT.parent/"native-cache/bin"
DLL = "003d86c9d40d9fb344d46de8265fd2ad64dbe2dd9e3661e1a0970e4c72675171"
sys.path.insert(0,str(ROOT/"experiments"))
sys.path.insert(0,str(STUDY.parent/"assets"))
sys.path.insert(0,str(STUDY))
sys.path.insert(0,str(STUDY/"heldout-layout"))
import audit_weights
import capture
from inputs import binding
from rank_native_api import Model, Runtime, np

# k-quant tools can mix Q types. Additional GGML block sizes, if present.
audit_weights.BLOCK.update({16:(256,66),17:(256,74),18:(256,98),19:(256,50),
                            20:(32,18),21:(256,110),22:(256,82),23:(256,136),29:(256,56)})


def weight(fam, name):
    obj = read(HERE/"sources.json")["models"][fam]["objects"][name]
    return RAW/"weights"/(obj["sha256"]+".gguf")


def stagefile(fam, name):
    return RAW/fam/(name+".npy")


def menus(fam):
    frame = read(HERE/"frame.json")[fam]
    signatures = {a:o["named_sha256"] for a,o in frame["models"].items()}
    return {a+"/"+b:(a,b) for a,b in [("I0","P0"),("I1","P1"),("I0","I1"),("P0","P1")]
            if signatures[a] != signatures[b]}


def frame():
    binding(HERE/"sources.json",REG)
    binding(HERE/"PROTOCOL.md",REG)
    assert digest(BIN/"llama.dll") == DLL
    rt, sources = Runtime(BIN), read(HERE/"sources.json")
    result = {}
    docs = sources["documents"]
    for fam, famdata in sources["models"].items():
        ref, shapes, layouts = None, None, {}
        for name, obj in famdata["objects"].items():
            path = weight(fam, name)
            assert digest(path) == obj["sha256"] and path.stat().st_size == obj["size"]
            sig, tensors, metadata = audit_weights.inspect(path)
            shape = audit_weights.h(audit_weights.canonical({k:v["shape"] for k,v in tensors.items()}))
            if shapes is not None:
                assert shape == shapes
            shapes = shape
            arch = metadata["general.architecture"]
            config = {k:v for k,v in metadata.items() if k.startswith(arch+".")}
            layouts[name] = dict(named_sha256=sig, shapes_sha256=shape, architecture=arch,
                                 graph=config, n_tensors=len(tensors), file_sha256=digest(path))
            prm = rt.model_default_params()
            prm.n_gpu_layers, prm.vocab_only = 0, True
            handle = rt.model_load_from_file(os.fsencode(path.resolve()),prm)
            assert handle
            try:
                m = Model.__new__(Model)
                m.model, m.api = handle, rt
                m.vocab = rt.model_get_vocab(handle)
                m.v = rt.vocab_n_tokens(m.vocab)
                capture.VOCAB[fam] = m.v
                info = capture.input_rows(m, docs, fam, audit_weights.h(audit_weights.canonical(docs)))
            finally:
                rt.model_free(handle)
            if ref is not None:
                assert info == ref, (fam,name,"vocabulary, input tokens or frame mismatch")
            ref = info
        assert len({x["architecture"] for x in layouts.values()}) == 1
        result[fam] = dict(models=layouts, rows=ref, context=128, llama_dll=DLL,
                           binaries={p.name:digest(p) for p in sorted(BIN.glob("*.dll"))})
        assert max(len(d["token_ids"]) for d in ref["documents"]) <= 128
    save(HERE/"frame.json",result)


def forward(rt, path, documents, context):
    start = time.perf_counter()
    model = Model(rt,path,threads=4,context_size=context,embeddings=False,gpu_layers=0)
    load_s = time.perf_counter()-start
    times, chunks = [], []
    try:
        for doc in documents:
            begin = time.perf_counter()
            z, _ = model.decode(doc["token_ids"], [i+1 for i in doc["positions0"]])
            times.append(time.perf_counter()-begin)
            chunks.append(z)
    finally:
        model.close()
    logits = np.concatenate(chunks)
    assert np.isfinite(logits).all() and logits.dtype.str == "<f4"
    return logits, dict(load_s=load_s, decode_s=times, total_s=time.perf_counter()-start)


def capture_set(who, lock, output=None):
    binding(HERE/"frame.json",lock)
    if who != "teacher":
        binding(HERE/"prediction.json",lock)
    rt = Runtime(BIN)
    result = {}
    for fam, frame_ in read(HERE/"frame.json").items():
        result[fam] = {}
        for name in (["teacher"] if who == "teacher" else ["I0","I1","P0","P1"]):
            path = weight(fam,name)
            assert digest(path) == frame_["models"][name]["file_sha256"]
            z, timing = forward(rt,path,frame_["rows"]["documents"],frame_["context"])
            dest = stagefile(fam,name)
            dest.parent.mkdir(exist_ok=True,parents=True)
            if dest.exists():
                assert np.array_equal(np.load(dest),z)
            else:
                np.save(dest,z,allow_pickle=False)
            result[fam][name] = dict(shape=list(z.shape), sha256=digest(dest), native=timing)
    save(output or HERE/(who+"-capture.json"),result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["frame","teacher","candidates"])
    parser.add_argument("--lock")
    parser.add_argument("--out",type=Path,help="Fresh capture receipt path for a replay")
    args = parser.parse_args()
    if args.stage == "frame":
        frame()
    else:
        if not args.lock:
            parser.error("Supply --lock for prior stage.")
        capture_set(args.stage,args.lock,args.out)

