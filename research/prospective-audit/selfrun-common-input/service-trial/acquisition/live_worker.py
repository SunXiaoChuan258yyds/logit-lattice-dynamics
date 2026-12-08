"""Fresh CPU model calls with raw logits, reusable inside an isolated native worker."""
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "experiments"))
from rank_native_api import Model, Runtime

BASE = ROOT.parent
WORK = BASE / "selfrun-service-trial"
BIN = BASE / "native-cache/bin"
WEIGHTS = WORK / "weights"
ALIASES = ("teacher","IQ4_NL","IQ4_XS","Q3_K_M","Q4_0","Q4_1","Q4_K_M","Q4_K_S")
VOCABULARY = 262144
NTHREADS = 4
_runtime = None


def timed(fn, *args, **kwargs):
    start = time.perf_counter(), time.process_time()
    value = fn(*args, **kwargs)
    return value, dict(wall_s=time.perf_counter()-start[0], cpu_s=time.process_time()-start[1])


def forward(name, documents, context):
    """Return (<f4 [row,V] ndarray, timing dict) for the requested frozen document subset."""
    global _runtime
    if name not in ALIASES or not documents or any(len(d["token_ids"]) > context for d in documents):
        raise ValueError("Invalid alias, empty frame, or insufficient fixed context size")
    timing = {"pid": os.getpid(), "threads": NTHREADS, "context": context}
    start = time.perf_counter(), time.process_time()
    if _runtime is None:
        _runtime, timing["runtime_init"] = timed(Runtime,BIN)
    else:
        timing["runtime_init"] = dict(wall_s=0.0,cpu_s=0.0)
    model, timing["model_open"] = timed(Model,_runtime,WEIGHTS/(name+".gguf"),threads=NTHREADS,
                                        context_size=context,embeddings=False,gpu_layers=0)
    try:
        if model.v != VOCABULARY:
            raise ValueError(f"Vocabulary width {model.v} differs")
        chunks = []
        timing["documents"] = []
        for doc in documents:
            positions = [p+1 for p in doc["positions0"]]
            (z, _), measure = timed(model.decode, doc["token_ids"], positions)
            if z.shape != (len(positions),VOCABULARY) or z.dtype.str != "<f4":
                raise ValueError("Invalid logits frame")
            timing["documents"].append(dict(id=doc["id"],tokens=len(doc["token_ids"]),**measure))
            chunks.append(z)
    finally:
        _, timing["model_close"] = timed(model.close)
    matrix, timing["row_join"] = timed(np.concatenate,chunks)
    timing["total"] = dict(wall_s=time.perf_counter()-start[0],cpu_s=time.process_time()-start[1])
    return matrix, timing
