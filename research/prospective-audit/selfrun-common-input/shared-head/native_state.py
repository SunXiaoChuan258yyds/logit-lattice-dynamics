"""Obtain ordinary logits and final normalized hidden states on the original GGUF."""
import ctypes as C
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[2]
RAW = ROOT.parent / "shared-head-raw"
WORK = ROOT.parent / "selfrun-common-input/heldout-layout/lfm350"
BIN = ROOT.parent / "native-cache/bin"
WEIGHT = ROOT.parent / "publisher-transfer/weights/lfm350-teacher.gguf"
sys.path[:0] = [str(ROOT / "experiments"), str(STUDY)]
from rank_native_api import Model, Runtime
from rank_native_gguf import digest_file, inspect
from rank_hidden_control import Projection


def read(path):
    return json.loads(path.read_bytes())


def agreement(observed, expected):
    return dict(unequal_fp32_bits=int(np.count_nonzero(observed.view("<u4") != expected.view("<u4"))),
                max_abs=float(np.max(np.abs(observed.astype(float) - expected))))


def perform(consume=None):
    RAW.mkdir(exist_ok=True)
    receipt = read(WORK / "teacher-capture.json")
    assert digest_file(WEIGHT) == receipt["model_sha256"]
    assert digest_file(BIN / "llama.dll") == receipt["llama_dll_sha256"]
    assert digest_file(WORK / "rows.json") == receipt["rows_sha256"]
    assert digest_file(WORK / "teacher.npy") == receipt["sha256"]
    assert digest_file(WORK.parent / "documents.json") == receipt["documents_sha256"]
    rows = read(WORK / "rows.json")["documents"]
    docs = read(WORK.parent / "documents.json")
    n_ctx = max(64, max(len(d["text"].encode()) for d in docs) + 16)
    runtime = Runtime(BIN)
    archived = np.load(WORK / "teacher.npy", allow_pickle=False)
    out = {}
    head = inspect(WEIGHT)
    rt_hashes = {name: digest_file(BIN / name) for name in
                 ["llama.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu-alderlake.dll"]}
    # The b13032 embedding mode suppresses sparse logits on this architecture.
    # Observe result_norm inside the ordinary logits graph via the public scheduler callback.
    base = C.CDLL(str(BIN / "ggml-base.dll"))
    base.ggml_get_name.argtypes, base.ggml_get_name.restype = [C.c_void_p], C.c_char_p
    base.ggml_nbytes.argtypes, base.ggml_nbytes.restype = [C.c_void_p], C.c_size_t
    base.ggml_backend_tensor_get.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_size_t]
    base.ggml_backend_tensor_get.restype = None
    callback_type = C.CFUNCTYPE(C.c_bool, C.c_void_p, C.c_bool, C.c_void_p)
    captured, observed_names = [], set()

    @callback_type
    def observe(tensor, ask, state):
        name = base.ggml_get_name(tensor)
        observed_names.add(name)
        if name != b"result_norm":
            return False if ask else True
        if ask:
            return True
        nbytes = base.ggml_nbytes(tensor)
        data = np.empty(nbytes // 4, dtype=np.float32)
        base.ggml_backend_tensor_get(tensor, data.ctypes.data, 0, nbytes)
        captured.append(data.copy())
        return True

    default = runtime.context_default_params
    def observed_params():
        params = default()
        params.cb_eval = C.cast(observe, C.c_void_p)
        return params
    for expose in (False, True):
        if expose:
            runtime.context_default_params = observed_params
        model = Model(runtime, WEIGHT, threads=4, context_size=n_ctx, embeddings=False, gpu_layers=0)
        scores, hidden = [], []
        try:
            for doc, row in zip(docs, rows, strict=True):
                assert doc["id"] == row["id"] and model.tokens(doc["text"]) == row["token_ids"]
                z, _ = model.decode(row["token_ids"], [x + 1 for x in row["positions0"]])
                scores.append(z)
                if expose:
                    if len(captured) != 1:
                        raise RuntimeError(f"Expected a single result_norm, found {len(captured)}: {sorted(observed_names)[-100:]}")
                    h = captured.pop().reshape(len(z), model.d)
                    hidden.append(h)
                    if consume is not None:
                        consume(h, z)
        finally:
            model.close()
        z = np.concatenate(scores)
        out["ordinary_with_tensor_observer" if expose else "ordinary"] = agreement(z, archived)
        if not expose:
            assert np.array_equal(z.view("<u4"), archived.view("<u4"))
            np.save(RAW / "native-logits.npy", z)
    h = np.concatenate(hidden)
    assert h.dtype == np.float32 and np.isfinite(h).all()
    np.save(RAW / "hidden.npy", h)
    kernel = Projection(BIN, WEIGHT, head, batch=2)
    try:
        reconstructed = np.concatenate([kernel(x) for x in hidden])
    finally:
        kernel.close()
    out["embedding_api_failure"] = "b13032 overrode sparse output mask in embeddings mode and returned no logits for doc01 position 80 (zero-based)."
    out["projected_states"] = agreement(reconstructed, archived)
    out["projected_vs_observed"] = agreement(reconstructed, z)
    assert all(out[key]["unequal_fp32_bits"] == 0 for key in ("ordinary", "ordinary_with_tensor_observer", "projected_states"))
    out["runtime_sha256"] = rt_hashes
    out["input_sha256"] = receipt["rows_sha256"]
    out["original_model_sha256"] = receipt["model_sha256"]
    out["hidden_sha256"] = digest_file(RAW / "hidden.npy")
    out["new_logits_sha256"] = digest_file(RAW / "native-logits.npy")
    out["head"] = head
    out["context"] = n_ctx
    out["state_shape"] = list(h.shape)
    (RAW / "state-receipt.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out, sort_keys=True))
    return out


if __name__ == "__main__":
    perform()
