"""Extract the pinned scalar loops. UCRT functions and FP options match native_oracle."""
import ctypes as C
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import native_oracle as oracle

CROSS = HERE.parents[1] / "cross-evaluator"
RAW = oracle.ROOT.parent / "public-bpw-replay"
def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def section(src, begin, end):
    start = src.index(begin)
    return src[start:src.index(end, start)]


@contextmanager
def kernel():
    from _ctypes import FreeLibrary
    original = oracle.SOURCE.read_bytes()
    if sha(original) != oracle.SOURCE_SHA:
        raise ValueError("Wrong upstream translation unit")
    src = original.decode().split("struct kl_divergence_result {", 1)[1]
    main = section(src, "    float max_logit = logits[0];", "static void process_logits(")
    code = (oracle.HEADER + '''
extern "C" float normalizer(int n_vocab, const float *logits, EF e, LG l) {
    expf=e; log=l;
''' + section(main, "    float max_logit = logits[0];", "    const float * d =") +
            section(main, "    max_logit += log_sum_exp;", "    double sum =") + '''
    return max_logit;
}
extern "C" void weights(int n_vocab, const uint16_t *base_log_prob, float *out, EF e) {
    expf=e;
''' + section(main, "    const float * d =", "    const float nll =") + '''
    for (int i=0; i<n_vocab; ++i) {
''' + section(main, "        const float p_log_base =", "        if (i == 0") +
            section(main, "        if (p_log_base > -16.f)", "            sum +=") + '''
            out[i]=p_base;
        } else out[i]=0;
    }
}
''').encode()
    with tempfile.TemporaryDirectory(prefix="b13032-random-weights-") as temp:
        folder = Path(temp)
        (folder/"extract.cpp").write_bytes(code)
        compile_args = ["clang", "-target", "x86_64-pc-windows-msvc", "-nostdinc", "-ffreestanding",
                        "-fno-exceptions", "-fno-rtti", "-fno-fast-math", "-ffp-contract=off", "-O1",
                        "-c", "extract.cpp", "-o", "extract.obj"]
        link_args = ["lld-link", "/dll", "/noentry", "/nodefaultlib", "/timestamp:0",
                     "/export:weights", "/export:normalizer", "/out:extract.dll", "extract.obj"]
        for args in (compile_args, link_args):
            subprocess.run([str(oracle.ZIG), *args], cwd=folder, check=True)
        crtfile = Path(os.environ["SystemRoot"])/"System32/ucrtbase.dll"
        crt = C.CDLL(str(crtfile))
        if crt.fegetround() != 0 or crt._controlfp(0, 0) != 0x8001f:
            raise RuntimeError("Unexpected floating-point mode")
        dll = C.CDLL(str(folder/"extract.dll"))
        ptr = C.c_void_p
        dll.normalizer.argtypes = [C.c_int, ptr, ptr, ptr]
        dll.normalizer.restype = C.c_float
        dll.weights.argtypes = [C.c_int, ptr, ptr, ptr]
        dll.weights.restype = None

        def weights(raw, v):
            words = np.frombuffer(raw, dtype="<u2")
            if len(words) != 4 + v + v % 2:
                raise ValueError("Invalid native word count")
            out = np.empty(v, dtype="<f4")
            dll.weights(v, words.ctypes.data, out.ctypes.data, crt.expf)
            return out

        def normalizer(z):
            if z.ndim != 1 or z.dtype != "<f4" or not z.flags.c_contiguous or not np.isfinite(z).all():
                raise ValueError("Expected complete contiguous finite FP32 candidate row")
            return dll.normalizer(len(z), z.ctypes.data, crt.expf, crt.log)

        try:
            yield weights, normalizer, dict(upstream_sha256=sha(original), ucrt_sha256=sha(crtfile.read_bytes()),
                translation_unit_sha256=sha(code), dll_sha256=sha((folder/"extract.dll").read_bytes()),
                compiler_version=subprocess.check_output([str(oracle.ZIG), "version"], text=True).strip(),
                compile_args=compile_args, link_args=link_args)
        finally:
            FreeLibrary(dll._handle)

