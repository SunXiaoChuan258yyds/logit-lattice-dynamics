"""Audit the contiguous float32 exponential and scalar float64 log of the actual panel writer."""
import argparse
import ctypes as ct
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import platform
import struct
import time

import numpy as np
from normalizer import digest, exp_hat, require, save

WIDTH = 248320
STOP = 0x7f800001
PYD_SHA = "483f5a560d2a12185dc9cf232c7c234dd68359bd6322282e501007964cd1cab6"
UCRT_SHA = "dedb7611e1abc1ff3852dcac3d4c93a048d729e25b061973b9969f22698f14ca"
CODE = {
    "legacy_wrapper": (0x13d620, 69, "0aac7e5c15734d8b00d07fcddcd34831b078f89bb3975d4fc921281b56bc642c"),
    "double_log": (0x311fb0, 100, "acf2104ecde9b3ae3dec9c241b1e3d214237166be64bac2335457aff9aabec88"),
    "log_import_thunk": (0x32aade, 6, "0a321a5732e993753404202243e047059e1773ee697f642029ef3fecbf557bd2"),
    "contiguous_float_exp": (0x312ae0, 0x81, "2c686477d5069566fbebf2d5a1fdd03cb7190d6c2c910fd6fa25d4cba448fa25"),
    "float_exp_kernel": (0x312cc0, 0x39d, "8e52d7f6ec43f28e63f7b32a036a03a8d0122a0380403efc3590f6f751c6e28d"),
}


def runtime():
    file = Path(np._core._multiarray_umath.__file__)
    dll = Path(os.environ["SystemRoot"])/"System32/ucrtbase.dll"
    require(digest(file) == PYD_SHA and digest(dll) == UCRT_SHA, "Pinned writer binary mismatch")
    module = ct.WinDLL(str(file))._handle
    crt = ct.CDLL(str(dll))
    crt._controlfp.argtypes = [ct.c_uint, ct.c_uint]
    crt._controlfp.restype = ct.c_uint
    for _, (rva, size, sha) in CODE.items():
        require(hashlib.sha256(ct.string_at(module+rva, size)).hexdigest() == sha, "Changed code path")
    capsule_ptr = ct.pythonapi.PyCapsule_GetPointer
    capsule_ptr.argtypes = [ct.py_object, ct.c_char_p]
    capsule_ptr.restype = ct.c_void_p
    paths = {}
    for fn, dtype, entry in [(np.log, np.dtype("d"), 0x311fb0), (np.exp, np.dtype("f"), 0x312ae0)]:
        for strides in (None, (0, 0), (dtype.itemsize, dtype.itemsize)):
            _, capsule = fn._resolve_dtypes_and_context((dtype, dtype))
            fn._get_strided_loop(capsule, fixed_strides=strides)
            p = capsule_ptr(capsule, b"numpy_1.24_ufunc_call_info")
            wrapper, _, aux = (ct.c_void_p*3).from_address(p)
            require(wrapper == module+0x13d620 and ct.c_void_p.from_address(aux+0x20).value == module+entry,
                    "Resolved ufunc differs from audited wrapper/inner loop")
        paths[fn.__name__] = hex(entry)
    # CALL rel32 in the double loop, JMP [RIP+disp32] in its import stub.
    body = ct.string_at(module+0x311fe4, 5)
    thunk = ct.string_at(module+0x32aade, 6)
    require(body[0] == 0xe8 and 0x311fe9 + struct.unpack("<i", body[1:])[0] == 0x32aade,
            "Unexpected scalar logarithm call")
    require(thunk[:2] == bytes.fromhex("ff25") and 0x32aae4 + struct.unpack("<i", thunk[2:])[0] == 0x32b420,
            "Unexpected logarithm import")
    endpoint = ct.cast(crt.log, ct.c_void_p).value
    require(ct.c_void_p.from_address(module+0x32b420).value == endpoint and endpoint-crt._handle == 0xa8c60,
            "NumPy double log does not resolve to the pinned UCRT entry")
    return crt, {"multiarray_pyd_sha256": PYD_SHA, "ucrt_sha256": UCRT_SHA, "numpy_version": np.__version__,
                 "dtype_inner_rvas": paths, "log_import_ucrt_rva": hex(endpoint-crt._handle),
                 "code": {k: list(v) for k, v in CODE.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    wall, cpu = time.perf_counter(), time.process_time()
    crt, binding = runtime()
    high = exp_hat(-np.arange(32769, dtype=np.float64)/512)
    low = exp_hat(-np.arange(1024, dtype=np.float64)/524288)
    starts = range(0, STOP, WIDTH)
    def check(start):
        end = min(start+WIDTH, STOP)
        # Preserve the authentic row width and nonoverlapping contiguous float32 ufunc buffers.
        bits = np.minimum(np.arange(start, start+WIDTH, dtype=np.uint32), np.uint32(end-1))
        values = (0x80000000 | bits).view(np.float32)
        with np.errstate(all="ignore"):
            y = np.exp(values)
            for phase in range(1, 8):
                trial = np.exp(np.roll(values, phase))
                require(np.array_equal(trial, np.roll(y, phase)), "Result depends on AVX2 lane")
        near_count = max(0, min(end, 0x42800001)-start)
        mn, mx = 2., 0.
        if near_count:
            ix = (-values[:near_count].astype(np.float64)*524288).astype(np.int32)
            ratio = y[:near_count].astype(np.float64)/(high[ix >> 10]*low[ix & 1023])
            mn, mx = float(ratio.min()), float(ratio.max())
            require(mn >= 1.-2**-18 and mx <= 1.+2**-18, "Near contract failure")
        far = y[near_count:end-start]
        require(np.all(far >= 0.) and np.all(far <= 2**-80), "Far contract failure")
        require(crt.fegetround() == 0 and crt._controlfp(0, 0) == 0x8001f, "Changed FP environment")
        return mn, mx
    require(np.all(np.exp(np.zeros(WIDTH, dtype=np.float32)) == 1.), "Positive zero")
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(check, starts))
    report = {**binding, "rows_per_phase": len(starts), "row_width": WIDTH,
              "negative_patterns": STOP, "lanes_per_pattern": 8,
              "checked_negative_pattern_lane_pairs": 8*STOP, "positive_zero_lanes": 8,
              "actual_float32_ufunc_outputs_including_padding": WIDTH*(8*len(starts)+1),
              "near_relative_error_bound": 6e-6, "far_nonnegative_upper_bound": 2**-80,
              "min_measured_grid_ratio": min(x[0] for x in rows), "max_measured_grid_ratio": max(x[1] for x in rows),
              "failures": 0, "worker_controlfp": hex(0x8001f), "worker_fegetround": 0,
              "workers": a.workers, "platform": platform.platform(), "processor": platform.processor(),
              "cpu_seconds": time.process_time()-cpu, "wall_seconds": time.perf_counter()-wall}
    save(a.output, report)
    print(report["checked_negative_pattern_lane_pairs"], report["failures"], report["wall_seconds"], flush=True)


if __name__ == "__main__":
    main()
