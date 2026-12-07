"""Exhaust Windows UCRT expf for both zero encodings and every negative binary32 argument, including negative infinity."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from _ctypes import FreeLibrary
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy as np
from normalizer import digest,exp_hat,save

DRIVER=r"""
using U=unsigned int;
using EF=float(*)(float);
extern "C" {int _fltused=0;}
extern "C" __declspec(dllexport) unsigned long long check(U begin,U end,EF expf,
       const double* hi,const double* lo,U* first_bad,double* minratio,double* maxratio) {
    unsigned long long bad=0;
    double rmin=2.,rmax=0.;
    for(U u=begin;u<end;++u) {
        const U bits=0x80000000U|u;
        const float input=__builtin_bit_cast(float,bits);
        const float result=expf(input);
        bool ok;
        if(u<=0x42800000U) {
            // In [-64,0], negation, power-of-two scaling and truncation give the exact lower grid index.
            // DAZ/FTZ on tiny inputs can only replace a value from the zero cell by zero.
            const U ix=(U)((-(double)input)*524288.);
            const double ref=hi[ix>>10]*lo[ix&1023];
            const double ratio=(double)result/ref;
            ok=ratio>=1.-0.000003814697265625 && ratio<=1.+0.000003814697265625;
            if(ratio<rmin) rmin=ratio;
            if(ratio>rmax) rmax=ratio;
        } else {
            ok=result>=0.f && (double)result<=0x1p-80;
        }
        if(!ok) {
            if(!bad) *first_bad=u;
            ++bad;
        }
    }
    *minratio=rmin; *maxratio=rmax;
    return bad;
}
"""


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zig",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=6)
    a=ap.parse_args()
    if os.name!="nt" or a.workers<1:
        raise ValueError("Requires Windows x64 and positive workers")
    start=time.perf_counter()
    zig=a.zig.resolve()
    ucrt=Path(os.environ["SystemRoot"])/"System32/ucrtbase.dll"
    crt=ctypes.CDLL(str(ucrt))
    crt.expf.argtypes=[ctypes.c_float]
    crt.expf.restype=ctypes.c_float
    crt.fegetround.argtypes=[]
    crt.fegetround.restype=ctypes.c_int
    crt._controlfp.argtypes=[ctypes.c_uint,ctypes.c_uint]
    crt._controlfp.restype=ctypes.c_uint
    positive_zero=float(crt.expf(ctypes.c_float(0.0)))
    if positive_zero!=1.0:
        raise ValueError("expf(+0) differed from one")
    hi=exp_hat(-np.arange(32769,dtype=np.float64)/512)
    lo=exp_hat(-np.arange(1024,dtype=np.float64)/524288)
    stop=0x7f800001  # +infty magnitude included.
    ranges=[(i,min(i+(1<<22),stop)) for i in range(0,stop,1<<22)]
    with tempfile.TemporaryDirectory(prefix="expf-enclosure-") as td:
        wd=Path(td)
        (wd/"scan.cpp").write_bytes(DRIVER.encode())
        flags=["clang","-target","x86_64-pc-windows-msvc","-nostdinc","-ffreestanding","-O2","-fno-exceptions",
               "-fno-rtti","-fno-fast-math","-ffp-contract=off","-c","scan.cpp","-o","scan.obj"]
        link=["lld-link","/dll","/noentry","/nodefaultlib","/timestamp:0","/export:check","/out:scan.dll","scan.obj"]
        for command in (flags,link):
            subprocess.run([str(zig),*command],cwd=wd,check=True)
        lib=ctypes.CDLL(str(wd/"scan.dll"))
        f=lib.check
        f.restype=ctypes.c_uint64
        f.argtypes=[ctypes.c_uint32,ctypes.c_uint32,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_double)]
        def chunk(r):
            mode=int(crt.fegetround())
            control=int(crt._controlfp(0,0))
            if mode!=0:
                raise ValueError("Expected default round to nearest")
            bad_at=ctypes.c_uint32(0)
            mn=ctypes.c_double();mx=ctypes.c_double()
            bad=int(f(*r,crt.expf,hi.ctypes.data,lo.ctypes.data,ctypes.byref(bad_at),ctypes.byref(mn),ctypes.byref(mx)))
            return [*r,bad,bad_at.value if bad else None,mn.value,mx.value,mode,control]
        try:
            with ThreadPoolExecutor(max_workers=a.workers) as ex:
                stats=list(ex.map(chunk,ranges))
            image_sha=digest(wd/"scan.dll")
        finally:
            FreeLibrary(lib._handle)
    assert stats[0][0]==0 and stats[-1][1]==stop and all(x[1]==y[0] for x,y in zip(stats,stats[1:]))
    mismatches=sum(x[2] for x in stats)
    report={"function":"expf on negative sign and all magnitudes 0x00000000 through 0x7f800000",
            "negative_sign_native_calls":sum(x[1]-x[0] for x in stats),"native_function_calls":1+sum(x[1]-x[0] for x in stats),
            "expf_positive_zero":positive_zero,"subnormal_nonzero_patterns":(1<<23)-1,
            "normal_negative_patterns":254*(1<<23),"signed_zero_patterns":1,"negative_infinity_patterns":1,
            "negative_arguments_including_zero_through_minus64":0x42800001,"far_arguments":stop-0x42800001,
            "infinite_tail_bound":2**-80,"certified_near_relative_error_bound":0.000006 if not mismatches else None,
            "grid_spacing":2**-19,"accepted_ratio_difference":2**-18,
            "minimum_measured_grid_ratio":min(x[4] for x in stats),"maximum_measured_grid_ratio":max(x[5] for x in stats),
            "all_domain_mismatches":mismatches,"first_failure_magnitude_bits":next((r[3] for r in stats if r[2]),None),
            "ucrt_sha256":digest(ucrt),"ucrt_file_version_note":"SHA-256 identifies the exact CRT file",
            "platform":platform.platform(),"processor":platform.processor(),"workers":a.workers,"blocks":len(stats),
            "worker_fegetround":sorted({x[6] for x in stats}),"worker_controlfp":sorted({x[7] for x in stats}),
            "zig_version":subprocess.check_output([str(zig),"version"],text=True).strip(),"zig_sha256":digest(zig),
            "wrapper_sha256":hashlib.sha256(DRIVER.encode()).hexdigest(),"compiled_sha256":image_sha,
            "table_hi_sha256":hashlib.sha256(hi.tobytes()).hexdigest(),"table_lo_sha256":hashlib.sha256(lo.tobytes()).hexdigest(),
            "compiler_flags":flags,"link_flags":link,"wall_seconds":time.perf_counter()-start,
            "cpu_seconds":time.process_time()}
    save(a.output,report)
    print(report["native_function_calls"],mismatches,report["wall_seconds"],flush=True)
    if mismatches:
        raise RuntimeError("Native expf failed the registered pointwise contract")

if __name__=="__main__":
    main()
