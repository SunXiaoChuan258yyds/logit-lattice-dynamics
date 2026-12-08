"""Scalar b13032 row-score oracle and independently implemented active-coordinate path."""
from contextlib import contextmanager
import ctypes as C
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
SOURCE=ROOT.parent/"native-cache/upstream-perplexity.cpp"
ZIG=Path(tempfile.gettempdir())/"codex-selfrun-zig-013/ziglang/zig.exe"
SOURCE_SHA="393eebf0974352aa5906aaef5051d1350090492b9102c60c1ce75b1aec65bd24"
NAMES=("kld","kld_history","nll","nll_base","p_diff","same_top","nll2","nll_base2","nll_nll_base","kld2","p_diff2","p_diff4")

HEADER="""
using uint16_t=unsigned short;
using size_t=unsigned long long;
namespace std {
    template<class A,class B> struct pair{A first;B second;};
    template<class A,class B> pair<A,B> make_pair(A a,B b){return {a,b};}
    template<class T> T max(T a,T b){return a>b?a:b;}
    static float fabs(float x){return __builtin_fabsf(x);}
}
using EF=float(*)(float);
using LG=double(*)(double);
static EF expf;
static LG log;
extern "C" {int _fltused=0;}
"""

def sha(data):return hashlib.sha256(data).hexdigest()

def subset(words,v):
    w=np.frombuffer(words,dtype="<u2") if isinstance(words,(bytes,bytearray,memoryview)) else np.ascontiguousarray(words,dtype="<u2")
    if w.ndim!=1 or len(w)!=4+v+v%2:raise ValueError("Expected complete native row including odd-vocabulary pad")
    scale,h=w[:4].view("<f4")
    if not np.isfinite([scale,h]).all() or scale<0: raise ValueError("Invalid native header")
    lp=w[4:4+v].astype("<f4")*scale+h
    if not np.isfinite(lp).all():raise ValueError("Nonfinite decoded log probabilities")
    ids=np.flatnonzero(lp>np.float32(-16.)).astype("<i4")
    return w,lp,ids

class Oracle:
    def __init__(self,dll,crt,metadata):
        self.dll,self.crt,self.metadata=dll,crt,metadata
        p=C.c_void_p;i=C.c_int
        dll.reference_score.argtypes=[i,p,p,i,p,p,p]
        dll.sparse_score.argtypes=[i,p,i,p,p,i,C.c_float,i,p,p,p]
        dll.reference_score.restype=dll.sparse_score.restype=None

    @staticmethod
    def inputs(logits,target_id):
        z=np.ascontiguousarray(logits,dtype="<f4")
        if z.ndim!=1 or len(z)==0 or not np.isfinite(z).all() or not 0<=target_id<len(z):
            raise ValueError("Finite, nonempty row and valid target ID required")
        return z

    def score(self,candidate_f32_row,native_u16_words_or_bytes,target_id):
        z=self.inputs(candidate_f32_row,target_id)
        if isinstance(native_u16_words_or_bytes,(bytes,bytearray,memoryview)):
            w=np.frombuffer(native_u16_words_or_bytes,dtype="<u2")
        else:w=np.ascontiguousarray(native_u16_words_or_bytes,dtype="<u2")
        if w.ndim!=1 or len(w)!=4+len(z)+len(z)%2:raise ValueError("Invalid native row width")
        out=np.empty(len(NAMES),float)
        self.dll.reference_score(len(z),z.ctypes.data,w.ctypes.data,target_id,self.crt.expf,self.crt.log,out.ctypes.data)
        return dict(zip(NAMES,out.tolist()))

    def sparse_score(self,candidate_f32_row,ordered_ids,active_fp32_logprobs,target_id,target_logprob,base_top_id):
        z=self.inputs(candidate_f32_row,target_id)
        ids=np.ascontiguousarray(ordered_ids,dtype="<i4")
        lp=np.ascontiguousarray(active_fp32_logprobs,dtype="<f4")
        if ids.ndim!=1 or ids.shape!=lp.shape or not 0<=base_top_id<len(z) or not np.isfinite(target_logprob):
            raise ValueError("Sparse coordinates or auxiliary fields have invalid shape or values")
        if len(ids) and (ids[0]<0 or ids[-1]>=len(z) or np.any(ids[1:]<=ids[:-1]) or not np.isfinite(lp).all() or np.any(lp<=-16)):
            raise ValueError("Keep active IDs in ascending vocabulary order and log probabilities strictly over -16")
        out=np.empty(len(NAMES),float)
        self.dll.sparse_score(len(z),z.ctypes.data,len(ids),ids.ctypes.data,lp.ctypes.data,target_id,target_logprob,base_top_id,
                              self.crt.expf,self.crt.log,out.ctypes.data)
        return dict(zip(NAMES,out.tolist()))


@contextmanager
def compiled_oracle(source=SOURCE,zig=ZIG,*,arithmetic_flags=("-fno-fast-math","-ffp-contract=off")):
    from _ctypes import FreeLibrary
    if os.name!="nt" or platform.machine().upper() not in ("AMD64","X86_64"):
        raise RuntimeError("This pinned executable oracle targets x86-64 Windows UCRT")
    raw=Path(source).read_bytes()
    if sha(raw)!=SOURCE_SHA:raise ValueError("Unexpected b13032 source fingerprint")
    src=raw.decode("utf8")
    i=src.index("struct kl_divergence_result {")
    end=src.index("static void process_logits(",i)
    core=src[i:end]
    code=(HEADER+core+(HERE/"scalar.cpp").read_text(encoding="utf8")).encode("utf8")
    with tempfile.TemporaryDirectory(prefix="b13032-kld-oracle-") as td:
        out=Path(td);(out/"score.cpp").write_bytes(code)
        args=["clang","-target","x86_64-pc-windows-msvc","-nostdinc","-ffreestanding","-fno-exceptions","-fno-rtti",
              *arithmetic_flags,"-O1","-c","score.cpp","-o","score.obj"]
        link=["lld-link","/dll","/noentry","/nodefaultlib","/timestamp:0","/export:reference_score","/export:sparse_score","/out:score.dll","score.obj"]
        for a in (args,link):subprocess.run([str(zig),*a],cwd=out,check=True)
        crtfile=Path(os.environ["SystemRoot"])/"System32/ucrtbase.dll"
        crt=C.CDLL(str(crtfile));crt._controlfp.argtypes=[C.c_uint,C.c_uint];crt._controlfp.restype=C.c_uint
        if crt.fegetround()!=0 or crt._controlfp(0,0)!=0x8001f:raise RuntimeError("Not the recorded nearest-rounding configuration")
        dll=C.CDLL(str(out/"score.dll"))
        meta=dict(source_sha256=sha(raw),scorer_source_sha256=sha(core.encode()),translation_unit_sha256=sha(code),
                  dll_sha256=sha((out/"score.dll").read_bytes()),ucrt_sha256=sha(crtfile.read_bytes()),
                  compiler_sha256=sha(Path(zig).read_bytes()),compiler_version=subprocess.check_output([str(zig),"version"],text=True).strip(),
                  compile_flags=args,link_flags=link)
        try:yield Oracle(dll,crt,meta)
        finally:FreeLibrary(dll._handle)
