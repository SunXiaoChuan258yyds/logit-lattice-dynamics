"""Common strict FP32/scalar normalizer, exact integer contrast, and ordered native selection kernels."""
from contextlib import contextmanager
import ctypes as C
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from plan import ROOT,PUBLIC,V
CONF=PUBLIC/"native-sufficiency/count-confidence"
sys.path.insert(0,str(CONF))
from wire import np
from runtime import oracle

@contextmanager
def load_kernel():
    from _ctypes import FreeLibrary
    exports=("candidate","contrast","decode_counts","extract_native","exact_kld")
    with tempfile.TemporaryDirectory(prefix="block-speed-") as t:
        folder=Path(t)
        args=["clang","-target","x86_64-pc-windows-msvc","-nostdinc","-ffreestanding","-fno-exceptions","-fno-rtti",
              "-fno-fast-math","-ffp-contract=off","-O2","-c",str(HERE/"kernels.cpp"),"-o","k.obj"]
        link=["lld-link","/dll","/noentry","/nodefaultlib","/timestamp:0",*("/export:"+e for e in exports),"/out:k.dll","k.obj"]
        for cmd in (args,link):subprocess.run([str(oracle.ZIG),*cmd],cwd=folder,check=True)
        dll=C.CDLL(str(folder/"k.dll"));crt=C.CDLL(str(Path(os.environ["SystemRoot"])/"System32/ucrtbase.dll"))
        assert crt.fegetround()==0 and crt._controlfp(0,0)==0x8001f
        i,p,flt=C.c_int,C.c_void_p,C.c_float
        for fn,types,ret in [("candidate",[i,p,p,p,i,p],i),("contrast",[i,p,p,i,i,p,p,p],None),
                             ("decode_counts",[p,i,i,i,p,p],i),("extract_native",[i,p,flt,flt,p,p,p,p],i),
                             ("exact_kld",[i,p,p,p,p,flt],C.c_double)]:
            func=getattr(dll,fn);func.argtypes=types;func.restype=ret
        try:yield dll,crt,dict(dll_sha256=hashlib.sha256((folder/"k.dll").read_bytes()).hexdigest(),
                               source_sha256=hashlib.sha256((HERE/"kernels.cpp").read_bytes()).hexdigest(),compiler=args[:-3],flags=link)
        finally:FreeLibrary(dll._handle)
