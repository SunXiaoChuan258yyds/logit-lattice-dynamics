"""Secondary physical controls on the original 64 positions, using general-purpose codecs."""
import ctypes as C
import ctypes.util
import hashlib
import lzma
import os
from pathlib import Path
import shutil
import struct
import zlib

import numpy as np

from acquire import HERE, RAW, save
from codec import retained
from encode import load_frame, source_rows


class Zstd:
    def __init__(self):
        name=shutil.which("libzstd.dll") or ctypes.util.find_library("zstd")
        if not name:
            raise RuntimeError("A local libzstd is required for this secondary comparison")
        self.lib=C.CDLL(name)
        self.lib.ZSTD_versionString.restype=C.c_char_p
        self.version=self.lib.ZSTD_versionString().decode("ascii")
        self.lib.ZSTD_compressBound.argtypes=[C.c_size_t];self.lib.ZSTD_compressBound.restype=C.c_size_t
        self.lib.ZSTD_compress.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_int]
        self.lib.ZSTD_decompress.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t]
        self.lib.ZSTD_compress.restype=self.lib.ZSTD_decompress.restype=C.c_size_t
        self.lib.ZSTD_isError.argtypes=[C.c_size_t]
    def checked(self,n):
        if self.lib.ZSTD_isError(n):
            raise ValueError("Zstandard reported an error")
        return n
    def compress(self,data,level):
        room=self.lib.ZSTD_compressBound(len(data))
        out=C.create_string_buffer(room)
        n=self.checked(self.lib.ZSTD_compress(out,room,data,len(data),level))
        return out.raw[:n]
    def decompress(self,data,size):
        out=C.create_string_buffer(size)
        n=self.checked(self.lib.ZSTD_decompress(out,size,data,len(data)))
        assert n==size
        return out.raw


def run():
    m,tokens=load_frame()
    zstd=Zstd()
    codes=[("deflate6",lambda x:zlib.compress(x,6),lambda x,n:zlib.decompress(x)),
           ("zstd3",lambda x:zstd.compress(x,3),zstd.decompress),
           ("zstd19",lambda x:zstd.compress(x,19),zstd.decompress),
           ("xz3",lambda x:lzma.compress(x,preset=3),lambda x,n:lzma.decompress(x))]
    rows=[]
    for c,j,row in source_rows(m):
        if j not in m["sample"][str(c)]:
            continue
        canon,_=retained(row,int(tokens[c,j+1]),m["vocabulary"])
        rec=dict(chunk=c,position=j)
        for name,buf in [("original",row),("canonical",canon)]:
            u=np.frombuffer(buf,"<u2",offset=8)
            nz=(u!=0)
            x3=np.packbits(nz,bitorder="little").tobytes()+u[nz].view("u1").reshape(-1,2).T.tobytes()
            variants=[buf[8:],u.view("u1").reshape(-1,2).T.tobytes(),x3]
            sizes={}
            for co,enc,dec in codes:
                for t,data in enumerate(variants):
                    encdata=enc(data)
                    assert dec(encdata,len(data))==data
                    # Each row pays one 4-byte length, one codec/layout byte and 8-byte native header.
                    sizes[f"{co}/{t}"]=13+len(encdata)
            rec[name]=sizes
        rows.append(rec)
    assert len(rows)==64
    save(HERE/"lossless-controls.json",dict(zstd=zstd.version,python_zlib=zlib.ZLIB_RUNTIME_VERSION,
          descriptions=["native uint16 words","uint16 byte planes","nonzero bitmask and planes"],rows=rows))
    for n in ("original","canonical"):
        print(n,"best lossless-format bytes",sum(min(x[n].values()) for x in rows)+16*(48+32),flush=True)


if __name__=="__main__":
    run()
