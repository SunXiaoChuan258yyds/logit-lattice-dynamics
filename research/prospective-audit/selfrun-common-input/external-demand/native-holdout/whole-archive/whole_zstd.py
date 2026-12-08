"""Build four physical single-frame Zstandard controls and verify their full native streams."""
from contextlib import ExitStack
import ctypes as C
import ctypes.util
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import time

import numpy as np

from acquire_whole import STORE, digest, message
from predict import HERE, OID, archive
from summarize import metrics
from whole import bound_cpu, put, yield_to_benchmark


class Buffer(C.Structure):
    _fields_=[("data",C.c_void_p),("size",C.c_size_t),("pos",C.c_size_t)]


class Library:
    def __init__(self):
        self.path=Path(shutil.which("libzstd.dll") or ctypes.util.find_library("zstd"))
        self.dll=C.CDLL(str(self.path))
        plen=C.POINTER(Buffer)
        size=C.c_size_t
        ptr=C.c_void_p
        signatures={
            "ZSTD_versionString":([],C.c_char_p),"ZSTD_isError":([size],C.c_uint),
            "ZSTD_getErrorName":([size],C.c_char_p),
            "ZSTD_createCCtx":([],ptr),"ZSTD_freeCCtx":([ptr],size),
            "ZSTD_CCtx_setParameter":([ptr,C.c_int,C.c_int],size),
            "ZSTD_CCtx_setPledgedSrcSize":([ptr,C.c_ulonglong],size),
            "ZSTD_compressStream2":([ptr,plen,plen,C.c_int],size),
            "ZSTD_createDStream":([],ptr),"ZSTD_freeDStream":([ptr],size),
            "ZSTD_initDStream":([ptr],size),"ZSTD_decompressStream":([ptr,plen,plen],size),
        }
        for name,(parameters,returns) in signatures.items():
            fn=getattr(self.dll,name)
            fn.argtypes=parameters
            fn.restype=returns

    def checked(self,x):
        if self.dll.ZSTD_isError(x):
            raise ValueError(self.dll.ZSTD_getErrorName(x).decode())
        return x


class Encoder:
    def __init__(self,library,destination,size):
        self.lib=library
        self.fo=destination
        self.ctx=library.dll.ZSTD_createCCtx()
        if not self.ctx:
            raise MemoryError("Zstandard CStream allocation failed")
        self.buffer=C.create_string_buffer(256<<10)
        self.total=0
        self.pledged=size
        for param,value in [(100,3),(200,1),(201,1),(400,0)]:
            library.checked(library.dll.ZSTD_CCtx_setParameter(self.ctx,param,value))
        library.checked(library.dll.ZSTD_CCtx_setPledgedSrcSize(self.ctx,size))

    def feed(self,data,finish=False):
        self.total+=len(data)
        if finish and self.total!=self.pledged:
            raise ValueError("Frame input does not match pledged size")
        src=C.c_char_p(data)
        ib=Buffer(C.cast(src,C.c_void_p),len(data),0)
        while True:
            ob=Buffer(C.addressof(self.buffer),len(self.buffer),0)
            remaining=self.lib.checked(self.lib.dll.ZSTD_compressStream2(
                self.ctx,C.byref(ob),C.byref(ib),2 if finish else 0))
            if ob.pos:
                self.fo.write(self.buffer.raw[:ob.pos])
            if ib.pos==ib.size and (not finish or remaining==0):
                return

    def close(self):
        self.lib.checked(self.lib.dll.ZSTD_freeCCtx(self.ctx))


def decompressed(library,path):
    ctx=library.dll.ZSTD_createDStream()
    if not ctx:
        raise MemoryError("Zstandard DStream allocation failed")
    output=C.create_string_buffer(256<<10)
    try:
        library.checked(library.dll.ZSTD_initDStream(ctx))
        remaining=1
        with path.open("rb") as f:
            while remaining:
                block=f.read(256<<10)
                if not block:
                    raise ValueError("Truncated Zstandard frame")
                source=C.c_char_p(block)
                ib=Buffer(C.cast(source,C.c_void_p),len(block),0)
                while True:
                    ob=Buffer(C.addressof(output),len(output),0)
                    remaining=library.checked(library.dll.ZSTD_decompressStream(ctx,C.byref(ob),C.byref(ib)))
                    if ob.pos:
                        yield output.raw[:ob.pos]
                    if not remaining:
                        if ib.pos!=ib.size or f.read(1):
                            raise ValueError("Extra bytes after first Zstandard frame")
                        break
                    if ib.pos==ib.size and ob.pos<len(output):
                        break
    finally:
        library.checked(library.dll.ZSTD_freeDStream(ctx))


def planes(row,reverse=False):
    parts=np.frombuffer(row,dtype=np.uint8,offset=8)
    if reverse:
        return row[:8]+parts.reshape(2,-1).T.tobytes()
    return row[:8]+parts.reshape(-1,2).T.tobytes()


def verify(library,path,shuffle,prefix,dims,expected):
    h=hashlib.sha256()
    pending=bytearray()
    done=p=0
    for block in decompressed(library,path):
        pending.extend(block)
        if p<len(prefix):
            length=min(len(prefix)-p,len(pending))
            if pending[:length]!=prefix[p:p+length]:
                raise ValueError("Decompressed header or token table differs")
            h.update(pending[:length])
            p+=length
            del pending[:length]
        consumed=0
        while len(pending)-consumed>=dims.row_size:
            row=bytes(pending[consumed:consumed+dims.row_size])
            h.update(planes(row,True) if shuffle else row)
            consumed+=dims.row_size
            done+=1
            if done%64==0:
                yield_to_benchmark()
        del pending[:consumed]
    if p!=len(prefix) or pending or done!=dims.rows or h.hexdigest()!=expected:
        raise ValueError("Restored native byte count or digest mismatch")
    return h.hexdigest()


def controls(library,mode,receipt):
    nka=STORE/(mode+".nka")
    if digest(nka)!=receipt["archive_sha256"]:
        raise ValueError("Input NKARCH1 differs")
    paths=[STORE/(mode+"."+key+".zst") for key in ("native","planes")]
    started=time.perf_counter()
    cpu=time.process_time()
    native_hash=hashlib.sha256()
    with nka.open("rb") as src, ExitStack() as stack:
        assert archive.take(src,len(archive.PREFIX)+1)==archive.PREFIX+archive.MODES[mode]
        head=archive.take(src,archive.NATIVE.size)
        dims=archive.layout(head)
        prefix=head+archive.take(src,dims.table_size)
        native_hash.update(prefix)
        writers=[]
        for path in paths:
            writer=Encoder(library,stack.enter_context(path.open("wb")),dims.native_size)
            stack.callback(writer.close)
            writer.feed(prefix)
            writers.append(writer)
        for j in range(dims.rows):
            if j%64==0:
                yield_to_benchmark()
            length,=struct.unpack("<I",archive.take(src,4))
            raw=archive.decode_packet(archive.take(src,length),dims.vocab)
            native_hash.update(raw)
            writers[0].feed(raw)
            writers[1].feed(planes(raw))
        assert len(archive.take(src,archive.TRAILER))==archive.TRAILER and not src.read(1)
        for writer in writers:
            writer.feed(b"",True)
    if native_hash.hexdigest()!=receipt["restored_sha256"]:
        raise ValueError("Restored NKARCH1 input differs from verified receipt")
    data={"encode_both_and_decode_nka_cpu":time.process_time()-cpu,
          "encode_both_and_decode_nka_wall":time.perf_counter()-started,"outputs":{}}
    for shuffle,path in enumerate(paths):
        started=time.perf_counter()
        cpu=time.process_time()
        restored=verify(library,path,shuffle,prefix,dims,receipt["restored_sha256"])
        data["outputs"][("native","planes")[shuffle]]=dict(
            bytes=path.stat().st_size,compressed_sha256=digest(path),inverse_sha256=restored,
            inverse_cpu=time.process_time()-cpu,inverse_wall=time.perf_counter()-started)
    return data


def main():
    cpu=bound_cpu()
    yield_to_benchmark()
    library=Library()
    final=json.loads((HERE/"result.json").read_bytes())
    receipt=dict(library_path=library.path.name,library_sha256=digest(library.path),
                 library_version=library.dll.ZSTD_versionString().decode(),level=3,workers=0,
                 frame_checksum=True,frame_count_per_file=1,content_size_pledged=True,logical_cpu=cpu,options={})
    for k in ("lossless","effective"):
        message("zstd_begin",mode=k)
        receipt["options"][k]=controls(library,k,final["archives"][k])
        message("zstd_mode_verified",mode=k)
    table=[]
    best={}
    for k in ("lossless","effective"):
        n=final["archives"][k]["archive_bytes"]
        sizes={"NKARCH1":n,**{name:r["bytes"] for name,r in receipt["options"][k]["outputs"].items()}}
        best[k]=min(sizes.values())+1
        table.append(f"| {k} | {n:,} | {sizes['native']:,} | {sizes['planes']:,} | {min(sizes,key=sizes.get)} |")
    ordinary=min(v["bytes"] for v in receipt["options"]["lossless"]["outputs"].values())
    effective=final["archives"]["effective"]["archive_bytes"]
    accounting=metrics(best["lossless"],best["effective"],final["all"]["native_bytes"])
    receipt.update(best_by_class_with_one_byte=best,ordinary_original_minus_effective_NKARCH1=ordinary-effective,
                   best_by_class_accounting=accounting)
    comparison = (f"{effective-ordinary:,} bytes smaller than" if ordinary<effective else
                  f"{ordinary-effective:,} bytes larger than" if ordinary>effective else "equal in size to")
    text=f"""# Whole-file Zstandard sensitivity

| Input | NKARCH1 | Zstd 3, native byte order | Zstd 3, row byte planes | Smallest option |
|---|---:|---:|---:|---|
{chr(10).join(table)}

The best ordinary compression of the complete original is **{ordinary:,} bytes**, {comparison} the NKARCH1 effective file. Across all three representations in each class, charging one format-choice byte gives {best['lossless']:,} lossless bytes and {best['effective']:,} score-preserving bytes, a saving of {1-best['effective']/best['lossless']:.3%} on complete scans. With those two sizes the strict conversion payback is {accounting['compressed_conversion_threshold']} scans from compressed input and {accounting['raw_conversion_threshold']} from raw input. Conditional on two separate scans, converting from the complete compressed file changes total traffic by {accounting['at_K']['2']['compressed_conversion']:+,} bytes saved.

The native and canonical inputs each contained all 25,500 rows. Every Zstandard output was a physical single frame. All four inverse streams, including inverse byte shuffling where appropriate, matched the independently verified native or canonical SHA-256. Timings include NKARCH1 decoding and both encoders together in a single source pass. The single frame requires preceding compressed data to reach an arbitrary late row. This is a post hoc robustness check added after encoding the first seven native chunks. [Supplement registration](ZSTD-PROTOCOL.md), [sizes, digests and timings](zstd.json).

For the three published executions of two distinct candidates, a further retrospective sensitivity gives {accounting['at_K']['3']['compressed_conversion']:+,} bytes saved if each executes one separate complete scan after conversion from the best compressed input, or {accounting['at_K']['3']['raw_conversion']:+,} bytes if conversion reads the native input separately. Writing either service once from the same raw input and scanning it three times gives {accounting['at_K']['3']['both_fresh']:+,} bytes saved. Actual disk-read counts are unobserved. [Source run inventory](../DEMAND.md).
"""
    (HERE/"ZSTD.md").write_bytes(text.encode())
    put(HERE/"zstd.json",receipt)
    for k in ("lossless","effective"):
        for key,item in receipt["options"][k]["outputs"].items():
            p=STORE/(k+"."+key+".zst")
            if p.parent.resolve()!=STORE.resolve() or digest(p)!=item["compressed_sha256"]:
                raise ValueError("Refusing removal of unidentified redundant Zstandard frame")
            p.unlink()
    message("zstd_complete",ordinary_original_minus_effective_nka=ordinary-effective)


if __name__=="__main__":
    if "--wait" in sys.argv:
        result=HERE/"result.json"
        while not result.exists() or "cleanup" not in json.loads(result.read_bytes()):
            time.sleep(20)
    main()
