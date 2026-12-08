"""Encode all ranges once; checkpoint by chunk and restore both completed NKARCH1 files."""
import ctypes as C
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch
import zipfile

import numpy as np

from acquire_whole import OID, SOURCE, STORE, digest, message
from predict import DEMAND, HERE, ROOT, archive
from stream_input import PREFIX as INGRESS_PREFIX, RAW_PREFIX, CHUNK, ingress, rawfile, release_chunk


PARTS=STORE/"parts"
APP=DEMAND/"native-archive/native-archive.pyz"
MODELS=("lossless","effective")
FORECAST=json.loads((HERE/"prediction.json").read_bytes())
OLD={(r["chunk"],r["position"]):r for r in FORECAST["row_predictions"]}
ZIG=Path(tempfile.gettempdir())/"codex-selfrun-zig-013/ziglang/zig.exe"
BENCHMARK=ROOT.parent/"public-bpw-replay/benchmark-active.flag"


def yield_to_benchmark():
    if BENCHMARK.exists():
        message("paused_for_candidate_benchmark")
        while BENCHMARK.exists():
            time.sleep(2)
        message("candidate_benchmark_released")


def put(path, obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_bytes((json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())
    tmp.replace(path)


def bound_cpu():
    api=C.WinDLL("kernel32",use_last_error=True)
    h=C.c_void_p(-1)
    a,b=C.c_size_t(),C.c_size_t()
    if not api.GetProcessAffinityMask(h,C.byref(a),C.byref(b)):
        raise C.WinError(C.get_last_error())
    ids=[i for i in range(a.value.bit_length()) if a.value&(1<<i)]
    # Use one logical CPU at below-normal priority while the candidate workload runs.
    if not api.SetProcessAffinityMask(h,C.c_size_t(1<<ids[-1])) or not api.SetPriorityClass(h,0x4000):
        raise C.WinError(C.get_last_error())
    return ids[-1]


def check_build():
    assert digest(APP)==FORECAST["tool_sha256"]
    with zipfile.ZipFile(APP) as z:
        for member,path in [("__main__.py",DEMAND/"native-archive/archive.py"),("codec.py",DEMAND/"cross-evaluator/codec.py")]:
            assert z.read(member)==path.read_bytes().replace(b"\r\n",b"\n")
    stem=STORE/"word-check"
    cmd=[str(ZIG),"clang","-target","x86_64-pc-windows-msvc","-nostdinc","-ffreestanding",
         "-fno-exceptions","-fno-rtti","-fno-fast-math","-ffp-contract=off","-mavx2","-mfma",
         "-O2","-c",str(HERE/"check_words.cpp"),"-o",str(stem.with_suffix(".obj"))]
    subprocess.run(cmd,check=True)
    dllpath=stem.with_suffix(".dll")
    subprocess.run([str(ZIG),"lld-link","/dll","/noentry","/nodefaultlib","/timestamp:0",
                    "/export:check_words","/out:"+str(dllpath),str(stem.with_suffix(".obj"))],check=True)
    dll=C.CDLL(str(dllpath))
    dll.check_words.argtypes=[C.c_int,C.c_void_p,C.c_void_p,C.c_float,C.c_float,C.c_void_p,C.c_void_p]
    dll.check_words.restype=C.c_int
    return dll


def byte_range(offset,size):
    while True:
        if (STORE/"migration.json").is_file():
            if offset+size<=RAW_PREFIX:
                with INGRESS_PREFIX.open("rb") as stream:
                    stream.seek(offset)
                    return archive.take(stream,size)
            if offset<RAW_PREFIX or (offset-RAW_PREFIX)%CHUNK or size!=CHUNK:
                raise ValueError("Unexpected chunk spool request")
            index=(offset-RAW_PREFIX)//CHUNK
            candidate=rawfile(index)
            if candidate.is_file() and ingress(index).is_file():
                data=candidate.read_bytes()
                if len(data)!=size or hashlib.sha256(data).hexdigest()!=json.loads(ingress(index).read_bytes())["sha256"]:
                    raise ValueError("Received chunk differs from its ingestion hash")
                return data
            time.sleep(3)
            continue
        for path in (SOURCE,STORE/"source.download.part"):
            try:
                if path.stat().st_size < offset+size:
                    continue
                with path.open("rb") as f:
                    f.seek(offset)
                    data=f.read(size)
                if len(data)==size:
                    return data
            except FileNotFoundError:
                continue
        time.sleep(5)


def encode_chunk(dims,table,chunk,dll):
    yield_to_benchmark()
    name=f"chunk-{chunk:03d}"
    meta=PARTS/(name+".json")
    paths=[PARTS/(name+"."+m) for m in MODELS]
    if meta.exists():
        rec=json.loads(meta.read_bytes())
        if all(path.stat().st_size==rec[m+"_bytes"] and digest(path)==rec[m+"_packet_sha256"]
               for path,m in zip(paths,MODELS)):
            if (STORE/"migration.json").is_file():
                release_chunk(chunk,rec)
            return rec
        raise ValueError(f"Invalid completed fragment {chunk}")
    size=dims.positions*dims.row_size
    data=byte_range(archive.NATIVE.size+dims.table_size+chunk*size,size)
    rows=[]
    original=hashlib.sha256(data)
    canonical=hashlib.sha256()
    start=time.perf_counter()
    cpu=time.process_time()
    with paths[0].open("wb") as f, paths[1].open("wb") as e:
        for k in range(dims.positions):
            if k%8==0:
                yield_to_benchmark()
            pos=dims.context//2+k
            target,=struct.unpack_from("<i",table,4*(chunk*dims.context+pos+1))
            row=data[k*dims.row_size:(k+1)*dims.row_size]
            can,active=archive.retained(row,target,dims.vocab)
            full=archive.pack_row(row)
            eff=archive.pack_row(can)
            restored=archive.decode_packet(eff[4:],dims.vocab)
            if archive.decode_packet(full[4:],dims.vocab)!=row or restored!=can:
                raise ValueError(f"Packet mismatch {chunk} {pos}")
            a=np.frombuffer(row,"<u2",offset=8)
            b=np.frombuffer(restored,"<u2",offset=8)
            if row[:8]!=restored[:8] or a[target]!=b[target] or not np.array_equal(a[dims.vocab:],b[dims.vocab:]):
                raise ValueError(f"Target/header/pad mismatch {chunk} {pos}")
            counts=(C.c_int*3)()
            tops=(C.c_int*3)()
            flag=dll.check_words(dims.vocab,a.ctypes.data,b.ctypes.data,*struct.unpack_from("<ff",row),counts,tops)
            if flag or counts[0]!=active:
                raise ValueError(f"Native sufficient-information mismatch {chunk} {pos} status {flag}")
            old=OLD.get((chunk,pos))
            if old and (old["sha256"],old["f"],old["e"],old["active"],old["target"])!=(
                    hashlib.sha256(row).hexdigest(),len(full),len(eff),active,target):
                raise ValueError(f"Previously seen row differs {chunk} {pos}")
            canonical.update(can)
            rows.append([pos,target,len(full),len(eff),*counts,*tops])
            f.write(full)
            e.write(eff)
    rec=dict(chunk=chunk,source_sha256=original.hexdigest(),canonical_sha256=canonical.hexdigest(),
             rows=rows,encode_wall=time.perf_counter()-start,encode_cpu=time.process_time()-cpu)
    for m,path in zip(MODELS,paths):
        rec[m+"_packet_sha256"]=digest(path)
        rec[m+"_bytes"]=path.stat().st_size
    put(meta,rec)
    if (STORE/"migration.json").is_file():
        release_chunk(chunk,rec)
    message("chunk_encoded",chunk=chunk,rows=len(rows),f=rec["lossless_bytes"],e=rec["effective_bytes"],
            elapsed=rec["encode_wall"])
    return rec


def assemble(mode,head,table,dims,recs):
    dst=STORE/(mode+".nka")
    tmp=dst.with_suffix(".nka.part")
    archive_hash=hashlib.sha256()
    output=hashlib.sha256(head+table)
    with tmp.open("wb") as f:
        def add(data):
            archive_hash.update(data)
            f.write(data)
        add(archive.PREFIX+archive.MODES[mode]+head+table)
        for r in recs:
            yield_to_benchmark()
            chunk_hash=hashlib.sha256()
            path=PARTS/(f"chunk-{r['chunk']:03d}."+mode)
            with path.open("rb") as part:
                for _ in r["rows"]:
                    size=archive.take(part,4)
                    n,=struct.unpack("<I",size)
                    if not 9<=n<=1+dims.row_size:
                        raise ValueError("Bad fragment packet length")
                    body=archive.take(part,n)
                    raw=archive.decode_packet(body,dims.vocab)
                    output.update(raw)
                    chunk_hash.update(raw)
                    add(size)
                    add(body)
                if part.read(1) or chunk_hash.hexdigest()!=r["source_sha256" if mode=="lossless" else "canonical_sha256"]:
                    raise ValueError(f"Re-read fragment differs {r['chunk']} {mode}")
        if mode=="lossless" and output.hexdigest()!=OID:
            raise ValueError("Assembled lossless stream differs from published SHA")
        add(archive.END+bytes.fromhex(OID)+output.digest())
        add(archive_hash.digest())
    tmp.replace(dst)
    return dict(archive_bytes=dst.stat().st_size,archive_sha256=archive_hash.hexdigest(),restored_sha256=output.hexdigest())


def verify_restore(mode,head,table,dims,recs,expected):
    yield_to_benchmark()
    archive_path=STORE/(mode+".nka")
    restored=STORE/"verified-restore.native"
    if (STORE/"migration.json").is_file() or shutil.disk_usage(STORE).free < dims.native_size+(512<<20):
        # Keep the unchanged production parser, decompressor, footer and file
        # checks; replace only the destination transport with a checking stream.
        prefix=head+table
        index=offset=prefix_offset=0
        checksum=hashlib.sha256()
        chunk_hash=hashlib.sha256()
        cap=dims.positions*dims.row_size
        class Sink:
            def write(self,block):
                nonlocal index,offset,prefix_offset,chunk_hash
                checksum.update(block)
                data=memoryview(block)
                first=min(len(data),len(prefix)-prefix_offset)
                if data[:first]!=prefix[prefix_offset:prefix_offset+first]:
                    raise ValueError("Streaming restore header mismatch")
                prefix_offset+=first
                data=data[first:]
                while data:
                    width=min(len(data),cap-offset)
                    chunk_hash.update(data[:width])
                    data=data[width:]
                    offset+=width
                    if offset==cap:
                        key="source_sha256" if mode=="lossless" else "canonical_sha256"
                        if index>=len(recs) or chunk_hash.hexdigest()!=recs[index][key]:
                            raise ValueError("Streaming restore chunk mismatch")
                        index+=1
                        offset=0
                        chunk_hash=hashlib.sha256()
                        yield_to_benchmark()
                return len(block)
        @contextmanager
        def destination(*unused):
            yield Sink()
        with patch.object(archive,"atomic_output",destination):
            actual=archive.restore(archive_path,restored)
        if not (index==dims.chunks and offset==0 and prefix_offset==len(prefix)
                and checksum.hexdigest()==expected["restored_sha256"]
                and digest(archive_path)==actual["archive_sha256"] and actual["native_sha256"]==OID
                and all(actual[k]==v for k,v in expected.items())):
            raise ValueError("Streaming restore verification failed")
        return {**actual,"restoration_output":"Full decode to an independent chunk and file SHA-256 sink"}
    result=subprocess.run([sys.executable,"-I",str(APP),"restore",str(archive_path),str(restored)],
                          stdout=subprocess.PIPE,check=True,text=True)
    actual=json.loads(result.stdout)
    if actual["native_sha256"]!=OID or any(actual[k]!=v for k,v in expected.items()):
        raise ValueError("Portable restore receipt differs")
    check=hashlib.sha256()
    with restored.open("rb") as f:
        prefix=archive.take(f,len(head)+len(table))
        assert prefix==head+table
        check.update(prefix)
        for r in recs:
            yield_to_benchmark()
            chunk_hash=hashlib.sha256()
            for _ in r["rows"]:
                raw=archive.take(f,dims.row_size)
                check.update(raw)
                chunk_hash.update(raw)
            if chunk_hash.hexdigest()!=r["source_sha256" if mode=="lossless" else "canonical_sha256"]:
                raise ValueError("Portable full-file restored chunk mismatch")
        assert not f.read(1)
    if check.hexdigest()!=actual["restored_sha256"] or digest(archive_path)!=actual["archive_sha256"]:
        raise ValueError("Independent post-restore file hash mismatch")
    # Exact named short-lived output of this verified restoration.
    restored.unlink()
    return {**actual,"restoration_output":"Full native file, independently read from disk"}


def main():
    STORE.mkdir(exist_ok=True,parents=True)
    PARTS.mkdir(exist_ok=True)
    cpu=bound_cpu()
    yield_to_benchmark()
    previous=HERE/"result.json"
    if previous.exists():
        result=json.loads(previous.read_bytes())
        if not all(digest(STORE/(m+".nka"))==result["archives"][m]["archive_sha256"] for m in MODELS):
            raise ValueError("Completed archive verification failed on resume")
        if "cleanup" not in result:
            from summarize import finish_cleanup
            finish_cleanup(json.loads((HERE/"chunks.json").read_bytes()),result)
        message("complete_archives_rechecked")
        return
    dll=check_build()
    head=byte_range(0,archive.NATIVE.size)
    dims=archive.layout(head)
    assert (dims.native_size,dims.rows,dims.chunks)==(12664728820,25500,100)
    table=byte_range(len(head),dims.table_size)
    ids=np.frombuffer(table,"<i4")
    assert np.all(ids>=0) and np.all(ids<dims.vocab)
    message("encoder_start",logical_cpu=cpu,tool_sha256=digest(APP),kernel_sha256=digest(STORE/"word-check.dll"))
    recs=[encode_chunk(dims,table,c,dll) for c in range(dims.chunks)]
    if (STORE/"migration.json").is_file():
        marker=STORE/"ingress-complete.json"
        while not marker.is_file():
            time.sleep(3)
        received=json.loads(marker.read_bytes())
        if (received["prefix_sha256"]!=hashlib.sha256(head+table).hexdigest() or received["bytes"]!=dims.native_size
                or [r["sha256"] for r in received["chunks"]]!=[r["source_sha256"] for r in recs]):
            raise ValueError("Acquisition and encoding records do not agree")
    else:
        while not SOURCE.is_file():
            time.sleep(5)
        if digest(SOURCE)!=OID:
            raise ValueError("Source hash at close does not match the registered object")
    published={}
    for mode in MODELS:
        message("assembly",mode=mode)
        expected=assemble(mode,head,table,dims,recs)
        published[mode]=verify_restore(mode,head,table,dims,recs,expected)
        message("restored_verified",mode=mode,**expected)
        if mode=="lossless" and (STORE/"migration.json").is_file():
            message("original_verified",bytes=dims.native_size,sha256=OID,
                    method="All ingress hashes matched; concatenated lossless restoration matched published complete SHA-256")
    from summarize import report
    report(recs,published,cpu,digest(STORE/"word-check.dll"))


if __name__=="__main__":
    main()
