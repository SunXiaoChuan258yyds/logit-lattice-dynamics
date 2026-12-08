"""Replay the Halocline row method on four registered positions and one top-disagreement diagnostic."""
import argparse
import ctypes as C
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable]="1"
import numpy as np

HERE = Path(__file__).resolve().parent
DEMAND = HERE.parents[2]
ROOT = next(p for p in HERE.parents if (p / "verify_core_tables.py").exists())
REVS = ("0fc23975b3da6b066dcd43460bf5f8228827ed1b","42aa54a85e0d0d3d3af884f0bdc7c8ef8559ab51","5ac1e0034161fee3dbd01f131283abb4e5ad3bcc")
GATE = "b52b70e8d2337722218a0809b4a52a558647d40e392f709bbfeccce29a98527a"
BENCH = "4a4dbf53e50aa3e9b39e8090cb514e54b26183c2f5cae2b1338a8d0494fb47e4"
FIELDS = ["chunk","pos","target","nll","nll_base","kld","same_top","top","top_base","dlogp_top_base"]


class Result(C.Structure):
    _fields_ = [("ids",C.c_int64*6),("scores",C.c_double*4),("text",C.c_char*384),("length",C.c_int)]


def h(data):
    return sha256(data).hexdigest()


def get(path):
    return json.loads(path.read_bytes())


def row_source(root):
    copies=[]
    trees = [(rev,root/rev) for rev in REVS] if all((root/rev).is_dir() for rev in REVS) else [("single supplied tree",root)]
    for _,tree in trees:
        gate=(tree/"include/halo/program/ppl_gate.hpp").read_bytes()
        bench=(tree/"src/program/bench_main.cpp").read_bytes()
        assert h(gate)==GATE and h(bench)==BENCH
        copies.append(gate)
    data=copies[0]
    block=data[data.index(b"    bool row(int64_t pos,"):data.index(b"    int fd_ = -1;")].rstrip()
    assert block.count(b"std::fprintf(")==1 and block.count(b"return true;")==1
    return block,[name for name,_ in trees]


def archive_rows(path, positions, expected, decoder):
    # Bind all compressed bytes; expand only the registered rows.
    with path.open("rb") as f:
        check=sha256()
        for part in iter(lambda:f.read(1<<20),b""):
            check.update(part)
        assert check.hexdigest()==expected["archive_sha256"]
        f.seek(0)
        assert f.read(9) == b"NKARCH1\x00"+(b"E" if path.stem=="effective" else b"L")
        head=f.read(20)
        magic,ctx,v,chunks=struct.unpack("<8sIii",head)
        assert (magic,ctx,v,chunks)==(b"_logits_",768,248320,1)
        tokens=f.read(4*ctx)
        chosen={}
        for j in range(ctx//2,ctx-1):
            size=struct.unpack("<I",f.read(4))[0]
            if j in positions:
                chosen[j]=decoder(f.read(size),v)
            else:
                f.seek(size,1)
        footer=f.read()
        assert len(footer)==104 and footer[8:40].hex()==expected["native_sha256"] and footer[40:72].hex()==expected["restored_sha256"]
    return tokens,chosen


def score(lib, formatter, ctx, v, count, chunk, pos, tokens, raw, logits):
    out=Result()
    words=(C.c_uint16*(len(raw)//2)).from_buffer_copy(raw)
    offset=20+4*ctx*count+(chunk*(ctx//2-1)+pos-ctx//2)*len(raw)
    ok=lib.halo_row(ctx,v,count,chunk,pos,offset,tokens.ctypes.data,C.addressof(words),logits.ctypes.data,
                    formatter.expf,formatter.log,formatter.__stdio_common_vsprintf,C.byref(out))
    assert ok and out.length==len(out.text)
    a,b,c,s,t,u=out.ids
    nll,base,kl,dlogp=out.scores
    return dict(zip(FIELDS,(a,b,c,nll,base,kl,s,t,u,dlogp))),out.text.decode("ascii")


def run(source, raw, archive_path, zig):
    assert __debug__ and os.name=="nt"
    C.windll.kernel32.GetCurrentProcess.restype=C.c_void_p
    handle=C.windll.kernel32.GetCurrentProcess()
    process,system=C.c_size_t(),C.c_size_t()
    kernel=C.windll.kernel32
    assert kernel.GetProcessAffinityMask(C.c_void_p(handle),C.byref(process),C.byref(system))
    assert kernel.SetProcessAffinityMask(C.c_void_p(handle),C.c_size_t(1<<(process.value.bit_length()-1)))
    cross=DEMAND/"cross-evaluator"
    ranges=get(cross/"ranges.json")
    metadata=get(cross/"encoded.json")
    scores=get(cross/"scores/target.json")
    forward=get(cross/"forwards/target.json")
    previous=get(DEMAND/"native-archive/scalar-check.json")
    cp,ctx,v=147,768,248320
    registered=ranges["sample"][str(cp)]
    assert registered==[659,678,749,751]
    disagreement=min(x["position"] for x in scores["rows"] if x["chunk"]==cp and x["same_top"]==0)
    pos=sorted(set(registered)|{disagreement})
    infos={x["position"]:x for x in metadata["selected_rows"] if x["chunk"]==cp and x["position"] in pos}
    old={x["position"]:x for x in scores["rows"] if x["chunk"]==cp and x["position"] in pos}
    header=(raw/"header.bin").read_bytes()
    assert h(header)==ranges["header_sha256"]
    tokens=np.frombuffer(header,dtype="<i4",offset=20).reshape(-1,ctx)[cp]
    arrays=[a for a in forward["arrays"] if a["chunk"]==cp]
    assert len(arrays)==1 and arrays[0]["shape"]==[383,v]
    assert arrays[0]["sha256"]==previous["physical_forward_array_sha256"]
    logits=np.load(raw/"candidate-rows/target/147.npy",allow_pickle=False,mmap_mode="r")
    assert list(logits.shape)==arrays[0]["shape"] and logits.dtype==np.dtype("<f4")
    native={}
    for j in pos:
        seg,=[s for s in ranges["segments"] if s["chunk"]==cp and s["first"]<=j<s["stop"]]
        with (raw/"ranges"/seg["file"]).open("rb") as f:
            f.seek((j-seg["first"])*ranges["row_bytes"])
            row=f.read(ranges["row_bytes"])
        assert h(row)==infos[j]["native_sha256"]
        native[j]=row
    sys.path.insert(0,str(DEMAND/"native-archive"))
    from archive import decode_packet
    stamps=get(archive_path/"roundtrip.json")
    official=get(DEMAND/"native-archive/public-v11.json")["physical_repack_and_restore"]
    assert all(stamps["effective"][k]==val for k,val in official.items())
    packets={}
    for which in ("lossless","effective"):
        table,packets[which]=archive_rows(archive_path/(which+".nka"),pos,stamps[which],decode_packet)
        assert table==tokens.tobytes()
    method,trees=row_source(source)
    template=(HERE/"row_adapter.cpp").read_bytes()
    marker=b"    // INSERT_UNCHANGED_UPSTREAM_ROW"
    assert template.count(marker)==1
    unit=template.replace(marker,method)
    compile_flags=["clang","-target","x86_64-pc-windows-msvc","-nostdinc","-ffreestanding","-fno-exceptions",
                   "-fno-rtti","-fno-fast-math","-ffp-contract=off","-O1","-c","gate.cpp","-o","gate.obj"]
    link_flags=["lld-link","/dll","/noentry","/nodefaultlib","/timestamp:0","/export:halo_row","/out:gate.dll","gate.obj"]
    result=[]
    with TemporaryDirectory(prefix="halocline-row-") as td:
        tmp=Path(td)
        (tmp/"gate.cpp").write_bytes(unit)
        for flags in (compile_flags,link_flags):
            subprocess.run([str(zig),*flags],cwd=tmp,check=True)
        binary=h((tmp/"gate.dll").read_bytes())
        lib=C.CDLL(str(tmp/"gate.dll"))
        p=C.c_void_p
        lib.halo_row.argtypes=[C.c_int]*5+[C.c_uint64,p,p,p,p,p,p,p]
        lib.halo_row.restype=C.c_int
        crt_path=Path(os.environ["SystemRoot"])/"System32/ucrtbase.dll"
        crt=C.CDLL(str(crt_path))
        assert crt.fegetround()==0 and crt._controlfp(0,0)==0x8001f
        try:
            for j in pos:
                z=logits[j-ctx//2]
                assert np.isfinite(z).all()
                raw_row=native[j]
                assert raw_row==packets["lossless"][j]
                actual,line=score(lib,crt,ctx,v,1,0,j,tokens,raw_row,z)
                full,full_line=score(lib,crt,ctx,v,ranges["total_chunks"],cp,j,tokens,raw_row,z)
                assert full==dict(actual,chunk=cp) and full_line.split("\t",1)[1]==line.split("\t",1)[1]
                for which in packets:
                    rebuilt,other_line=score(lib,crt,ctx,v,1,0,j,tokens,packets[which][j],z)
                    assert rebuilt==actual and line==other_line
                    assert b"".join(struct.pack("<d",rebuilt[k]) for k in ("nll","nll_base","kld","dlogp_top_base"))==b"".join(
                        struct.pack("<d",actual[k]) for k in ("nll","nll_base","kld","dlogp_top_base"))
                # Independent max IDs and candidate log partition using binary64 exponentials and fsum.
                scale,minimum=struct.unpack_from("<ff",raw_row)
                words=np.frombuffer(raw_row,dtype="<u2",offset=8,count=v)
                lb=words.astype("<f4")*np.float32(scale)+np.float32(minimum)
                top,base_top=int(np.argmax(z)),int(np.argmax(lb))
                partition=math.fsum(np.exp((z-z[top]).astype(np.float64)))
                lse=np.float32(z[top]+np.float32(math.log(partition)))
                dlogp=abs(float(np.float32(z[base_top]-lse))-float(lb[base_top]))
                assert actual["target"]==int(tokens[j+1])==old[j]["target"]
                assert (actual["top"],actual["top_base"],actual["dlogp_top_base"])==(top,base_top,dlogp)
                assert all(actual[k]==old[j][k] for k in ("nll","nll_base","kld","same_top"))
                result.append(dict(original_ordinal=cp,position=j,selection="registered" if j in registered else "first frozen top disagreement",
                                   logits_sha256=h(z.tobytes()),native_row_sha256=h(raw_row),
                                   effective_row_sha256=h(packets["effective"][j]),changed_bytes=sum(a!=b for a,b in zip(raw_row,packets["effective"][j])),
                                   dlogp_inputs=dict(candidate_logit_at_base_top=float(z[base_top]),
                                                     candidate_lse_from_independent_sum=float(lse),base_max_logp=float(lb[base_top])),
                                   recorded_fields=actual,original_archive_line=full_line.rstrip("\n"),
                                   one_chunk_line=line.rstrip("\n"),all_ten_fields_and_printed_line_equal=True))
        finally:
            from _ctypes import FreeLibrary
            FreeLibrary(lib._handle)
    return dict(upstream="T-Crypt/halocline",source_commits=REVS,source_trees_physically_compared=trees,upstream_header_sha256=GATE,upstream_bench_main_sha256=BENCH,
                exact_method_sha256=h(method),adapter_sha256=h(template),translation_unit_sha256=h(unit),dll_sha256=binary,
                zig_version=subprocess.check_output([str(zig),"version"],text=True).strip(),compile=compile_flags,link=link_flags,
                ucrt_sha256=h(crt_path.read_bytes()),cuda=False,worker_cpu_count=1,candidate=forward["weight"],context=ctx,
                vocab=v,original_chunk=cp,native_fixture_chunk=0,scored_positions_in_chunk=383,actual_rows_tested=len(result),
                physical_forward_array_sha256_from_prior_full_read=arrays[0]["sha256"],source_header_sha256=h(header),
                source_archives={k:{field:stamps[k][field] for field in ("archive_sha256","native_sha256","restored_sha256")} for k in packets},
                fields=FIELDS,rows=result,registered_positions=registered,first_disagreement_diagnostic=disagreement,
                registered_tsv_sha256=h("".join(r["one_chunk_line"]+"\n" for r in result if r["position"] in registered).encode("ascii")),
                formatted_tsv_sha256=h("".join(r["one_chunk_line"]+"\n" for r in result).encode("ascii")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT.parent/"supplement-review-evidence/halocline-files")
    p.add_argument("--raw",type=Path,default=ROOT.parent/"public-bpw-replay")
    p.add_argument("--archive",type=Path,default=ROOT.parent/"native-archive-validation")
    p.add_argument("--zig",type=Path,default=Path(os.environ.get("TEMP","."))/"codex-selfrun-zig-013/ziglang/zig.exe")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    report=run(a.source,a.raw,a.archive,a.zig)
    payload=(json.dumps(report,indent=2,sort_keys=True)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(payload)
    print(report["actual_rows_tested"],"rows x 10 fields matched",report["formatted_tsv_sha256"])
