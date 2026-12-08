"""Generate high-precision captures and physical packets, then acquire nine checked variants."""
import argparse
from collections import Counter
import itertools
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from inputs import FAMILIES, HERE, REG, ROOT, STUDY, WORK, binding, read, save, sha

sys.path.insert(0, str(STUDY))
import capture
import menus
from rank_native_api import Runtime
from rank_native_gguf import inspect

INPUTS = "041ece2598cfab66a90f66e40334166c67841af1"
BASE = ROOT.parent
BIN = BASE/"native-cache/bin"
SOURCE = BASE/"publisher-transfer/weights"
PREFLIGHT = STUDY.parent/"publisher-transfer/preflight.json"
ROLES = {"d":"down", "g":"gate", "u":"up"}
RECIPES = tuple(sorted(["ddd","ggg","uuu"]+["".join(x) for x in itertools.permutations("dgu")]))


def metadata(f):
    binding(HERE/"PROTOCOL.md", REG)
    binding(HERE/"inputs.json", INPUTS)
    for name, wanted in menus.EXECUTABLES.items():
        assert sha(BIN/name) == wanted, name
    record = read(HERE/"inputs.json")
    docs = WORK/"documents.json"
    assert sha(docs) == record["documents_sha256"]
    ref = SOURCE/(f+"-teacher.gguf")
    assert sha(ref) == read(PREFLIGHT)["files"][f+"-teacher"]["sha256"]
    capture.VOCAB[f] = FAMILIES[f][1]
    dest = WORK/f
    dest.mkdir(parents=True, exist_ok=True)
    return ref, dest, read(docs), sha(docs)


def acquire(f, name, path, wanted, rt, dest, docs, docs_sha):
    args = SimpleNamespace(family=f, registration=REG, threads=4)
    return capture.capture_model(args, rt, dest, name, path, wanted, docs, docs_sha, menus.EXECUTABLES["llama.dll"])


def teacher(f):
    ref, dest, docs, docs_sha = metadata(f)
    acquire(f, "teacher", ref, sha(ref), Runtime(BIN), dest, docs, docs_sha)


def packets(f):
    from importlib.util import spec_from_file_location, module_from_spec
    import readers as r
    import torch
    spec = spec_from_file_location("bitmap",STUDY/"census/mixed-record/bitmap/run.py")
    bm = module_from_spec(spec)
    spec.loader.exec_module(bm)
    ref, dest, docs, docs_sha = metadata(f)
    torch_meta = dict(version=str(torch.__version__),git=torch.version.git_version,
                      capability=torch.backends.cpu.get_cpu_capability(),binary=sha(Path(torch.__file__).parent/"lib/torch_cpu.dll"),
                      qeval_sha256=sha(r.QEV))
    assert (torch_meta["version"],torch_meta["git"],torch_meta["capability"],torch_meta["binary"]) == (
        "2.6.0+cpu","2236df1770800ffea5697b11b0bb0d910b2e59e1","AVX2","a3c7f13b2ff03c049487facd12e87df2f915db09d22c935eb85a4ae3d6119bcd")
    assert torch_meta["qeval_sha256"] == read(STUDY/"records/smol135/packets.json")["qeval_sha256"]
    if not (dest/"packets").exists():
        r.pack(dest,f,r.ZIG,fixture=True)  # frame check below pins the new vocabulary, counts and document IDs
    v, rows, frame, rowsha = r.identity(dest,f,fixture=True)
    assert v == FAMILIES[f][1] and list(frame) == [a["id"] for a in docs] and list(map(len,frame.values()))==[2]*12
    src = dest/"packets"
    pkg = r.read(src/"packets.json")
    runtime = r.qeval(r.QEV)
    assert runtime[0].get_num_threads()==1
    z = r.checked_arrays(dest,("teacher",),(24,v),rowsha,"teacher-capture.json")[0]["teacher"]
    packets = {}
    from mixed_record import encode
    for d,idxs in frame.items():
        native = next(r.native_rows(src,d,2,v,rowsha,pkg["docs"][d]["native"]))
        files = dict(native=pkg["docs"][d]["native"], topk=pkg["docs"][d]["topk"])
        files["intmixed"]=encode(src,src/(d+".mix8"),d,2,v,rowsha,pkg["docs"][d])
        for kind in bm.FORMATS:
            out = src/(d+"."+kind)
            rec, expected = bm.write_doc(out,kind,d,idxs,v,rowsha,z,native,runtime)
            rows_checked = bm.read_doc(out,kind,d,2,v,rowsha,rec)
            import numpy as np
            assert all(np.array_equal(i,di) and np.array_equal(lp.view("<u4"),dl.view("<u4"))
                       for (i,lp),(_,di,dl) in zip(expected,rows_checked,strict=True))
            assert rec["bytes"]<=files["native"]["8"]["bytes"]
            files[kind] = rec
        packets[d] = files
    save(HERE/(f+"-packets.json"), dict(family=f,registration=REG,input_commit=INPUTS,
         teacher_array_sha256=sha(dest/"teacher.npy"),rows_sha256=rowsha,inputs_sha256=docs_sha,
         writer=pkg["writer"],torch=torch_meta,files=packets,v=v))


def candidates(f,lock):
    binding(HERE/(f+"-packets.json"),lock)
    ref, dest, docs, docs_sha = metadata(f)
    rt = Runtime(BIN)
    ref_table = inspect(ref,tensor_table=True)
    specs, manifest = {},{}
    blocks,v = FAMILIES[f]
    def build(alias,selected):
        log=dest/(alias+"-quantize.log")
        with tempfile.TemporaryDirectory(prefix="gguf-"+alias+"-",dir=dest) as tmp:
            fp=Path(tmp)/"model.gguf"
            options=["--token-embedding-type","q4_0","--output-tensor-type","q4_0"]
            for n in sorted(selected):
                options.extend(["--tensor-type",n+"=q8_0"])
            cmd=[str(BIN/"llama-quantize.exe"),*options,str(ref),str(fp),"Q4_0","4"]
            start=time.perf_counter()
            with log.open("wb" if not log.exists() else "ab") as stream:
                subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=True)
            elapsed=time.perf_counter()-start
            tab=inspect(fp,tensor_table=True)
            assert set(tab)==set(ref_table) and all(tab[n]["shape"]==t["shape"] for n,t in ref_table.items())
            if selected:
                assert {n for n in tab if tab[n]["sha256"]!=base[n]["sha256"]} == set(selected)
                assert all(base[n]["type"]=="Q4_0" and tab[n]["type"]=="Q8_0" for n in selected)
                assert all(all(tab[n][k]==base[n][k] for k in ("type","shape","bytes","sha256")) for n in tab if n not in selected)
            record=dict(sha256=sha(fp),gguf_bytes=fp.stat().st_size,payload_bytes=sum(t["bytes"] for t in tab.values()),
                type_counts=dict(Counter(t["type"] for t in tab.values())),promoted=sorted(selected),
                promoted_elements=sum(tab[n]["bytes"]//34*32 for n in selected), tensor_types={n:t["type"] for n,t in tab.items()},
                tensor_payload_sha256={n:t["sha256"] for n,t in tab.items()},quantizer_options=options,
                quantizer_sha256=menus.EXECUTABLES["llama-quantize.exe"],log_sha256=sha(log),quantize_seconds=elapsed)
            if selected:
                cap=acquire(f,alias,fp,record["sha256"],rt,dest,docs,docs_sha)
                assert cap["weight_bytes"]==record["gguf_bytes"]
                manifest[alias]=cap["sha256"]
                record.update(capture_sha256=sha(dest/(alias+"-capture.json")),capture_seconds=cap["seconds"])
            return tab, record
    base, control=build("baseline",[])
    for alias in RECIPES:
        names=[f"blk.{i}.ffn_{ROLES[alias[i%3]]}.weight" for i in range(blocks)]
        _, specs[alias]=build(alias,names)
    for field in ("gguf_bytes","payload_bytes","promoted_elements"):
        assert len({s[field] for s in specs.values()})==1,field
    assert len(set(manifest.values()))==9
    save(dest/"candidates-capture.json",dict(array_sha256=manifest,rows_sha256=sha(dest/"rows.json")))
    save(HERE/(f+"-objects.json"),dict(family=f,reference_sha256=sha(ref),packet_lock=lock,recipes=specs,baseline=control))


if __name__ == "__main__":
    a=argparse.ArgumentParser()
    a.add_argument("stage",choices=("teacher","packets","candidates"))
    a.add_argument("family",choices=FAMILIES)
    a.add_argument("--lock")
    args=a.parse_args()
    if args.stage=="candidates":
        candidates(args.family,args.lock)
    else:
        {"teacher":teacher,"packets":packets}[args.stage](args.family)
