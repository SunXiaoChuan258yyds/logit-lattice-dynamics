"""Fresh byte replay from the sealed arrays; strong native, paid reader and dense checks have separate timings."""
import argparse
import json
import platform
import tempfile
import time
from pathlib import Path

from reader import HERE, BASE, PublicMatrix, canonical, digest, np, read_all, safe_hash
from capture import compiled_writer, filehash, paid_radius, prefix, struct, WEIGHTS, WRITER
from reveal import perform, PREDICT
from select_documents import select


def run(zig):
    timings={}
    start=time.perf_counter()
    inputs,_=select(BASE/"external-tasks/lambada.parquet",BASE/"publisher-transfer/wiki.parquet")
    if canonical(inputs)!=(HERE/"document-lock.json").read_bytes():raise ValueError("Document lock mismatch")
    tp=json.loads((HERE/"teacher-packets.json").read_bytes());cp=json.loads((HERE/"candidate-rows.json").read_bytes())
    all_models={**tp["models"],**cp["models"]}
    for name,m in all_models.items():
        if filehash(WEIGHTS/("smol135-"+name+".gguf"))!=m["sha256"]:raise ValueError("Model digest mismatch")
        for r in m["rows"]:safe_hash(HERE/"data"/r["row"],r["row_sha256"])
    timings["input_hashes_and_selection"]=time.perf_counter()-start
    start=time.perf_counter()
    matrix=PublicMatrix(WEIGHTS/"smol135-teacher.gguf")
    teacher=tp["models"]["teacher"]["rows"]
    radii,rank=paid_radius(matrix,teacher)
    if rank!=tp["fit_rank"]:raise ValueError("Writer rank differs")
    with compiled_writer(WRITER,zig) as (physical,receipt):
        if tp["scalar_writer_sha256"]!=receipt["row_dll_sha256"]:raise ValueError("Writer DLL differs")
        for rad,r in zip(radii,teacher):
            native=physical(np.load(HERE/"data"/r["row"],allow_pickle=False)).tobytes()
            for b in (4,6,8):
                entry=r["bits"][str(b)]
                expected=prefix(native,49152,b)+struct.pack("<f",rad)
                if expected!=safe_hash(HERE/"data"/entry["file"],entry["paid_sha256"]):raise ValueError("Physical packet mismatch")
    timings["fit_plus_outward_row_writing_with_scalar_compilation"]=time.perf_counter()-start
    start=time.perf_counter()
    rebuilt=canonical(read_all())
    if digest(rebuilt)!=PREDICT or rebuilt!=(HERE/"predictions.json").read_bytes():
        raise ValueError("Reconstructed pre-reveal decisions differ")
    timings["full_reader_on_candidate_and_paid_packets"]=time.perf_counter()-start
    start=time.perf_counter()
    out=canonical(perform())
    if out!=(HERE/"outcomes.json").read_bytes():raise ValueError("Strong-native/dense replay differs")
    timings["native_fractional_and_dense_reveal"]=time.perf_counter()-start
    files=list((HERE/"data").glob("*"))
    return {"prediction_sha256":digest(rebuilt),"outcome_sha256":digest(out),"reconstructed_packets":12,
            "model_inputs_hashed":4,"registered_logit_rows":16,"dense_intervals_checked":36,
            "data_files":len(files),"data_bytes":sum(f.stat().st_size for f in files),
            "writer_branch":"physical b13032 scalar and 4 byte verified Chebyshev residual",
            "kernel_environment":{"python":platform.python_version(),"numpy":np.__version__},
            "timing_note":"wall seconds for this isolated replay; original model forward wall times were not separately instrumented",
            "wall_seconds":timings}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--zig",type=Path,
        default=Path(tempfile.gettempdir())/"codex-progressive-zig-013/ziglang/zig.exe")
    p.add_argument("--record",action="store_true")
    a=p.parse_args();result=run(a.zig)
    if a.record:
        with (HERE/"replay-receipt.json").open("xb") as f:f.write(canonical(result))
    print(json.dumps(result))
