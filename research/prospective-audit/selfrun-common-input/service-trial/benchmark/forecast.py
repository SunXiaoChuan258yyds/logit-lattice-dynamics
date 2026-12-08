"""Seal teacher packets, then forecast from sealed packet bytes and candidate arrays."""
import argparse
from pathlib import Path
import os
import sys
import tempfile
import time

from packets import KINDS, STUDY, admitted, np, r, read_packet, receipt_size, rounding, write_packet
from decisions import MATCHED, NAMES, aggregate, certify, eligible, inventory, partitions, point

sys.path.insert(0, str(STUDY/"heldout-layout"))
from inputs import binding, save

PANELS = ("early", "late")


def metadata(work):
    base = work/"captures"
    obj = r.read(base/"rows.json")
    v, rows, docs, rowsha = r.identity(base, obj["family"], fixture=True)
    ids = [d["id"] for d in obj["documents"]]
    assert v == 262144 and len(rows) == 24 and list(docs) == ids and len(ids) == 12
    assert all([row["doc"] for row in rows][2*i:2*i+2] == [d,d] for i, d in enumerate(ids))
    return v, obj, docs, rowsha


def scope(meta, panel):
    _, obj, docs, _ = meta
    start = 0 if panel == PANELS[0] else 6
    block = obj["documents"][start:start+6]
    ids = [d["id"] for d in block]
    indices = [i for d in ids for i in docs[d]]
    return block, ids, indices


def runtime():
    env = r.qeval(r.QEV)
    assert env[0].get_num_threads() == 1
    return env


def seal(work):
    base = work/"captures"
    v, obj, docs, rowsha = metadata(work)
    cap = r.read(base/"teacher-capture.json")
    assert cap["rows_sha256"] == rowsha and cap["sha256"] == r.digest(base/"teacher.npy")
    z = np.load(base/"teacher.npy", mmap_mode="r", allow_pickle=False)
    assert z.shape == (24,v) and z.dtype.str == "<f4" and np.isfinite(z).all()
    env = runtime()
    final = work/"packets"
    output = {}
    with r.compiled_writer(r.WRITER, r.ZIG) as (emit, provenance), tempfile.TemporaryDirectory(dir=work) as tmp:
        assert admitted(provenance)
        rounding()
        temp = Path(tmp)
        for d, ix in docs.items():
            output[d] = {kind:write_packet(temp, kind, d, z[ix], v, rowsha, env, emit) for kind in KINDS}
            native = receipt_size("native", output[d]["native"])
            assert native == r.WIRE.size + len(ix)*(v+8)
            assert all(0 <= native - receipt_size(k, output[d][k]) < 4*len(ix) for k in KINDS)
        rounding()
        final.mkdir(exist_ok=True)
        for file in temp.iterdir():
            dst = final/file.name
            if dst.exists():
                assert dst.read_bytes() == file.read_bytes()
            else:
                file.rename(dst)
    torch = env[0]
    return dict(family=obj["family"], vocab=v, rows_sha256=rowsha, teacher_sha256=cap["sha256"],
                input_sha256=obj["documents_sha256"], writer=provenance, files=output,
                qeval_sha256=r.digest(r.QEV), torch=str(torch.__version__),
                torch_library_sha256=r.digest(Path(torch.__file__).parent/"lib/torch_cpu.dll"))


def load_arrays(work, names, rowsha, v):
    arrays, hashes = {}, {}
    for a in names:
        base = work/"captures"
        rec = r.read(base/(a+"-capture.json"))
        path = base/(a+".npy")
        assert rec["rows_sha256"] == rowsha and rec["sha256"] == r.digest(path)
        mat = np.load(path, allow_pickle=False, mmap_mode="r")
        assert mat.dtype.str == "<f4" and mat.shape == (24,v) and np.isfinite(mat).all()
        arrays[a], hashes[a] = mat, rec["sha256"]
    return arrays, hashes


def packet_block(work, kind, ids, meta, sealed, folder=None):
    v, _, docs, rowsha = meta
    folder = work/"packets" if folder is None else folder
    return [row for d in ids for row in read_packet(folder, kind, d, len(docs[d]), v, rowsha,
                                                    sealed["files"][d][kind])]


def forecast(work, sealed_path, lock):
    # Import numerical libraries and the sparse point backend before putting the
    # file-open guard in place. No forecast function accepts a dense teacher.
    env = runtime()
    def guard(event, args):
        if event == "open" and isinstance(args[0], (str,bytes,os.PathLike)):
            name = Path(os.fsdecode(args[0])).name.lower()
            if name in ("teacher.npy","teacher.gguf") or "reveal" in name:
                raise PermissionError("Blind forecast attempted to open " + name)
    sys.addaudithook(guard)
    binding(sealed_path, lock)
    sealed = r.read(sealed_path)
    meta = metadata(work)
    v, _, _, rowsha = meta
    assert v == sealed["vocab"] and rowsha == sealed["rows_sha256"] and admitted(sealed["writer"])
    mats, hashes = load_arrays(work, NAMES, rowsha, v)
    menus = inventory(NAMES, "batch")
    menus["/".join(MATCHED)] = MATCHED
    result = {}
    for panel in PANELS:
        _, ids, ix = scope(meta, panel)
        arrays = {a:mat[ix] for a, mat in mats.items()}
        parts = partitions(arrays)
        result[panel] = {}
        for kind in KINDS:
            start = time.perf_counter()
            rows = packet_block(work, kind, ids, meta, sealed)
            cert = certify(kind, rows, arrays, menus, parts, True, ablation=True)
            picks = point(kind, rows, arrays, menus, env)
            leaveout = {}
            for j, d in enumerate(ids):
                remaining = [i for i in range(len(ix)) if i//2 != j]
                bounds = aggregate(cert["row_base"], cert["row_header"], remaining)
                means = {a:r.mean([values[i] for i in remaining]) for a, values in picks["rows"].items()}
                leaveout[d] = dict(bounds=bounds, eligible=eligible(menus, bounds),
                                   picks={k:min(m,key=lambda a:(means[a],a)) for k,m in menus.items()})
            result[panel][kind] = dict(certificate=cert, point=picks, leaveout=leaveout,
                                       documents=ids, indices=ix)
            print(panel,kind,round(time.perf_counter()-start, 2),flush=True)
    return dict(rows_sha256=rowsha, candidates=hashes, packet_lock=lock, seal_sha256=r.digest(sealed_path),
                menus=menus, panels=result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("seal","forecast"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seal", type=Path)
    ap.add_argument("--packet-lock")
    args = ap.parse_args()
    if args.stage == "forecast" and not (args.seal and args.packet_lock):
        ap.error("The forecast requires --seal and --packet-lock")
    output = seal(args.work) if args.stage == "seal" else forecast(args.work, args.seal, args.packet_lock)
    save(args.out, output)
    print(args.out, r.digest(args.out), flush=True)
