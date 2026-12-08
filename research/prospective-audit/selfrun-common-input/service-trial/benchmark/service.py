"""Measured writer and request service, including real isolated llama.cpp calls."""
import argparse
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
import traceback

from forecast import PANELS, binding, metadata, packet_block, runtime, scope
from packets import KINDS, admitted, np, r, rounding, write_packet
from decisions import NAMES, certify, dense_certificate, dense_point, inventory, partitions, point, roster

HERE = Path(__file__).resolve().parent


def cpu_ticks():
    idle, kernel, user = (wintypes.FILETIME() for _ in range(3))
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        raise ctypes.WinError()
    return tuple(t.dwHighDateTime*(2**32) + t.dwLowDateTime for t in (idle,kernel,user))


def timed(log, name, fn, *args):
    before = cpu_ticks()
    cpu, wall = time.process_time_ns(), time.perf_counter_ns()
    value = fn(*args)
    elapsed = (time.perf_counter_ns()-wall)/1e9
    own = (time.process_time_ns()-cpu)/1e9
    idle, kernel, user = [b-a for a,b in zip(before,cpu_ticks(), strict=True)]
    log[name] = dict(wall_s=elapsed, client_cpu_s=own,
                     system_busy_fraction=1-idle/(kernel+user) if kernel+user else None)
    return value


def server(pipe):
    sys.path.insert(0, str(HERE.parent/"acquisition"))
    from live_worker import forward
    pipe.send(True)
    try:
        while (message := pipe.recv()) is not None:
            try:
                pipe.send((True, forward(*message)))
            except Exception:
                pipe.send((False, traceback.format_exc()))
    finally:
        pipe.close()


@contextmanager
def worker(log):
    conn, child = multiprocessing.Pipe()
    proc = multiprocessing.Process(target=server, args=(child,), daemon=True)
    def start():
        proc.start()
        child.close()
        assert conn.recv() is True
    timed(log, "native_worker_start", start)
    def call(alias, docs, context, stages, label):
        def exchange():
            conn.send((alias, docs, context))
            ok, out = conn.recv()
            if not ok:
                raise RuntimeError(out)
            return out
        arr, info = timed(stages, label, exchange)
        assert arr.dtype.str == "<f4" and arr.shape == (2*len(docs),262144)
        stages[label]["native"] = info
        return arr
    try:
        yield call
    finally:
        conn.send(None)
        conn.close()
        proc.join()
        assert proc.exitcode == 0


def rawhash(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def dense_files(directory, doc_ids, matrix, v, rowsha):
    receipts = {}
    for j,d in enumerate(doc_ids):
        data = r.document_header(b"FP32", 2, v, rowsha, d) + matrix[2*j:2*j+2].tobytes()
        with (directory/(d+".fp32")).open("xb") as stream:
            stream.write(data)
        receipts[d] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    return receipts


def dense_read(directory, ids, v, rowsha, expected):
    rows = []
    for d in ids:
        raw = (directory/(d+".fp32")).read_bytes()
        assert raw[:r.WIRE.size] == r.document_header(b"FP32", 2, v, rowsha, d)
        assert expected[d] == dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        rows.append(np.frombuffer(raw, "<f4", offset=r.WIRE.size).reshape(2,v))
    return np.concatenate(rows)


def write_all(directory, ids, z, v, rowsha, kind, env, emit):
    return {d:write_packet(directory, kind, d, z[2*j:2*j+2], v, rowsha, env, emit)
            for j,d in enumerate(ids)}


def perform_writes(meta, call, env, emit, sealed, panel, context, zhash, directory):
    docs, ids, _ = scope(meta, panel)
    v, _, _, rowsha = meta
    result = {}
    for kind in (*KINDS,"fp32"):
        out = directory/kind
        out.mkdir()
        stages = {}
        z = call("teacher", docs, context, stages, "teacher")
        if kind == "fp32":
            receipts = timed(stages, "write", dense_files, out, ids, z, v, rowsha)
        else:
            receipts = timed(stages, "write", write_all, out, ids, z, v, rowsha, kind, env, emit)
            assert receipts == {d:sealed["files"][d][kind] for d in ids}
        assert rawhash(z) == zhash
        result[kind] = dict(stages=stages, receipts=receipts, calls=1)
    return result


def compact(result):
    return {k:result[k] for k in ("bounds","eligible","rejected_headers") if k in result}


def measured_cell(meta, context, call, env, directory, sealed, forecasts, panel, request, rep, hashes, writes):
    v, _, _, rowsha = meta
    docs, ids, _ = scope(meta,panel)
    menus = inventory(NAMES,request)
    names = roster(menus)
    common = {}
    arrays = {a:call(a, docs, context, common, a) for a in names}
    assert all(rawhash(z) == hashes[a] for a,z in arrays.items())
    # Reuse the live arrays. For robust methods charge the same partition
    # computation once per request. It is unnecessary for point-only decisions.
    parts = timed(common,"candidate_partitions",partitions,arrays)
    first = (rep + PANELS.index(panel)) % 4
    methods = ["direct","pure","mixed","native"]
    order = methods[first:] + methods[:first]
    out = {}
    reference = forecasts["panels"][panel]
    for kind in [*order, "fp32"]:
        stages = {}
        if kind in ("direct","fp32"):
            if kind == "direct":
                z = call("teacher", docs, context, stages, "teacher")
            else:
                z = timed(stages, "read", dense_read, directory/kind, ids, v, rowsha, writes[kind]["receipts"])
            assert rawhash(z) == hashes["teacher"]
            picks = timed(stages, "point", dense_point, z, arrays, menus)
            box = timed(stages, "certify", dense_certificate, z, arrays, menus, parts)
            out[kind] = dict(stages=stages, point=picks["picks"], certified=compact(box),
                             direct_teacher_calls=int(kind=="direct"), fallback_teacher_calls=0)
        else:
            rows = timed(stages, "read", packet_block, None, kind, ids, meta, sealed, directory/kind)
            picks = timed(stages, "point", point, kind, rows, arrays, menus, env)
            box = timed(stages, "certify", certify, kind, rows, arrays, menus, parts, True)
            truth = reference[kind]
            assert picks["picks"] == {k:truth["point"]["picks"][k] for k in menus}
            assert box["eligible"] == {k:truth["certificate"]["eligible"][k] for k in menus}
            assert all(pair == truth["certificate"]["bounds"][k] for k,pair in box["bounds"].items())
            unresolved = {k:m for k,m in menus.items() if not box["eligible"][k]}
            final = {k:actions[0] for k,actions in box["eligible"].items() if actions}
            fallback = None
            if unresolved:
                z = call("teacher", docs, context, stages, "fallback_teacher")
                assert rawhash(z) == hashes["teacher"]
                fallback = timed(stages, "fallback_score", dense_certificate, z, arrays, unresolved, parts)
                final.update({k:vals[0] for k,vals in fallback["eligible"].items()})
            out[kind] = dict(stages=stages, point=picks["picks"], certified=compact(box), final=final,
                             unresolved=list(unresolved), fallback_candidates=roster(unresolved),
                             fallback=compact(fallback) if fallback else None, fallback_teacher_calls=int(bool(unresolved)),
                             direct_teacher_calls=0)
    assert out["direct"]["certified"] == out["fp32"]["certified"]
    assert out["direct"]["point"] == out["fp32"]["point"]
    return dict(panel=panel,request=request,repeat0=rep,order=order,menus=len(menus),
                candidates=names,common=common,methods=out)


def record(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    os.replace(tmp,path)


def run(args):
    binding(args.forecast,args.forecast_lock)
    forecasts = r.read(args.forecast)
    binding(args.seal, forecasts["packet_lock"])
    assert r.digest(args.seal) == forecasts["seal_sha256"]
    sealed = r.read(args.seal)
    meta = metadata(args.work)
    assert meta[3] == forecasts["rows_sha256"] == sealed["rows_sha256"]
    docs = r.read(args.work/"documents.json")
    assert r.digest(args.work/"documents.json") == sealed["input_sha256"]
    context = max(64,max(len(d["text"].encode()) for d in docs)+16)
    base = args.work/"captures"
    by_panel = {p:{} for p in PANELS}
    for a in ("teacher",*NAMES):
        sha = sealed["teacher_sha256"] if a=="teacher" else forecasts["candidates"][a]
        assert r.digest(base/(a+".npy")) == sha
        assert r.digest(args.work/"weights"/(a+".gguf")) == r.read(base/(a+"-capture.json"))["model_sha256"]
        mat = np.load(base/(a+".npy"),mmap_mode="r",allow_pickle=False)
        for panel in PANELS:
            by_panel[panel][a] = rawhash(mat[scope(meta,panel)[2]])
    if args.out.exists():
        raise FileExistsError(args.out)
    setup = {}
    out = dict(complete=False, started=datetime.now(timezone.utc).isoformat(), setup=setup, writer={}, jobs=[],
               forecast_sha256=r.digest(args.forecast), seal_sha256=r.digest(args.seal), forecast_lock=args.forecast_lock,
               environment=dict(python=platform.python_version(),numpy=np.__version__,os=platform.platform(),
                                processor=platform.processor(),logical_cores=os.cpu_count(), context=context,
                                llama_threads=4, numerical_threads=1, file_cache="unflushed OS page cache",
                                shared="Within repeat and request: candidate live matrix returns and certified partitions. "
                                       "Within method: packet read or teacher return for separate point/cert service paths."))
    env = timed(setup,"qeval_init",runtime)
    out["environment"]["torch"] = str(env[0].__version__)
    assert r.digest(r.QEV) == sealed["qeval_sha256"] and str(env[0].__version__) == sealed["torch"]
    assert r.digest(Path(env[0].__file__).parent/"lib/torch_cpu.dll") == sealed["torch_library_sha256"]
    compiler = r.compiled_writer(r.WRITER,r.ZIG)
    emit, provenance = timed(setup, "scalar_writer_init", compiler.__enter__)
    try:
        assert admitted(provenance) and provenance == sealed["writer"]
        rounding()
        with worker(setup) as call, tempfile.TemporaryDirectory(dir=args.work) as tmp:
            for panel in PANELS:
                directory = Path(tmp)/panel
                directory.mkdir()
                out["writer"][panel] = perform_writes(meta,call,env,emit,sealed,panel,context,
                                                      by_panel[panel]["teacher"],directory)
                record(args.out,out)
            for rep in range(3):
                for panel in PANELS:
                    for request in ("single","batch"):
                        job = measured_cell(meta,context,call,env,Path(tmp)/panel,sealed,forecasts,
                                            panel,request,rep,by_panel[panel],out["writer"][panel])
                        out["jobs"].append(job)
                        record(args.out,out)
                        print(panel,request,rep,flush=True)
        rounding()
    finally:
        compiler.__exit__(None,None,None)
    out["complete"] = True
    out["finished"] = datetime.now(timezone.utc).isoformat()
    record(args.out,out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work","seal","forecast","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--forecast-lock",required=True)
    run(parser.parse_args())
