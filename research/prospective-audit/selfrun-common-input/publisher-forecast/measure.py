"""Measure fresh four-file batch requests, using one isolated native worker."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import hashlib
import multiprocessing
import os
import platform
import sys
import time
import traceback

from assets import HERE, RAW, STUDY, digest, read, save


def serve(pipe):
    from native_ops import BIN, Runtime, forward, weight
    rt = Runtime(BIN)
    pipe.send(True)
    try:
        while (req := pipe.recv()) is not None:
            try:
                fam, alias, doc, context = req
                pipe.send((True,forward(rt,weight(fam,alias),[doc],context)))
            except Exception:
                pipe.send((False,traceback.format_exc()))
    finally:
        pipe.close()


@contextmanager
def worker():
    parent, child = multiprocessing.Pipe()
    proc = multiprocessing.Process(target=serve,args=(child,),daemon=True)
    begin = time.perf_counter()
    proc.start()
    child.close()
    assert parent.recv() is True
    setup = time.perf_counter()-begin
    def run(*request):
        parent.send(request)
        ok, response = parent.recv()
        if not ok:
            raise RuntimeError(response)
        return response
    try:
        yield run, setup
    finally:
        parent.send(None)
        parent.close()
        proc.join()
        assert proc.exitcode == 0


def measure(lock):
    from study import KINDS, binding, certify, dense_certificate, getrows, matrix, menus, np, partitions
    from service import rawhash, timed
    binding(HERE/"decisions.json",lock)
    binding(HERE/"dense.json",lock)
    sealed = read(HERE/"prediction.json")["documents"]
    blind = read(HERE/"decisions.json")["models"]
    ref = read(HERE/"dense.json")
    assert not ref["errors"]
    cap = read(HERE/"candidates-capture.json")
    teachers = read(HERE/"teacher-capture.json")
    frames = read(HERE/"frame.json")
    out = {}
    with worker() as (call,setup):
        for fam,frame in frames.items():
            m = menus(fam)
            names = sorted({a for pair in m.values() for a in pair})
            cache = {a:matrix(fam,a,cap) for a in names}
            cache["teacher"] = matrix(fam,"teacher",teachers)
            out[fam] = {}
            for j,doc in enumerate(frame["rows"]["documents"]):
                d = doc["id"]
                receipts = sealed[fam][d]["seal"]
                gold = ref["models"][fam][d]
                expected = {a:rawhash(v[2*j:2*j+2]) for a,v in cache.items()}
                runs = []
                for rep in range(3):
                    common, stages, fallbacks = {}, {}, {}
                    def live(alias, ledger, label):
                        arr, info = timed(ledger,label,call,fam,alias,doc,frame["context"])
                        ledger[label]["native"] = info
                        assert rawhash(arr) == expected[alias]
                        return arr
                    arrays = {a:live(a,common,a) for a in names}
                    parts = timed(common,"partitions",partitions,arrays)
                    order = ["direct","pure","mixed"]
                    k = (j+rep)%3
                    order = order[k:]+order[:k]
                    for kind in order:
                        stage = stages[kind] = {}
                        if kind == "direct":
                            teacher = live("teacher",stage,"teacher")
                            dense = timed(stage,"dense",dense_certificate,teacher,arrays,m,parts)
                            assert dense["bounds"] == gold["bounds"]
                            continue
                        contents = timed(stage,"read",getrows,fam,kind,d,frame,receipts)
                        box = timed(stage,"certify",certify,kind,contents,arrays,m,parts,True)
                        assert box["eligible"] == blind[fam]["documents"][d][kind]["eligible"]
                        unresolved = {key:pair for key,pair in m.items() if not box["eligible"][key]}
                        fallbacks[kind] = list(unresolved)
                        if unresolved:
                            teacher = live("teacher",stage,"fallback_teacher")
                            dense = timed(stage,"fallback_dense",dense_certificate,teacher,arrays,unresolved,parts)
                            assert all(dense["bounds"][key] == gold["bounds"][key] for key in unresolved)
                    runs.append(dict(rep0=rep,common=common,stages=stages,order=order,unresolved=fallbacks))
                out[fam][d] = runs
                print(fam,d,flush=True)
    return dict(models=out,worker_setup_s=setup,platform=platform.platform(),python=sys.version,
                active_cores=os.cpu_count(),concurrency={"inference":4,"numerical":1},decision_lock=lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock",required=True)
    parser.add_argument("--out",type=Path,default=HERE/"timings.json")
    args = parser.parse_args()
    save(args.out,measure(args.lock))

