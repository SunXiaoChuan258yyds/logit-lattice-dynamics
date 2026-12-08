"""Run the registered four decision services on fresh Gemma model returns."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform

from screen import HERE, decide, np
from decisions import NAMES, certify, dense_certificate, inventory, partitions, roster
from forecast import PANELS, metadata, packet_block, scope
from packets import KINDS, admitted, r
from service import rawhash, record, timed, worker

TRIAL = HERE.parent / "service-trial"
ROOT = HERE.parents[3]
WORK = ROOT.parent / "selfrun-service-trial"


def run(out):
    if out.exists():
        raise FileExistsError(out)
    meta = metadata(WORK)
    docs = r.read(WORK / "documents.json")
    seal = r.read(TRIAL / "records/seal.json")
    prior = r.read(TRIAL / "records/forecast.json")
    assert meta[3] == seal["rows_sha256"] == prior["rows_sha256"] and admitted(seal["writer"])
    assert r.digest(WORK/"documents.json") == seal["input_sha256"]
    context = max(64, max(len(d["text"].encode()) for d in docs)+16)
    hashes = {p:{} for p in PANELS}
    for kind in ("teacher", *NAMES):
        base = WORK / "captures"
        assert r.digest(WORK/"weights"/(kind+".gguf")) == r.read(base/(kind+"-capture.json"))["model_sha256"]
        array = base/(kind+".npy")
        assert r.digest(array) == (seal["teacher_sha256"] if kind=="teacher" else prior["candidates"][kind])
        mat = np.load(array, mmap_mode="r", allow_pickle=False)
        for panel in PANELS:
            hashes[panel][kind] = rawhash(mat[scope(meta,panel)[2]])
    outcome = {"started":datetime.now(timezone.utc).isoformat(), "complete":False,
               "python":platform.python_version(), "numpy":np.__version__,
               "seal_sha256":r.digest(TRIAL/"records/seal.json"), "setup":{}, "jobs":[]}
    with worker(outcome["setup"]) as call:
        for repeat in range(3):
            for panel in PANELS:
                docset, ids, _ = scope(meta, panel)
                for request in ("single","batch"):
                    stages = {}
                    menus = inventory(NAMES, request)
                    names = roster(menus)
                    arrays = {name:call(name, docset, context, stages, name) for name in names}
                    assert all(rawhash(z)==hashes[panel][name] for name,z in arrays.items())
                    parts = timed(stages, "partitions", partitions, arrays)
                    services = ["direct"] + [k+"/"+m for k in KINDS for m in ("screen","full")]
                    rot = (repeat*3+PANELS.index(panel)+int(request=="batch")) % len(services)
                    order = services[rot:]+services[:rot]
                    methods = {}
                    for policy in order:
                        log = {}
                        if policy == "direct":
                            z = call("teacher", docset, context, log, "teacher")
                            assert rawhash(z) == hashes[panel]["teacher"]
                            values = timed(log, "certificate", dense_certificate, z, arrays, menus, parts)
                            aux = {}
                        else:
                            kind, method = policy.split("/")
                            rows = timed(log, "read", packet_block, WORK, kind, ids, meta, seal)
                            f = decide if method=="screen" else certify
                            values = timed(log, "certificate", f, kind, rows, arrays, menus, parts, True)
                            aux = ({"anchor":values["first"]["anchor"],
                                    "screened":sum(map(bool,values["first"]["eligible"].values())),
                                    "refined_pairs":values["pairwise_comparisons"]}
                                    if method=="screen" else {})
                        unresolved = {k:g for k,g in menus.items() if not values["eligible"][k]}
                        actions = {k:e[0] for k,e in values["eligible"].items() if e}
                        if unresolved:
                            assert policy != "direct"
                            z = call("teacher", docset, context, log, "fallback_teacher")
                            assert rawhash(z) == hashes[panel]["teacher"]
                            fallback = timed(log, "fallback_score", dense_certificate, z, arrays, unresolved, parts)
                            actions.update({k:e[0] for k,e in fallback["eligible"].items()})
                        assert set(actions)==set(menus)
                        methods[policy] = dict(stages=log, bounds=values["bounds"], choices=actions,
                                               unresolved=list(unresolved), **aux)
                    for m in methods.values():
                        for k,name in m["choices"].items():
                            # Independent rigorous dense service; exact choice can differ at gamma.
                            for other in menus[k]:
                                if other==name:
                                    continue
                                key = "/".join(sorted((name, other)))
                                lo,hi = methods["direct"]["bounds"][key]
                                assert (hi if name<other else -lo) < 1/10000
                    outcome["jobs"].append(dict(panel=panel, request=request, repeat=repeat, order=order,
                                                names=names, common=stages, methods=methods))
                    record(out, outcome)
                    print(panel,request,repeat,flush=True)
    outcome.update(complete=True,finished=datetime.now(timezone.utc).isoformat())
    record(out, outcome)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
