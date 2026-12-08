"""Measure one request size and family on the frozen local census inputs."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import itertools
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
MIX = HERE.parent
STUDY = MIX.parents[1]
sys.path[:0] = [str(MIX), str(STUDY), str(MIX.parent / "qeval-certificate")]
from capture import Model, Runtime
from compare import eligible
from mixed_record import decode, feasible, point_weights
from qeval_bounds import physical, prepare_pair, read_records, r
from market_score import opened_bounds


def read(p):
    return json.loads(p.read_bytes())


def timed(stages, label, function, *args):
    c0 = os.times()
    t0 = time.perf_counter_ns()
    value = function(*args)
    wall = (time.perf_counter_ns() - t0) / 1e9
    c1 = os.times()
    stages[label] = {"wall": wall, "user": c1.user-c0.user, "system": c1.system-c0.system}
    return value


def pairs_for(menus):
    return sorted({tuple(sorted(p)) for m in menus.values() for p in itertools.combinations(m, 2)})


def candidates_for(menus):
    return sorted(set(itertools.chain.from_iterable(menus.values())))


def forward(model, documents):
    return np.concatenate([model.decode(d["token_ids"], [p+1 for p in d["positions0"]])[0]
                           for d in documents])


def native_worker(pipe, dll, weight, context, docs):
    """Keep the llama.cpp and Torch OpenMP libraries in separate processes."""
    try:
        setup = {}
        rt = timed(setup,"load_llama_library",Runtime,dll)
        pipe.send(setup)
        while pipe.recv():
            stages = {}
            model = timed(stages,"model_open",lambda:Model(rt,weight,threads=4,context_size=context,embeddings=False,gpu_layers=0))
            try:
                z = timed(stages,"teacher_forward",forward,model,docs)
            finally:
                timed(stages,"model_close",model.close)
            pipe.send((stages,z))
    except EOFError:
        pass
    finally:
        pipe.close()


def dense_point(z, arr, menus):
    scores = {}
    lp = r.normalized(z)
    p = np.exp(lp)
    for a in candidates_for(menus):
        lq = r.normalized(arr[a])
        scores[a] = r.mean([float(np.dot(w, x-y)) for w,x,y in zip(p, lp, lq, strict=True)])
    gaps = {a+"/"+b:scores[a]-scores[b] for a,b in pairs_for(menus)}
    return scores, gaps


def dense_cert(z, arr, parts, menus):
    tiers = {}
    for i, x in enumerate(z):
        teacher = r.certified_softmax(x)
        teacher_logits = x.astype(float)
        for a in candidates_for(menus):
            box = opened_bounds(teacher, arr[a][i].astype(float), teacher_logits, parts[a][i], teacher[2])
            tiers.setdefault(a, []).append(box)
    means = {a:r.intervals(values) for a,values in tiers.items()}
    gaps = {a+"/"+b:[math.nextafter(means[a][0]-means[b][1], -math.inf),
                     math.nextafter(means[a][1]-means[b][0], math.inf)] for a,b in pairs_for(menus)}
    return {k:eligible(m,gaps) for k,m in menus.items()}, gaps


def packet_rows(kind, files, v, rowhash):
    rows = []
    for doc, path, receipt in files:
        if kind == "pure":
            rows.extend(read_records(path, rows_sha=rowhash, doc=doc, n=2, v=v, bits=8, receipt=receipt))
        else:
            rows.extend(decode(path,doc,2,v,rowhash,receipt))
    return rows


def packet_point(kind, rows, arr, menus, torch, api):
    sums = defaultdict(list)
    for i, row in enumerate(rows):
        if kind == "pure":
            h = api["CachedPosition"](*[torch.from_numpy(np.array(x)).unsqueeze(0) for x in row])
            for a, mat in arr.items():
                lp = torch.from_numpy(mat[i]).unsqueeze(0).log_softmax(-1)
                sums[a].append(float(api["topk_kl"](h,lp)[0].item()))
        else:
            mass = point_weights(*row)
            for a, mat in arr.items():
                sums[a].append(-float(np.dot(mass, r.normalized(mat[i]))))
    scores = {a:r.mean(v) for a,v in sums.items()}
    return {key:min(m,key=lambda a:(scores[a],a)) for key,m in menus.items()}


def packet_cert(kind, rows, arr, parts, menus, v):
    pairs = pairs_for(menus)
    values = defaultdict(list)
    for i, row in enumerate(rows):
        box = physical(*row,v,"avx2") if kind == "pure" else feasible(*row,"avx2")
        for a,b in pairs:
            pair = prepare_pair(arr[a][i], arr[b][i], parts[a][i], parts[b][i])
            values[a+"/"+b].append(box.pair(pair))
    if kind == "pure":
        bounds = {k:r.intervals([r.intervals(x[i:i+2]) for i in range(0,len(x),2)]) for k,x in values.items()}
    else:
        bounds = {k:r.intervals(x) for k,x in values.items()}
    return {k:eligible(m,bounds) for k,m in menus.items()}, bounds


def measure(args):
    work = args.work.resolve()
    family = args.family
    base = work.parent
    root = work/family
    obj = read(root/"rows.json")
    docs = obj["documents"]
    forecast = read(STUDY/"census/records"/(family+"-forecast.json"))
    sparse = read(MIX.parent/"qeval-certificate/upper-bounds"/("census-"+family+".json"))
    mixed = read(MIX/"records"/("census-"+family+".json"))
    expected_pure = {x["menu"]:x["8"] for x in sparse["menus"]["all"]}
    packet_info = read(STUDY/"records"/family/"packets.json")
    menus = {k:tuple(x["names"]) for k,x in forecast["menus"].items()}
    if args.request == "single":
        runs = read(STUDY/"records/menu-lock.json")["runs"][family]
        key = "/".join("block-%02d"%runs[n][0] for n in ("early","middle","late"))
        menus = {key:menus[key]}
    names = candidates_for(menus)
    pairs = pairs_for(menus)
    paths = {a:work/"census"/family/(a+".npy") for a in names}
    receipt = read(root/"teacher-capture.json")
    weight = base/"publisher-transfer/weights"/(family+"-teacher.gguf")
    dll = base/"native-cache/bin"
    inputs = read(STUDY/"documents.json")
    rowhash = r.digest(root/"rows.json")
    assert rowhash == receipt["rows_sha256"] == forecast["rows_sha256"] == mixed["rows_sha256"]
    assert r.digest(weight) == receipt["model_sha256"] and r.digest(dll/"llama.dll") == receipt["llama_dll_sha256"]
    assert r.digest(STUDY/"documents.json") == obj["documents_sha256"]
    assert all(r.digest(p) == forecast["candidate_sha256"][a] == mixed["candidates"][a] for a,p in paths.items())
    assert r.digest(root/"teacher.npy") == receipt["sha256"] == packet_info["teacher_sha256"]
    blobs = {"pure":[(d["id"], root/"packets"/(d["id"]+".q8"), packet_info["docs"][d["id"]]["topk"]["8"]) for d in docs],
             "mixed":[(d["id"], work/"mixed-record"/("census-"+family)/(d["id"]+".mix8"), mixed["packets"][d["id"]]) for d in docs]}
    dense_refs = {x["candidate"]:r.mean([row[0] for row in x["rows"]]) for x in
                  map(json.loads,(STUDY/"records/dense-rows.jsonl").read_bytes().splitlines())
                  if x.get("family") == family and x.get("candidate")}
    archive = np.load(root/"teacher.npy",mmap_mode="r")
    context = max(64,max(len(d["text"].encode()) for d in inputs)+16)
    conn, child = multiprocessing.Pipe()
    worker = multiprocessing.Process(target=native_worker,args=(child,dll,weight,context,docs),daemon=True)
    worker.start()
    child.close()
    setup = conn.recv()
    torch, api = timed(setup,"load_pinned_qeval",r.qeval,r.QEV)
    torch.set_num_interop_threads(1)
    out = dict(family=family,request=args.request,menus=len(menus),single_key=next(iter(menus)) if len(menus)==1 else None,
               candidates=len(names),pairs=len(pairs),positions=24,started=datetime.now(timezone.utc).isoformat(),setup=setup,
               logical_bytes={"model":weight.stat().st_size,"candidate_files":sum(p.stat().st_size for p in paths.values()),
                              **{k:sum(x[2]["bytes"] for x in v) for k,v in blobs.items()}},
               inputs={"rows":rowhash,"model":receipt["model_sha256"],"teacher_npy":receipt["sha256"],
                       "llama_dll":receipt["llama_dll_sha256"],"candidate_sha256":{a:forecast["candidate_sha256"][a] for a in names}},
               versions={"python":platform.python_version(),"numpy":np.__version__,"torch":torch.__version__,
                         "platform":platform.platform(),"torch_threads":torch.get_num_threads(),"llama_threads":4},trials=[])
    if args.out.exists():
        raise FileExistsError(args.out)
    def save():
        tmp = args.out.with_suffix(".partial")
        tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        tmp.replace(args.out)
    slow = set()
    cached_abstain = {}
    for trial in (1,2):
        stages = {}
        log = {"pass":trial,"stages":stages,"packets":{}}
        out["trials"].append(log)
        arr = timed(stages,"candidate_read",lambda:{a:np.load(p,allow_pickle=False) for a,p in paths.items()})
        conn.send(True)
        service, z = conn.recv()
        stages.update(service)
        assert np.array_equal(z.view("u4"),archive.view("u4"))
        log["teacher_bitwise_equal"] = True
        point,gaps = timed(stages,"dense_point",dense_point,z,arr,menus)
        assert len(gaps)==len(pairs) and max(abs(val-dense_refs[a]) for a,val in point.items()) < 1e-12
        parts = timed(stages,"candidate_cert_partitions",lambda:{a:[r.certified_softmax(x)[2] for x in mat] for a,mat in arr.items()})
        actions, limits = timed(stages,"dense_certificate",dense_cert,z,arr,parts,menus)
        assert all(min(m,key=point.get) in actions[k] for k,m in menus.items())
        assert all(limits[k][0]<=g<=limits[k][1] for k,g in gaps.items())
        save()
        for kind in ("pure","mixed"):
            rows = timed(stages,kind+"_read",packet_rows,kind,blobs[kind],obj["width"],rowhash)
            picks = timed(stages,kind+"_point",packet_point,kind,rows,arr,menus,torch,api)
            assert all(picks[k] == (forecast["menus"][k]["picks"]["8"]["matched_qeval"] if kind=="pure" else
                                    mixed["decisions"][k]["point"]) for k in menus)
            box = log["packets"][kind] = {"point_matches":len(picks)}
            if trial==2 and kind in slow:
                box["certificate_omitted"] = "first service certificate exceeded 120 wall seconds"
                abstain = cached_abstain[kind]
            else:
                answer, bounds = timed(stages,kind+"_certificate",packet_cert,kind,rows,arr,parts,menus,obj["width"])
                want = sparse["bounds"]["all"]["8"]["avx2"] if kind=="pure" else mixed["panel"]["bounds"]["avx2"]
                assert all(tuple(value)==tuple(want[k]) for k,value in bounds.items())
                assert all(answer[k]==(expected_pure[k]["eligible"]["avx2"] if kind=="pure" else
                                       mixed["decisions"][k]["eligible"]["avx2"]) for k in menus)
                box["bounds_exact"] = len(bounds)
                box["eligible_matches"] = len(answer)
                abstain = {k:m for k,m in menus.items() if not answer[k]}
                cached_abstain[kind] = abstain
                if args.request=="batch" and stages[kind+"_certificate"]["wall"]>120:
                    slow.add(kind)
            box.update(abstentions=len(abstain), fallback_candidates=len(candidates_for(abstain)), teacher_calls=int(bool(abstain)))
            if abstain:
                residual,_ = timed(stages,kind+"_dense_fallback",dense_cert,z,arr,parts,abstain)
                assert all(min(m,key=point.get) in residual[k] for k,m in abstain.items())
            save()
            print(f"{family} {args.request} {trial} {kind} {box}", flush=True)
    out["complete"] = True
    save()
    conn.send(False)
    conn.close()
    worker.join()
    assert worker.exitcode == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--family",choices=("smol135","qwen05"),required=True)
    p.add_argument("--request",choices=("single","batch"),required=True)
    p.add_argument("--out",type=Path,required=True)
    measure(p.parse_args())
