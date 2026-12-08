"""Teacher-only forecasts, followed in separate processes by blind decisions and dense reveal."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import sys
import tempfile
import time

from assets import HERE, RAW, ROOT, STUDY, digest, read, save
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0,str(STUDY/"service-trial/benchmark"))
from decisions import certify, dense_certificate, partitions
from packets import admitted, np, r, read_packet, rounding, write_packet
from forecast import runtime
from native_ops import binding, menus, stagefile

KINDS = ("pure","mixed")


def framehash(f):
    import json
    return hashlib.sha256(json.dumps(f["rows"],sort_keys=True,separators=(",",":")).encode()).hexdigest()


def matrix(fam, name, lockdata):
    p = stagefile(fam,name)
    assert digest(p) == lockdata[fam][name]["sha256"]
    return np.load(p,mmap_mode="r",allow_pickle=False)


def getrows(fam, kind, doc, frame, seal):
    return read_packet(RAW/fam/"packets",kind,doc,2,frame["rows"]["width"],framehash(frame),seal[kind])


def directions(z):
    probes = {k:[] for k in ["level","change","sign314159","sign271828"]}
    for j, x in enumerate(z.astype(float)):
        prob = np.exp(r.normalized(x))
        signs = np.tile(np.array([-1.,1.]),len(x)//2)
        for key,vec in (("level",x),("change",z[1-j].astype(float)-x),
                        ("sign314159",np.random.Generator(np.random.PCG64(314159)).permutation(signs)),
                        ("sign271828",np.random.Generator(np.random.PCG64(271828)).permutation(signs))):
            vec = vec - np.dot(prob,vec)
            sd = math.sqrt(np.dot(prob,vec*vec))
            probes[key].append((vec/max(sd,1e-12)).astype("<f4"))
    result = {k:np.stack(rows) for k,rows in probes.items()}
    result["zero"] = np.zeros_like(z)
    return result


def predict(lock):
    binding(HERE/"teacher-capture.json",lock)
    def guard(event,args):
        if event == "open" and isinstance(args[0],(str,bytes,os.PathLike)):
            if Path(os.fsdecode(args[0])).name in [s+".npy" for s in ("I0","I1","P0","P1")]:
                raise PermissionError("Candidate arrays are forbidden in a teacher-time forecast")
    sys.addaudithook(guard)
    env = runtime()
    captured = read(HERE/"teacher-capture.json")
    out = {}
    with r.compiled_writer(r.WRITER,r.ZIG) as (emit,prov):
        assert admitted(prov)
        rounding()
        for fam,frame in read(HERE/"frame.json").items():
            z = matrix(fam,"teacher",captured)
            folder = RAW/fam/"packets"
            folder.mkdir(exist_ok=True)
            records = {}
            for j,doc in enumerate(frame["rows"]["documents"]):
                d = doc["id"]
                ref = z[2*j:2*j+2]
                probes = directions(ref)
                pairs = {k+"/zero":(k,"zero") for k in probes if k != "zero"}
                parts = partitions(probes)
                seal, widths, encode, rejects = {}, {}, {}, {}
                for kind in KINDS:
                    with tempfile.TemporaryDirectory(dir=folder) as tmp:
                        dest = Path(tmp)
                        start = time.perf_counter()
                        seal[kind] = write_packet(dest,kind,d,ref,z.shape[1],framehash(frame),env,emit)
                        encode[kind] = time.perf_counter()-start
                        file, = list(dest.iterdir())
                        if (folder/file.name).exists():
                            assert (folder/file.name).read_bytes() == file.read_bytes()
                        else:
                            file.replace(folder/file.name)
                    rows = getrows(fam,kind,d,frame,seal)
                    box = certify(kind,rows,probes,pairs,parts,True)
                    rejects[kind] = box["rejected_headers"]
                    widths[kind] = {k:b[1]-b[0] for k,b in box["bounds"].items()}
                assert seal["pure"]["bytes"] == seal["mixed"]["bytes"] or abs(seal["pure"]["bytes"]-seal["mixed"]["bytes"])<8
                score = math.fsum(widths["pure"][k]-widths["mixed"][k] for k in widths["pure"])/4
                records[d] = dict(seal=seal,encode_s=encode,proxy_width=widths,score=score,rejected_headers=rejects)
            first = sorted(records,key=lambda d:(-records[d]["score"],d))[:3]
            for d,obj in records.items():
                obj["predicted_strict"] = d in first
            out[fam] = records
    return dict(documents=out,writer=prov,qeval_sha256=digest(r.QEV),torch=str(env[0].__version__),
                torch_cpu_sha256=digest(Path(env[0].__file__).parent/"lib/torch_cpu.dll"),
                teacher_capture_sha256=digest(HERE/"teacher-capture.json"),lock=lock)


def blind(lock):
    binding(HERE/"prediction.json",lock)
    def guard(event,args):
        if event == "open" and isinstance(args[0],(str,bytes,os.PathLike)):
            name = Path(os.fsdecode(args[0])).name
            if name in ("teacher.npy","dense.json"):
                raise PermissionError("Dense teacher forbidden during decision")
    sys.addaudithook(guard)
    sealed = read(HERE/"prediction.json")["documents"]
    captured = read(HERE/"candidates-capture.json")
    out = {}
    for fam,frame in read(HERE/"frame.json").items():
        m = menus(fam)
        arrays = {a:matrix(fam,a,captured) for a in ["I0","I1","P0","P1"]}
        groups = {}
        for j,d in enumerate(sorted(sealed[fam])):
            subset = {a:x[2*j:2*j+2] for a,x in arrays.items()}
            parts = partitions(subset)
            groups[d] = {}
            for kind in KINDS:
                rows = getrows(fam,kind,d,frame,sealed[fam][d]["seal"])
                groups[d][kind] = certify(kind,rows,subset,m,parts,True)
        out[fam] = dict(menus=m,documents=groups)
    return dict(models=out,prediction_lock=lock,candidate_capture_sha256=digest(HERE/"candidates-capture.json"))


def reveal(lock):
    binding(HERE/"decisions.json",lock)
    sealed = read(HERE/"decisions.json")["models"]
    cap, teachers = read(HERE/"candidates-capture.json"), read(HERE/"teacher-capture.json")
    out, errs = {}, []
    for fam,frame in read(HERE/"frame.json").items():
        out[fam] = {}
        z = matrix(fam,"teacher",teachers)
        arrays = {a:matrix(fam,a,cap) for a in ["I0","I1","P0","P1"]}
        for j,(d, methods) in enumerate(sorted(sealed[fam]["documents"].items())):
            m = menus(fam)
            subset = {a:x[2*j:2*j+2] for a,x in arrays.items()}
            truth = dense_certificate(z[2*j:2*j+2],subset,m,partitions(subset))
            for k,box in methods.items():
                for key, bounds in box["bounds"].items():
                    lo,hi = truth["bounds"][key]
                    if not bounds[0]<=lo<=hi<=bounds[1]:
                        errs.append([fam,d,k,key,"panel enclosure"])
                    if any(a not in truth["eligible"][key] for a in box["eligible"][key]):
                        errs.append([fam,d,k,key,"incorrect release"])
                    a,b = key.split("/")
                    for i,base in enumerate(box["row_base"][key]):
                        ea,eb = truth["row_kl"][a][i],truth["row_kl"][b][i]
                        for label,interval in [("base",base)]+([("header",box["row_header"][key][i])] if key in box["row_header"] else []):
                            if not interval[0]<=ea[0]-eb[1]<=ea[1]-eb[0]<=interval[1]:
                                errs.append([fam,d,k,key,i,label,"row enclosure"])
            out[fam][d] = truth
    return dict(models=out,errors=errs,decision_lock=lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["predict","blind","reveal"])
    parser.add_argument("--lock",required=True)
    parser.add_argument("--out",type=Path,help="Fresh alternative record path for a replay")
    args = parser.parse_args()
    name,fn = {"predict":("prediction",predict),"blind":("decisions",blind),"reveal":("dense",reveal)}[args.stage]
    result = fn(args.lock)
    save(args.out or HERE/(name+".json"),result)

