"""Construct and re-emit physical SCQ tail permutations without new forward passes."""
import argparse
from fractions import Fraction
import hashlib
from itertools import permutations, product
import json
import math
import os
from pathlib import Path
import struct
import sys

for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
REPO = STUDY.parents[2]
sys.path[:0] = [str(STUDY), str(STUDY.parent), str(REPO/"experiments")]
import recompute as base
from market_score import certified_softmax, opened_bounds
from released_readers import qeval, QHASH

PROTOCOL = "cbbeddc29f13b48d1a9fcbe1c09316f0f9ddd4513a5f14feb248bce2799a3d68"
WIRE = struct.Struct("<4sII32s")
SHIFTS = (0, 1, 16)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def mean_bounds(bounds):
    def endpoint(i):
        exact = sum(Fraction.from_float(x[i]) for x in bounds) / len(bounds)
        return math.nextafter(float(exact), (-math.inf, math.inf)[i])
    return [endpoint(0), endpoint(1)]


def matrix(path, expected, width):
    base.require(base.digest(path) == expected, f"Capture digest: {path}")
    m = np.load(path, mmap_mode="r", allow_pickle=False)
    base.require(m.dtype.str == "<f4" and m.shape == (24, width) and np.isfinite(m).all(), str(path))
    return m


def encode(z, k, runtime):
    torch, api = runtime
    head = api["topk_of"](torch.from_numpy(z.copy()).log_softmax(-1), k)
    return (head.ids.numpy().astype("<i8").tobytes() + head.logprobs.numpy().astype("<f4").tobytes()
            + head.tail.numpy().astype("<f4").tobytes())


class Panel:
    def __init__(self, work, family, panel, runtime):
        self.name = panel
        self.width = {"smol135":49152, "qwen05":151936}[family]
        if panel == "designed":
            directory = work/family
            cand_dir = work/"census"/family
            frozen = STUDY/"records"/family/"packets.json"
            forecast = base.locked(f"census/records/{family}-forecast.json", base.CENSUS)
            starts = sorted(forecast["candidates"], key=lambda n: forecast["candidates"][n]["start"])
            groups = [[n for n in starts if forecast["candidates"][n]["stratum"] == role] for role in base.STRATA]
            self.menus = list(product(*groups))
            drawn = base.aliases(family)
            self.priority = [tuple(drawn[s] for s in base.STRATA)]
            if family == "smol135":
                self.priority.append(("block-05", "block-13", "block-24"))
            commit = base.CENSUS
        else:
            from natural import replay as natural
            directory = work/"natural"/panel/family
            cand_dir = directory
            frozen = STUDY/"natural/records"/panel/(family+"-packets.json")
            path = frozen.with_name(family+"-forecast.json")
            forecast = natural.read(path, natural.LOCKS[panel+"/"+family])
            self.priority = self.menus = [base.STRATA]
            commit = natural.COMMIT
        manifest = read(frozen)
        base.require(base.digest(frozen) == forecast["packets_sha256"] == base.digest(directory/"packets/packets.json")
                     and manifest["qeval_sha256"] == QHASH and manifest["family"] == family, "Packet binding")
        rows_path = directory/"rows.json"
        base.require(base.digest(rows_path) == manifest["rows_sha256"] == forecast["rows_sha256"], "Row binding")
        rowmeta = read(rows_path)["rows"]
        self.teacher = matrix(directory/"teacher.npy", manifest["teacher_sha256"], self.width)
        self.candidates = {n:matrix(cand_dir/(n+".npy"), h, self.width) for n,h in forecast["candidate_sha256"].items()}
        self.norm = {}
        self.soft = [certified_softmax(z) for z in self.teacher]
        self.tiers = {}
        self.bindings = dict(forecast_commit=commit, manifest_sha256=forecast["packets_sha256"],
                             teacher_sha256=manifest["teacher_sha256"], rows_sha256=forecast["rows_sha256"],
                             candidate_sha256=forecast["candidate_sha256"], document_sha256={})
        for bit in (4,8):
            k = min(self.width - 1, (8 + self.width*bit//8 - 4)//12)
            size = 12*k+4
            entries = []
            hashes = []
            for docid in range(1,13):
                doc = f"doc{docid:02d}"
                header = WIRE.pack(f"SCQ{bit}".encode(), 2, self.width,
                                   hashlib.sha256(bytes.fromhex(forecast["rows_sha256"])+b"\0"+doc.encode()).digest())
                raw = (directory/"packets"/(doc+f".q{bit}")).read_bytes()
                packet = manifest["docs"][doc]["topk"][str(bit)]
                base.require(sha(raw)==packet["sha256"] and raw[:WIRE.size]==header and packet["k"]==k
                             and packet["bytes"]==len(raw)==WIRE.size+2*size, "Original SCQ document differs")
                hashes.append(sha(raw))
                for j in range(2):
                    i = len(entries)
                    base.require(rowmeta[i]["row"]==i and rowmeta[i]["doc"]==doc, "Document ordering")
                    payload = raw[WIRE.size+j*size:WIRE.size+(j+1)*size]
                    teacher = self.teacher[i]
                    base.require(encode(teacher, k, runtime)==payload, "Original pinned writer differs")
                    ids = np.frombuffer(payload, "<i8", count=k)
                    tail = np.flatnonzero(teacher < np.min(teacher[ids]))
                    src = tail[np.argsort(teacher[tail],kind="stable")]
                    entries.append((payload,tail,src))
            self.tiers[bit] = (k,entries)
            self.bindings["document_sha256"][str(bit)] = hashes

    def partitions(self, name):
        if name not in self.norm:
            self.norm[name] = [certified_softmax(z)[2] for z in self.candidates[name]]
        return self.norm[name]

    def witness(self, bit, a, b, runtime):
        k, entries = self.tiers[bit]
        za, zb = self.partitions(a), self.partitions(b)
        before, after, recipe = [], [], []
        world = hashlib.sha256()
        calls = 0
        for i,(old, tail, src) in enumerate(entries):
            z = self.teacher[i]
            p, epsilon, partition = self.soft[i]
            ca, cb = self.candidates[a][i].astype(float), self.candidates[b][i].astype(float)
            d = cb-ca
            orig = opened_bounds(self.soft[i], ca, cb, za[i], zb[i])
            before.append(orig)
            initial = float(np.sum(p*d))
            dst = tail[np.argsort(d[tail],kind="stable")]
            chosen, bounds, accepted = z, orig, "."
            for j,shift in enumerate(SHIFTS):
                order = dst if shift==0 else np.roll(dst,shift)
                pp = p.copy()
                pp[order] = p[src]
                if float(np.sum(pp*d)) <= initial:
                    continue
                alt = z.copy()
                alt[order] = z[src]
                calls += 1
                if encode(alt, k, runtime) == old:
                    chosen, accepted = alt, str(j)
                    bounds = opened_bounds((pp,epsilon,partition), ca, cb, za[i], zb[i])
                    break
            recipe.append(accepted)
            after.append(bounds)
            world.update(chosen.tobytes())
        return dict(recipe="".join(recipe), world_sha256=world.hexdigest(), writer_calls=calls,
                    original_gap=mean_bounds(before), witness_gap=mean_bounds(after))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--qeval-source", type=Path, required=True)
    ap.add_argument("--family", choices=base.FAMILIES, required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--journal",type=Path,required=True,help="Temporary resumable direction log")
    ap.add_argument("--priority-ready",type=Path,help="Record a small priority snapshot before continuing to the full population")
    a=ap.parse_args()
    base.require(base.digest(HERE/"witness-protocol.md")==PROTOCOL,"Witness protocol differs")
    runtime=qeval(a.qeval_source)
    torch=runtime[0]
    base.require(torch.__version__=="2.6.0+cpu" and torch.get_num_threads()==1, "Wrong qeval runtime")
    units={name:Panel(a.work,a.family,name,runtime) for name in ("designed","panel1","panel2")}
    header=dict(protocol_sha256=PROTOCOL, builder_sha256=base.digest(Path(__file__)),
                qeval_sha256=QHASH,torch=torch.__version__,numpy=np.__version__,family=a.family,
                units={n:p.bindings for n,p in units.items()})
    if a.journal.exists():
        lines=[json.loads(line) for line in a.journal.read_bytes().splitlines()]
        base.require(lines[0]==header,"Incompatible prior journal")
        records={key:r for key,r in lines[1:]}
        base.require(len(records)==len(lines)-1,"Duplicate direction record")
    else:
        with a.journal.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(json.dumps(header,separators=(",",":"))+"\n")
        records={}
    for priority in (True,False):
        with a.journal.open("a",encoding="utf8",newline="\n") as stream:
            for name,p in units.items():
                menus=p.priority if priority else p.menus
                directions=sorted({pair for menu in menus for pair in permutations(menu,2)})
                for bit in (4,8):
                    for x,y in directions:
                        key=f"{name}/{bit}/{x}/{y}"
                        if key in records:
                            continue
                        record=p.witness(bit,x,y,runtime)
                        records[key]=record
                        stream.write(json.dumps([key,record],separators=(",",":"))+"\n")
                        stream.flush()
                    print(a.family,name,bit,"priority" if priority else "population",len(records),flush=True)
        if priority and a.priority_ready:
            a.priority_ready.write_text(json.dumps(dict(header=header,directions=records),separators=(",",":")),encoding="utf8")
    expected=2*((294 if a.family=="smol135" else 150)+12)
    base.require(len(records)==expected,"Incomplete directions")
    data=(json.dumps(dict(header=header,directions=dict(sorted(records.items()))),separators=(",",":"),allow_nan=False)+"\n").encode()
    if a.out.exists():
        base.require(a.out.read_bytes()==data,"Existing output differs")
    else:
        with a.out.open("xb") as f:
            f.write(data)


if __name__=="__main__":
    main()
