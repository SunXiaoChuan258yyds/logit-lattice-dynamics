"""Common-input teacher-packet writer and blinded reader.

Each document has one progressive b13032 file. The fixed qeval files share the
same 44-byte envelope and fit under each native width's document cap.
"""
import argparse
from collections import defaultdict
import ctypes
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent
ROOT = AUDIT.parents[1]
BASE = ROOT.parent
sys.path[:0] = [str(AUDIT / "external-tasks"), str(AUDIT / "publisher-transfer")]
# common initializes the repository's math-library import paths.
import common
from check_cpp_writer import compiled_writer
from market_score import certified_softmax
from native_intervals import weight_table
from paired_reference import normalized
from panel_io import WIRE, lower_mean
from peak_support import PeakBox, contrast_with_partitions, pair_from_parts
from released_readers import qeval

FAMILIES = ("smol135", "qwen05")
NAMES = ("early", "late", "middle")
WIDTHS = (4, 8)
GAMMA = .0001
METHODS = ("paired", "separate", "anchored_midpoint", "midpoint", "matched_qeval", "uniform_tail")
CERTS = METHODS[:3]
POINTS = METHODS[3:]
QEV = BASE / "prospective-corpus/qeval-source.py"
WRITER = BASE / "native-cache/upstream-perplexity.cpp"
ZIG = Path(tempfile.gettempdir()) / "codex-selfrun-zig-013/ziglang/zig.exe"
NINF, PINF = -math.inf, math.inf


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(4 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    raw = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        require(raw == path.read_bytes(), f"Different existing result: {path}")
        return
    with path.open("xb") as f:
        f.write(raw)


def identity(folder, family, fixture=False):
    src = folder / "rows.json"
    info = read(src)
    v = info["width"]
    require(info["family"] == family and isinstance(v, int) and 32 <= v <= 2**24 and v % 2 == 0, "Row schema")
    rows = info["rows"]
    docs = defaultdict(list)
    for i, row in enumerate(rows):
        require(row["row"] == i and isinstance(row["doc"], str) and row["doc"].isalnum(), "Row identity")
        require(0 <= row["target_id"] < v and row["position0"] >= 0, "Row position/target")
        docs[row["doc"]].append(i)
    if not fixture:
        require(v == {"smol135":49152, "qwen05":151936}[family], "Unregistered vocabulary")
        require(list(docs) == [f"doc{i:02d}" for i in range(1,13)] and all(len(ids)==2 for ids in docs.values()), "Document frame")
        require([r["doc"] for r in rows] == [d for d, ix in docs.items() for _ in ix], "Interleaved documents")
    return v, rows, docs, digest(src)


def checked_arrays(folder, names, shape, rows_sha, manifest_name):
    manifest = read(folder / manifest_name)
    require(manifest["rows_sha256"] == rows_sha and set(manifest["array_sha256"]) == set(names), "Capture roster/rows differ")
    out = {}
    for n in names:
        path = folder / (n + ".npy")
        require(digest(path) == manifest["array_sha256"][n], f"Capture SHA differs: {n}")
        ar = np.load(path, mmap_mode="r", allow_pickle=False)
        require(ar.shape == shape and ar.dtype.str == "<f4" and all(np.isfinite(x).all() for x in ar), f"Invalid capture: {n}")
        out[n] = ar
    return out, manifest["array_sha256"]


def document_header(magic, n, v, rows_sha, doc):
    key = hashlib.sha256(bytes.fromhex(rows_sha) + b"\x00" + doc.encode("ascii")).digest()
    return WIRE.pack(magic, n, v, key)


def pack4(words):
    return ((words[::2] << 4) | words[1::2]).astype("u1").tobytes()


def unpack4(raw):
    buf = np.frombuffer(raw, dtype="u1")
    out = np.empty(len(buf) * 2, dtype="u1")
    out[::2] = buf >> 4
    out[1::2] = buf & 15
    return out


def output_native(path, native, v, rows_sha, doc):
    n = len(native)
    h = hashlib.sha256()
    info = {}
    with path.open("xb") as f:
        def put(buf):
            h.update(buf)
            f.write(buf)
        put(document_header(b"SCN1", n, v, rows_sha, doc))
        for row in native:
            put(row[:4].tobytes())
        for b in WIDTHS:
            for row in native:
                put(pack4((row[4:4+v] >> (16-b)) & 15))
            info[str(b)] = dict(bytes=f.tell(), sha256=h.hexdigest())
    require(path.stat().st_size == info["8"]["bytes"], "Native physical size")
    return info


def topk_width(v, b):
    return min(v - 1, (8 + v*b//8 - 4)//12)


def output_topk(path, teacher, ix, v, b, rows_sha, doc, runtime):
    torch, api = runtime
    k = topk_width(v,b)
    with path.open("xb") as f:
        f.write(document_header(f"SCQ{b}".encode(), len(ix), v, rows_sha, doc))
        for i in ix:
            lp = torch.from_numpy(teacher[i].copy()).log_softmax(-1)
            head = api["topk_of"](lp, k)
            f.write(head.ids.numpy().astype("<i8").tobytes())
            f.write(head.logprobs.numpy().astype("<f4").tobytes())
            f.write(head.tail.numpy().astype("<f4").tobytes())
    size = path.stat().st_size
    require(size == WIRE.size + len(ix)*(12*k + 4), "Qeval physical size")
    return dict(k=k, bytes=size, sha256=digest(path))


def pack(folder, family, zig, fixture=False):
    v, rows, docs, rows_sha = identity(folder, family, fixture)
    teacher, sha = checked_arrays(folder, ("teacher",), (len(rows),v), rows_sha, "teacher-capture.json")
    runtime = qeval(QEV)
    crt = ctypes.CDLL("ucrtbase.dll")
    crt._controlfp.argtypes = [ctypes.c_uint, ctypes.c_uint]
    crt._controlfp.restype = ctypes.c_uint
    def check_rounding():
        require(crt._controlfp(0,0) == 0x8001f and crt.fegetround() == 0, "Native writer rounding mode differs")
    final = folder / "packets"
    require(not final.exists(), "Packets already exist")
    tmp = Path(tempfile.mkdtemp(prefix="pack-", dir=folder))
    try:
        with compiled_writer(WRITER, zig) as (emit, provenance):
            expected = read(AUDIT / "native/fullword/normalizer/evidence/ucrt-expf.json")["ucrt_sha256"]
            require(provenance["ucrtbase_sha256"] == expected, "Unverified C runtime")
            check_rounding()
            outputs = {}
            for doc, ix in docs.items():
                native = [emit(teacher["teacher"][i]) for i in ix]
                prefix = output_native(tmp / f"{doc}.native", native, v, rows_sha, doc)
                matched = {str(b):output_topk(tmp / f"{doc}.q{b}", teacher["teacher"], ix, v, b, rows_sha, doc, runtime) for b in WIDTHS}
                require(all(0 <= prefix[str(b)]["bytes"] - matched[str(b)]["bytes"] < 12*len(ix) for b in WIDTHS), "Matched budget differs")
                outputs[doc] = dict(native=prefix, topk=matched)
            check_rounding()
        save(tmp/"packets.json", dict(family=family, rows_sha256=rows_sha, teacher_sha256=sha["teacher"],
             bytes_per_document_header=WIRE.size, docs=outputs, writer=provenance, qeval_sha256=digest(QEV)))
        tmp.rename(final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def native_rows(folder, doc, n, v, rows_sha, receipts):
    path = folder / f"{doc}.native"
    h = hashlib.sha256()
    with path.open("rb") as f:
        def take(k):
            buf = f.read(k)
            require(len(buf)==k, "Short native prefix")
            h.update(buf)
            return buf
        require(take(WIRE.size)==document_header(b"SCN1", n, v, rows_sha, doc), "Incorrect native header")
        heads = np.frombuffer(take(n*8), dtype="<f4").reshape(n, 2)
        codes = np.zeros((n,v), dtype="u1")
        for b in WIDTHS:
            for j in range(n):
                codes[j] = (codes[j]<<4) | unpack4(take(v//2))
            require(receipts[str(b)] == dict(bytes=f.tell(), sha256=h.hexdigest()), "Native prefix receipt differs")
            yield b, heads, codes
        require(not f.read(1), "Trailing native data")


def qeval_points(folder, doc, ix, v, b, rows_sha, receipt, arr, runtime):
    torch, api = runtime
    path = folder / f"{doc}.q{b}"
    k = topk_width(v,b)
    require(receipt==dict(bytes=path.stat().st_size, sha256=digest(path), k=k), "Qeval receipt differs")
    result = []
    with path.open("rb") as f:
        require(f.read(WIRE.size)==document_header(f"SCQ{b}".encode(), len(ix), v, rows_sha, doc), "Qeval envelope differs")
        for i in ix:
            ids = np.frombuffer(f.read(k*8), dtype="<i8").copy()
            lp = np.frombuffer(f.read(k*4), dtype="<f4").copy()
            tail = np.frombuffer(f.read(4), dtype="<f4").copy().reshape(())
            head = api["CachedPosition"](*[torch.from_numpy(x).unsqueeze(0) for x in (ids,lp,tail)])
            weights = np.exp(lp.astype(float))
            denom = float(weights.sum()+tail)
            unit = float(tail)/(v-k)
            scores, uniform = {}, {}
            for name,z in arr.items():
                candidate = torch.from_numpy(z[i].copy()).unsqueeze(0).log_softmax(-1)
                scores[name] = float(api["topk_kl"](head, candidate)[0].item())
                logq = normalized(z[i])
                uniform[name] = -float(np.sum((weights-unit)*logq[ids]) + unit*logq.sum())/denom
            result.append((scores,uniform))
        require(not f.read(1), "Trailing qeval data")
    return result


def native_scores(head, codes, b, logits, logs, partitions):
    scale = float(head[0])
    box = PeakBox(scale, codes, b)
    if box.lo is None:
        weights = np.full(len(codes),1/len(codes))
    else:
        low, high = weight_table(scale, b)
        weights = low[codes] + high[codes]
        weights /= weights.sum()
    mids = {k:-float(np.sum(weights * lp)) for k,lp in logs.items()}
    single = {k:(math.nextafter(partitions[k][0]-box.upper(z),NINF),
                 math.nextafter(partitions[k][1]+box.upper(-z),PINF)) for k,z in logits.items()}
    paired = {}
    for a,c in combinations(NAMES,2):
        parts = contrast_with_partitions(logits[a], logits[c], partitions[a], partitions[c])
        paired[a,c] = pair_from_parts(box, *parts)
    return mids, single, paired


def mean(values):
    return math.fsum(values)/len(values)


def intervals(values):
    return [lower_mean([v[0] for v in values], False), lower_mean([v[1] for v in values], True)]


def select(names, pairs, default):
    upper = {n:0.0 for n in names}
    for a,c in combinations(names,2):
        lo,hi = pairs[f"{a}/{c}"]
        require(math.isfinite(lo) and math.isfinite(hi) and lo <= hi, "Invalid pair interval")
        upper[a] = max(upper[a],hi)
        upper[c] = max(upper[c],-lo)
    good = [n for n in names if upper[n] <= GAMMA]
    pick = default if default in good else min(good, key=lambda n:(upper[n],n), default=None)
    return pick,upper


def scope_tier(rows, indices, documents, receipt, b):
    records = [rows[i] for i in indices]
    points = {m:{n:mean([r[m][n] for r in records]) for n in NAMES} for m in POINTS}
    require(all(math.isfinite(v) for d in points.values() for v in d.values()), "Nonfinite point scores")
    single = {n:intervals([r["single"][n] for r in records]) for n in NAMES}
    separate,paired = {},{}
    for a,c in combinations(NAMES,2):
        key = f"{a}/{c}"
        paired[key] = intervals([r["paired"][a,c] for r in records])
        separate[key] = [math.nextafter(single[a][0]-single[c][1],NINF),math.nextafter(single[a][1]-single[c][0],PINF)]
    menus = {}
    for names in (NAMES, *combinations(NAMES,2)):
        key = "all" if len(names)==len(NAMES) else "/".join(names)
        picks = {m:min(names,key=lambda n:(points[m][n],n)) for m in POINTS}
        default = picks["midpoint"]
        picks["separate"], sep_upper = select(names,separate,default)
        picks["paired"], pair_upper = select(names,paired,default)
        picks["anchored_midpoint"] = default if pair_upper[default] <= GAMMA else None
        menus[key] = dict(names=list(names),picks=picks,upper_regret=dict(paired=pair_upper,separate=sep_upper),
                          anchor_pairs_required=len(names)-1,all_pairs_required=len(names)*(len(names)-1)//2)
    native_bytes = sum(receipt[d]["native"][str(b)]["bytes"] for d in documents)
    topk_bytes = sum(receipt[d]["topk"][str(b)]["bytes"] for d in documents)
    return dict(points=points, paired=paired, separate=separate, single_ce=single, menus=menus,
                native_bytes=native_bytes, topk_bytes=topk_bytes, n=len(records))


def blind(folder, family, fixture=False):
    v, source_rows, docs, rows_sha = identity(folder, family, fixture)
    n = len(source_rows)
    arr, sha = checked_arrays(folder,NAMES,(n,v),rows_sha,"candidates-capture.json")
    directory = folder/"packets"
    manifest_path = directory/"packets.json"
    manifest = read(manifest_path)
    require(manifest["family"]==family and manifest["rows_sha256"]==rows_sha and
            set(manifest["docs"])==set(docs) and manifest["qeval_sha256"]==digest(QEV), "Packet identity differs")
    receipt = manifest["docs"]
    runtime = qeval(QEV)
    records = {b:{} for b in WIDTHS}
    for doc,ix in docs.items():
        prepared = []
        for i in ix:
            logits = {name:z[i].astype(float) for name,z in arr.items()}
            logs = {name:normalized(z) for name,z in logits.items()}
            partitions = {name:certified_softmax(z)[2] for name,z in logits.items()}
            prepared.append((logits,logs,partitions))
        for b,heads,codes in native_rows(directory,doc,len(ix),v,rows_sha,receipt[doc]["native"]):
            points = qeval_points(directory,doc,ix,v,b,rows_sha,receipt[doc]["topk"][str(b)],arr,runtime)
            for j,i in enumerate(ix):
                mid,single,paired = native_scores(heads[j],codes[j],b,*prepared[j])
                q,uniform = points[j]
                records[b][i] = dict(midpoint=mid,single=single,paired=paired,matched_qeval=q,uniform_tail=uniform)
    scopes = {}
    for scope,ix in [("all",list(range(n))),*docs.items()]:
        subset = list(docs) if scope=="all" else [scope]
        tiers = {str(b):scope_tier(records[b],ix,subset,receipt,b) for b in WIDTHS}
        stops = {}
        for menu in tiers["4"]["menus"]:
            stops[menu] = {}
            for method in CERTS:
                first = next((str(b) for b in WIDTHS if tiers[str(b)]["menus"][menu]["picks"][method] is not None), None)
                stop = tiers[first or "8"]
                stops[menu][method] = dict(bits=int(first) if first else None, bytes=stop["native_bytes"],
                                           pick=stop["menus"][menu]["picks"][method] if first else None)
        scopes[scope] = dict(rows=ix,tiers=tiers,stops=stops)
    return dict(family=family,gamma=GAMMA,names=list(NAMES),rows_sha256=rows_sha,candidate_sha256=sha,
                packets_sha256=digest(manifest_path), reader_sha256=digest(Path(__file__)), scopes=scopes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("pack","blind"))
    p.add_argument("--work", type=Path, default=BASE/"selfrun-common-input")
    p.add_argument("--family", choices=FAMILIES, required=True)
    p.add_argument("--zig", type=Path, default=ZIG)
    a = p.parse_args()
    require(__debug__, "Repository certificate routines require assertions")
    directory = a.work / a.family
    if a.mode == "pack":
        pack(directory,a.family,a.zig)
        print(directory/"packets/packets.json",flush=True)
    else:
        save(directory/"forecast.json",blind(directory,a.family))
        print(directory/"forecast.json",flush=True)


if __name__=="__main__":
    main()


