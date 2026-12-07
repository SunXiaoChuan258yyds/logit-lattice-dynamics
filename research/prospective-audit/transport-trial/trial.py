"""Run registered service batches. Requires an immutable registration commit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import random
import struct
import subprocess
import sys
import threading
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
EXT = HERE.parent / "external-tasks"
sys.path[:0] = [str(HERE), str(EXT)]
from service import RangeCache, fetch, server
import reader as rd
import native_intervals
import peak_support
import numpy as np


SEED = 20261207
CELLS = {
    "slow-shared": (2_000_000, 5, "shared"),
    "fast-shared": (20_000_000, 5, "shared"),
    "delayed-shared": (20_000_000, 80, "shared"),
    "fast-private": (20_000_000, 5, "private"),
    "fast-warm": (20_000_000, 5, "warm"),
}
ARMS = ("progressive", "direct", "qeval", "i1")
CAL = bytes(range(256)) * 16384


def schedule():
    rng = random.Random(SEED)
    result = []
    for block in range(1, 8):
        cells = list(CELLS)
        rng.shuffle(cells)
        families = ["danube", "olmo"]
        rng.shuffle(families)
        for cell in cells:
            arms = list(ARMS)
            rng.shuffle(arms)
            result.append((block, cell, families.copy(), arms))
    return result


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


class ByteInput:
    def __init__(self, raw):
        self.raw = raw

    def read_bytes(self):
        return self.raw


class Inputs:
    def __init__(self, work, qsrc):
        self.work, self.qsrc = work, qsrc
        index = rd.read(EXT / "raw-index.json")["files"]
        def checked(rel):
            data = (work / rel).read_bytes()
            item = index[rel]
            require(len(data) == item["bytes"] and digest(data) == item["sha256"], rel)
            return data
        self.docs = rd.read(EXT / "inputs.json")["dataset"]["documents"]
        self.tasks = {t: data["files"] for t, data in rd.read(EXT / "preflight.json")["tasks"].items()}
        self.cap = json.loads(checked("capture.json"))
        self.prod = json.loads(checked("production.json"))
        self.manifests, self.objects, self.valid_ranges = {}, {}, []
        self.files = []
        for family in ("danube", "olmo"):
            base = family + "/packets/primary/"
            m = json.loads(checked(base + "manifest.json"))
            require(digest(checked(base + "meta.json")) == m["meta"], family)
            self.manifests[family] = m
            for name in ("qeval", "native", "prefix"):
                key = family + "/" + name
                raw = checked(base + name + ".bin")
                self.objects[key] = raw
                ends = [len(raw)] if name != "prefix" else [m["prefix"][str(k)]["bytes"] for k in rd.WIDTHS]
                lo = 0
                for hi in ends:
                    self.valid_ranges.append((key, lo, hi))
                    lo = hi
                require(lo == len(raw), key)
        self.sizes = {k: len(v) for k, v in self.objects.items()}
        for task, names in self.tasks.items():
            family = task.split("/")[0]
            for name in names:
                real = self.cap["models"][name]["alias_of"] or name
                self.files.extend(work / family / "capture" / real / (str(doc["index"]) + ".npy") for doc in self.docs)

    def warm_candidates(self):
        buf = bytearray(1 << 20)
        for path in self.files:
            with path.open("rb") as f:
                while f.readinto(buf):
                    pass


def full_certificate(raw, m, arrays, names, parts, cheap):
    n, v = m["n"], m["v"]
    stride = 8 + 2 * (v + v % 2)
    require(len(raw) == 44 + n * stride and digest(raw) == m["native_sha256"], "native digest/size")
    require(rd.WIRE.unpack_from(raw) == (b"R16A", n, v, bytes.fromhex(m["meta"])), "native header")
    offsets = [44 + i * stride for i in range(n)]
    headers = [struct.unpack_from("<ff", raw, i) for i in offsets]
    codes = [np.frombuffer(raw, "<u2", v, i + 8) for i in offsets]
    return rd.evaluate(headers, codes, 16, arrays, names, parts, True, cheap)


def progressive_certificate(first, cache, key, m, arrays, names, parts, cheap):
    n, v = m["n"], m["v"]
    codes = np.zeros((n, v), dtype="<u2")
    hasher = hashlib.sha256()
    lo, previous = 0, None
    for bits, step in zip(rd.WIDTHS, rd.UNIT_BITS):
        receipt = m["prefix"][str(bits)]
        hi = receipt["bytes"]
        raw = first.result() if lo == 0 else cache.get(key, lo, hi).result()
        hasher.update(raw)
        require(hasher.hexdigest() == receipt["sha256"], f"prefix at {bits}")
        stream = io.BytesIO(raw)
        if lo == 0:
            require(rd.WIRE.unpack(stream.read(rd.WIRE.size)) == (b"RBP1", n, v, bytes.fromhex(m["meta"])), "prefix header")
            headers = list(struct.iter_unpack("<ff", stream.read(8 * n)))
        for row in range(n):
            block = stream.read((v * step + 7) // 8)
            codes[row] = (codes[row] << step) | rd.unpack_part(block, step, v)
        require(stream.tell() == len(raw), "prefix stage size")
        result = rd.evaluate(headers, codes, bits, arrays, names, parts, True, cheap, previous)
        previous = result["interval"]
        if result["pick"] is not None or bits == 16:
            return bits, result
        lo = hi
    raise RuntimeError("Missing full stage")


def query(inputs, task, arm, cache, batch_start):
    start = time.perf_counter()
    names = inputs.tasks[task]
    if arm == "i1":
        pick, = [name for name in names if "-i1-" in name]
        return dict(pick=pick, candidate_bytes=0, start=start-batch_start, end=time.perf_counter()-batch_start)
    family = task.split("/")[0]
    m = inputs.manifests[family]
    qkey = family + "/qeval"
    q = cache.get(qkey, 0, inputs.sizes[qkey])
    if arm == "progressive":
        key = family + "/prefix"
        native = cache.get(key, 0, m["prefix"]["4"]["bytes"])
    if arm == "direct":
        key = family + "/native"
        native = cache.get(key, 0, inputs.sizes[key])
    arrays, loaded, hashes = rd.load_candidates(inputs.work, family, names, inputs.docs, inputs.cap, 0)
    if arm != "qeval":
        parts = rd.prepare(arrays, names)
    point = rd.point(ByteInput(q.result()), m, arrays, inputs.qsrc)
    pick = point["pick"]
    out = dict(candidate_bytes=loaded, candidate_sha256=hashes, qeval_pick=pick, qeval_means=point["means"])
    if arm != "qeval":
        if arm == "direct":
            bits, cert = 16, full_certificate(native.result(), m, arrays, names, parts, pick)
        else:
            bits, cert = progressive_certificate(native, cache, key, m, arrays, names, parts, pick)
        pick = cert["pick"]
        out.update(bits=bits, interval=cert["interval"], adequate=cert["adequate"])
    out.update(pick=pick, start=start-batch_start, end=time.perf_counter()-batch_start)
    return out


def warm_worker(barrier):
    barrier.wait()


def batch(inputs, cell, arm, families):
    rate, rtt, mode = CELLS[cell]
    inputs.warm_candidates()
    peak_support.tables.cache_clear()
    native_intervals.weight_table.cache_clear()
    gc.collect()
    tasks = {}
    with ExitStack() as stack:
        port, logs = stack.enter_context(server(inputs.objects, rate, rtt))
        net = stack.enter_context(ThreadPoolExecutor(8))
        workers = stack.enter_context(ThreadPoolExecutor(2))
        for pool, n in [(net, 8), (workers, 2)]:
            barrier = threading.Barrier(n + 1)
            futures = [pool.submit(warm_worker, barrier) for _ in range(n)]
            barrier.wait()
            for f in futures:
                f.result()
        caches = [RangeCache(net, port, inputs.sizes) for _ in range(4 if mode == "private" else 1)]
        if mode == "warm":
            caches[0].preload(inputs.objects, inputs.valid_ranges)
        begin = time.perf_counter()
        pos = 0
        for family in families:
            group = {}
            for task in (family + "/Q4_K_S", family + "/Q4_K_M"):
                group[task] = workers.submit(query, inputs, task, arm, caches[pos % len(caches)], begin)
                pos += 1
            tasks.update((t, f.result()) for t, f in group.items())
        elapsed = time.perf_counter() - begin
    requests = [dict(row, start=row["start"]-begin, end=row["end"]-begin) for row in logs]
    return dict(seconds=elapsed, tasks=tasks, requests=requests, body_bytes=sum(x["hi"]-x["lo"] for x in logs),
                reused=sum(c.reused for c in caches), inflight=sum(c.inflight for c in caches))


def calibration(cell):
    rate, rtt, mode = CELLS[cell]
    durations = []
    with server({"probe": CAL}, rate, rtt) as (port, logs):
        for n in (1, len(CAL)):
            start = time.perf_counter()
            raw = fetch(port, "probe", 0, n, len(CAL))
            durations.append(time.perf_counter() - start)
            require(raw == CAL[:n], "calibration bytes")
    seconds = durations[1] - durations[0]
    effective = (len(CAL)-1) / seconds if seconds > 0 else None
    return dict(small_seconds=durations[0], bulk_seconds=durations[1], effective_Bps=effective,
                flagged=effective is None or abs(effective / rate - 1) > .25)


def verify_actions(record, oracle):
    for task, obs in record["data"]["tasks"].items():
        truth = oracle[task]["scopes"]["primary"]
        arm = record["arm"]
        if arm == "i1":
            require(obs["pick"] in truth["names"] and "-i1-" in obs["pick"], task)
            continue
        require(obs["candidate_sha256"] == truth["candidate_sha256"] and
                obs["candidate_bytes"] == truth["candidate_bytes"], "candidate mismatched " + task)
        require(obs["qeval_pick"] == truth["qeval"]["pick"] and
                obs["qeval_means"] == truth["qeval"]["means"], "qeval mismatched " + task)
        if arm in ("direct", "progressive"):
            expected = truth["direct"] if arm == "direct" else truth["dual"]["stages"][str(truth["dual"]["first_bits"])]
            require(obs["bits"] == (16 if arm == "direct" else truth["dual"]["first_bits"]), "stop " + task)
            for key in ("pick", "interval", "adequate"):
                require(obs[key] == expected[key], f"{task} {key} disagrees")


def registry(commit):
    require(len(commit) == 40 and all(c in "0123456789abcdef" for c in commit), "full Git registration SHA required")
    files = [HERE / f for f in ("PROTOCOL.md", "service.py", "trial.py", "report.py")]
    root = HERE.parents[2]
    for path in files:
        rel = path.relative_to(root).as_posix()
        locked = subprocess.check_output(["git", "show", f"{commit}:{rel}"], cwd=root)
        require(locked.replace(b"\r\n", b"\n") == path.read_bytes().replace(b"\r\n", b"\n"), "registration mismatch " + rel)


def append(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--qeval-source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--registration", required=True)
    args = ap.parse_args()
    require(not sys.flags.optimize, "reader integrity checks require Python without -O")
    registry(args.registration)
    torch, _ = rd.qeval(args.qeval_source)
    torch.set_num_interop_threads(1)
    # Torch initialization and its first normalization never fall on a measured arm.
    torch.arange(128, dtype=torch.float32).log_softmax(-1)
    inputs = Inputs(args.work, args.qeval_source)
    oracle = rd.read(EXT / "predictions.json")["tasks"]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    machine = dict(registration=args.registration, seed=SEED, cpu=platform.processor(), os=platform.platform(),
                   python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                   torch_threads=torch.get_num_threads(), candidate_files=len(inputs.files),
                   total_warm_teacher_bytes=sum(inputs.sizes.values()), object_bytes=inputs.sizes)
    meta = out / "machine.json"
    if meta.exists():
        require(rd.read(meta) == machine, "resume host/software/registration changed")
    else:
        rd.save(meta, machine)
    path = out / "observations.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()] if path.exists() else []
    seen = {(r["block"], r["cell"], r["arm"]) for r in rows}
    require(len(seen) == len(rows), "duplicate completed arm")
    for block, cell, families, arms in schedule():
        for slot, arm in enumerate(["probe", *arms]):
            identity = (block, cell, arm)
            if identity in seen:
                continue
            row = dict(block=block, cell=cell, arm=arm, slot=slot, families=families)
            try:
                row["data"] = calibration(cell) if arm == "probe" else batch(inputs, cell, arm, families)
                if arm != "probe":
                    verify_actions(row, oracle)
            except BaseException as error:
                append(out / "failed-attempts.jsonl", dict(row, error=repr(error)))
                raise
            append(path, row)
            print(block, cell, arm, "complete", flush=True)


if __name__ == "__main__":
    main()
