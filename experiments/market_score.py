"""Score the frozen Qwen market and enclose its per-row, A-minus-B KL contrasts."""
import argparse
import csv
import hashlib
import json
import math
from decimal import Decimal, localcontext
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from market_capture import DEFAULT, SOURCE, panel
from paired_reference import normalized
from rank_consumer import cached_kld_rows, encode_teacher
from rank_native_gguf import digest_file
from verified_storage import exp_hat, pair_sum

SCALE = 1 << 40
RECORD = np.dtype([("id", "<u4"), ("ticks", "<u8")], align=False)
KEYS = ["case", "stratum", "position"]
METHODS = ["dense", "uniform512", "grouped512", "uniform32768", "grouped32768"]
OUTPUT = Path("results/market")
U = 2.0**-53


def certified_softmax(z):
    """Relative softmax intervals and absolute log-partition interval on FP32 input."""
    z = np.asarray(z, dtype=np.float64)
    peak = float(z.max())
    y = z - peak
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite softmax input")
    # Beyond 512 nats the discarded partition sum is at most V*exp(-512).
    far = y < -512.
    span = min(512., float(-y.min()))
    squarings = max(0, math.ceil(math.log2(max(1., span / 64))))
    w = exp_hat(np.ldexp(np.maximum(y, -512.), -squarings))
    for _ in range(squarings):
        w *= w
    w[far] = 0.
    total = pair_sum(w)
    # Covers exp_hat, repeated squaring, the shifted argument and pairwise sum.
    rel = (2**squarings) * 2.0**-45 + (4 + math.ceil(math.log2(len(z))) + 2*span)*U
    with localcontext() as ctx:
        ctx.prec = 65
        anchor = Decimal.from_float(peak)
        lower = Decimal.from_float(math.nextafter(total*(1-2*rel), -math.inf))
        upper = Decimal.from_float(math.nextafter(total*(1+2*rel), math.inf))
        logz = (math.nextafter(float(anchor+lower.ln()), -math.inf),
                math.nextafter(float(anchor+upper.ln()), math.inf))
    return w / total, 4*rel, logz


def precise_ticks(z, ids):
    """Resolve a floor close to a grid line with high-precision decimal arithmetic."""
    unique, counts = np.unique(z, return_counts=True)
    if len(unique) == 1:
        return np.full(len(ids), SCALE // len(z), dtype=np.int64)
    peak_value = unique[-1]
    peak = Decimal.from_float(float(peak_value))
    for precision in (55, 100, 200):
        with localcontext() as ctx:
            ctx.prec = precision
            def weight(x):
                return (Decimal.from_float(float(x)) - peak).exp()
            total = sum(weight(x)*int(n) for x, n in zip(unique, counts))
            # Each positive term has at most two rounded operations. Including
            # sequential accumulation, argument and division errors costs < this.
            err = Decimal(10000 + 8*len(z)) * Decimal(10)**(2-precision)
            floors = []
            for i in ids:
                mid = weight(z[i]) * SCALE / total
                a, b = int(mid*(1-err)), int(mid*(1+err))
                if a != b and z[i] == peak_value:
                    # Other finite logits have positive mass. Each of the M
                    # tied maxima has strictly less than 1/M probability.
                    b = min(b, (SCALE-1)//int(counts[-1]))
                if a != b:
                    break
                floors.append(a)
            if len(floors) == len(ids):
                return np.array(floors, dtype=np.int64)
    raise ArithmeticError("Could not certify a head probability floor")


def certificate_packet(z, k, softmax=None):
    # Descending logit, then ascending ID, fixes exact boundary ties.
    ids = np.argsort(-z, kind="stable")[:k]
    p, relative, _ = certified_softmax(z) if softmax is None else softmax
    scaled = p[ids] * SCALE
    low = np.floor(np.nextafter(scaled*(1-relative), -np.inf)).astype(np.int64)
    high = np.floor(np.nextafter(scaled*(1+relative), np.inf)).astype(np.int64)
    far = (z[ids].astype(float)-float(z.max())) < -512.
    low[far], high[far] = 0, 0
    uncertain = low != high
    if np.any(uncertain):
        low[uncertain] = precise_ticks(z, ids[uncertain])
    packet = np.empty(k, dtype=RECORD)
    packet["id"], packet["ticks"] = ids, low
    return packet


def endpoints(packet, d):
    """Greedy min/max for the integer-capacity box with total mass SCALE."""
    ids = packet["id"]
    ticks = packet["ticks"].astype(np.int64)
    residual = SCALE - int(ticks.sum())
    caps = np.full(len(d), int(ticks[-1])+1, dtype=np.int64)
    caps[ids] = 1
    if residual < 0 or int(caps.sum()) < residual:
        raise ValueError("Infeasible packet")
    base = pair_sum(ticks.astype(float) / SCALE * d[ids])
    order = np.argsort(d, kind="stable")

    def fill(idx):
        cum = np.cumsum(caps[idx], dtype=np.int64)
        full = int(np.searchsorted(cum, residual, side="right"))
        used = int(cum[full-1]) if full else 0
        add = pair_sum(caps[idx[:full]].astype(float) / SCALE * d[idx[:full]]) if full else 0.
        last = ((residual-used) / SCALE * d[idx[full]]) if used < residual else 0.
        return base + add + last

    return fill(order), fill(order[::-1])


def add_partitions(bottom, top, a, b, za, zb):
    # Covers FP64 differences, products, the pairwise reduction and the
    # additions below, including cancellation against the log-partition gap.
    size = 1 + np.max(np.abs(a)) + np.max(np.abs(b)) + max(map(abs, za)) + max(map(abs, zb))
    error = (16 + 2*math.ceil(math.log2(len(a)))) * U * size
    return (math.nextafter((bottom + (za[0]-zb[1])) - error, -math.inf),
            math.nextafter((top + (za[1]-zb[0])) + error, math.inf))


def pair_bounds(packet, a, b, za, zb):
    if np.array_equal(a, b):
        return 0., 0.
    bottom, top = endpoints(packet, b-a)
    return add_partitions(bottom, top, a, b, za, zb)


def opened_bounds(softmax, a, b, za, zb):
    """Enclose the fully replayed contrast independently of the CSV point estimates."""
    if np.array_equal(a, b):
        return 0., 0.
    p, relative, _ = softmax
    d = b-a
    mid = pair_sum(p*d)
    # Kept coordinates have relative mass error <= relative. Discarded
    # coordinates contribute <= V*exp(-512). Their combined L1 bound is
    # below 2*relative here, including rounding of the computed mass sum.
    radius = 2*relative*float(np.max(np.abs(d)))
    return add_partitions(mid-radius, mid+radius, a, b, za, zb)


def readers(z, q, ks=(512, 32768), *, include_public=False):
    lp, lq = normalized(z), normalized(q)
    scores = [(np.exp(lp)*(lp-lq)).sum(axis=1)]
    public = []
    for k in ks:
        ids, stored = encode_teacher(z, k)
        h = np.exp(stored.astype(float))
        tail = max(-np.expm1(-1e-7), 1-h.sum())
        total = h.sum() + tail
        h, tail = h/total, tail/total
        mask = np.ones(len(z), dtype=bool)
        mask[ids] = False
        head = (h*(np.log(h)-lq[:, ids])).sum(axis=1)
        tail_q = lq[:, mask]
        grouped = head + tail*(np.log(tail)-np.logaddexp.reduce(tail_q, axis=1))
        uniform = head + tail*(np.log(tail / int(mask.sum()))-tail_q.mean(axis=1))
        scores.extend([uniform, grouped])
        if include_public:
            shape = (len(q), len(ids))
            raw = cached_kld_rows(np.broadcast_to(ids, shape), np.broadcast_to(stored, shape),
                                  q, len(z), dtype=np.float32)
            if not np.isfinite(raw).all():
                raise ValueError("Nonfinite source-consumer score")
            public.append(np.maximum(raw, np.float32(0.)).astype(float))
    points = np.stack(scores, axis=1)
    return (points, np.stack(public, axis=1)) if include_public else points


def run(root, output):
    selection_path = root/"selection.json"
    selection = json.loads(selection_path.read_bytes())
    receipt = json.loads((root/"teacher-receipt.json").read_bytes())
    if (receipt["selection_sha256"] != digest_file(selection_path) or selection["revision"] != SOURCE["revision"]
            or selection["width"] != SOURCE["width"] or selection["valid_token_count"] != SOURCE["valid"]):
        raise ValueError("Selection or teacher receipt mismatch")
    selection_rows = {(x["case"], x["stratum"]): x for x in selection["rows"]}
    receipts = {(x["spec"]["case"], x["spec"]["stratum"]): x for x in receipt["receipts"]}
    cases = panel(root)
    order = [(case, s, pos) for case, _, positions in cases for s, pos in enumerate(positions)]
    if len(order) != 168 or len(selection["rows"]) != 168 or len(receipt["receipts"]) != 168:
        raise ValueError("Incomplete frozen panel")
    names = [n for n in SOURCE["models"] if n != "control"]
    width, valid = SOURCE["width"], SOURCE["valid"]
    inputs = {}
    for name in [*names, "control"]:
        path = root/(name+".npy")
        run_info = json.loads((root/(name+"-run.json")).read_bytes())
        docs = [dict(case=c, positions=p, n_tokens=len(ids)) for c, ids, p in cases]
        if (run_info["candidate"] != name or run_info["gguf"] != SOURCE["models"][name]
                or run_info["documents"] != docs or digest_file(path) != run_info["sha256"]):
            raise ValueError("Capture metadata or digest mismatch for " + name)
        inputs[name] = np.load(path, mmap_mode="r", allow_pickle=False)
        if inputs[name].dtype.str != "<f4" or inputs[name].shape != (168, width):
            raise ValueError("Invalid candidate array for " + name)

    tables = {"scores": [], "contrasts": [], "control": [], "opened-bounds": [], "score-public": []}
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging_dir:
        staging = Path(staging_dir)
        with (staging/"head512.bin").open("wb") as stream:
            for row, key in enumerate(order):
                case, s, pos = key
                spec, rec = selection_rows[case, s], receipts[case, s]
                path = root/spec["npy"]
                source = np.load(path, allow_pickle=False)
                if (spec["position"] != pos or rec["spec"] != spec or source.shape != (width,)
                        or rec["revision"] != SOURCE["revision"] or rec["status"] != 206
                        or rec["linked_sha256"] != spec["source_sha256"]
                        or source.dtype.str != "<f4" or digest_file(path) != rec["npy_sha256"]
                        or hashlib.sha256(source.tobytes()).hexdigest() != rec["range_sha256"]):
                    raise ValueError("Teacher alignment or digest mismatch at " + str(key))
                z = source[:valid]
                q = np.stack([inputs[n][row, :valid] for n in [*names, "control"]]).astype(float)
                if not np.isfinite(z).all() or not np.isfinite(q).all():
                    raise ValueError("Nonfinite valid-vocabulary output at " + str(key))
                scores, public = readers(z, q, include_public=True)
                teacher = certified_softmax(z)
                packet_bytes = certificate_packet(z, 512, teacher).tobytes()
                stream.write(packet_bytes)
                packet = np.frombuffer(packet_bytes, dtype=RECORD)
                intervals = [certified_softmax(x)[2] for x in q[:-1]]
                for i, name in enumerate(names):
                    tables["scores"].append((*key, name, *scores[i]))
                    tables["score-public"].append((*key, name, *public[i]))
                tables["control"].append((*key, scores[-1, 0], int(np.argmax(z) == np.argmax(q[-1]))))
                for i, j in combinations(range(len(names)), 2):
                    delta = scores[i]-scores[j]
                    lo, hi = pair_bounds(packet, q[i], q[j], intervals[i], intervals[j])
                    read_lo, read_hi = opened_bounds(teacher, q[i], q[j], intervals[i], intervals[j])
                    if not read_lo <= delta[0] <= read_hi:
                        raise ArithmeticError("Dense gap outside opened-row enclosure")
                    if not lo <= delta[0] <= hi:
                        raise ArithmeticError("Dense gap outside packet enclosure")
                    tables["contrasts"].append((*key, names[i], names[j], *delta, lo, hi))
                    tables["opened-bounds"].append((*key, names[i], names[j], read_lo, read_hi))
        headers = {"scores": KEYS + ["candidate"] + METHODS,
                   "contrasts": KEYS + ["a", "b"] + METHODS + ["lower", "upper"],
                   "control": KEYS + ["kl", "top1_match"],
                   "opened-bounds": KEYS + ["a", "b", "lower", "upper"],
                   "score-public": KEYS + ["candidate", "public512", "public32768"]}
        for table, records in tables.items():
            with (staging/(table+".csv")).open("w", encoding="utf8", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(headers[table])
                writer.writerows(records)
        for file in staging.iterdir():
            file.replace(output/file.name)


def self_test():
    """Compare the greedy reader with all feasible box-simplex vertices."""
    rng = np.random.default_rng(6087)
    tested = 0
    for n in range(3, 9):
        for k in range(1, min(n, 4)):
            examples = [np.zeros(n), rng.normal(size=n), np.linspace(-300., 300., n)]
            for example in examples:
                z = example.astype("<f4")
                packet = certificate_packet(z, k)
                ids = packet["id"]
                base = np.zeros(n, dtype=np.int64)
                base[ids] = packet["ticks"]
                caps = np.full(n, int(packet["ticks"][-1])+1)
                caps[ids] = 1
                with localcontext() as ctx:
                    ctx.prec = 500
                    weights = [Decimal.from_float(float(v)).exp() for v in z]
                    exact = [int(weights[int(i)]*SCALE/sum(weights)) for i in ids]
                    assert np.array_equal(packet["ticks"], exact)
                d = rng.normal(size=n)
                vertices = []
                for free in range(n):
                    fixed = [i for i in range(n) if i != free]
                    for bits in product((0, 1), repeat=n-1):
                        x = base.copy()
                        x[fixed] += np.array(bits)*caps[fixed]
                        x[free] += SCALE - int(x.sum())
                        if base[free] <= x[free] <= base[free]+caps[free]:
                            vertices.append(math.fsum(d*x/SCALE))
                np.testing.assert_allclose(endpoints(packet, d),
                                           [min(vertices), max(vertices)], atol=2e-15, rtol=0.)
                a, b = rng.normal(size=(2, n)).astype("<f4").astype(float)
                za, zb = certified_softmax(a)[2], certified_softmax(b)[2]
                with localcontext() as ctx:
                    ctx.prec = 90
                    az = sum(Decimal.from_float(v).exp() for v in a).ln()
                    bz = sum(Decimal.from_float(v).exp() for v in b).ln()
                    exact_gap = az-bz + sum(
                        w*(Decimal.from_float(y)-Decimal.from_float(x))
                        for w, x, y in zip(weights, a, b))/sum(weights)
                lo, hi = opened_bounds(certified_softmax(z), a, b, za, zb)
                assert Decimal.from_float(lo) <= exact_gap <= Decimal.from_float(hi)
                points, public = readers(z, np.stack([a, b]), ks=(1, 2), include_public=True)
                assert lo <= points[0, 0]-points[1, 0] <= hi
                for col, kk in enumerate((1, 2)):
                    heads, logs = encode_teacher(z, kk)
                    for row, candidate in enumerate((a, b)):
                        scalar = max(0., float(cached_kld_rows(heads, logs, candidate, n)))
                        assert public[row, col] == scalar
                tested += 1
    return tested


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--self-test", action="store_true", help="Check independent synthetic LP vertices")
    args = parser.parse_args()
    if args.self_test:
        print("Verified", self_test(), "synthetic simplex/box problems")
    else:
        run(args.root, args.out)
