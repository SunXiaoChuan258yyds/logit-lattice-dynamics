"""Independent post-lock replay for the physical mixed files and published contrasts."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
from decimal import Decimal, localcontext
from fractions import Fraction

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from mixed_record import decode, feasible, point_weights, r
from verified_storage import exp_hat, pair_sum, plus_exact

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
STUDY = HERE.parents[1]
D = Decimal.from_float
MODES = ("offset", "avx2")
H = struct.Struct("<4sII32s")


def qa_lock(commit):
    """Both mixed forecasts and pure forecasts must be present at this immutable commit."""
    assert len(commit) == 40 and all(c in "0123456789abcdef" for c in commit)
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=ROOT, check=True)
    for path in [HERE/f"qa/{f}-forecast.json" for f in ("lfm350", "smol360")] + [STUDY/"publisher-qa/forecasts.json"]:
        key = path.relative_to(ROOT).as_posix()
        frozen = subprocess.check_output(["git", "show", commit + ":" + key], cwd=ROOT)
        assert json.loads(frozen) == r.read(path)


def exact_shift(row):
    x = np.asarray(row, dtype=float)
    return plus_exact(x, -float(x.max()))


def reference_weights(row):
    y = exact_shift(row)
    # All registered rows are in this certified exp range. For a new range, fail explicitly.
    assert y.min() >= -64
    mid = exp_hat(y)
    lo = np.maximum(0, np.nextafter(mid*(1-2**-44), -np.inf))
    hi = np.minimum(1, np.nextafter(mid*(1+2**-44), np.inf))
    lo[y == 0] = hi[y == 0] = 1
    return y, lo, hi, sum_lo(lo), sum_hi(hi)


def sum_lo(x):
    return math.nextafter(pair_sum(x)*(1-2**-43), 0.)


def sum_hi(x):
    return math.nextafter(pair_sum(x)*(1+2**-43), math.inf)


def log_endpoint(x, high):
    with localcontext() as ctx:
        ctx.prec = 65
        y = D(x).ln()
        y = y.next_plus() if high else y.next_minus()
        return math.nextafter(float(y), math.inf if high else -math.inf)


def reference_scores(z, point, wlo, whi, slo, shi):
    y, _, _, zl, zh = reference_weights(z)
    delta = -y
    # Products are nonnegative; factor 2^-43 also covers product roundoff.
    lo = math.nextafter(sum_lo(wlo*delta)/shi, -math.inf)
    hi = math.nextafter(sum_hi(whi*delta)/slo, math.inf)
    ce = (math.nextafter(log_endpoint(zl, False)+lo, -math.inf),
          math.nextafter(log_endpoint(zh, True)+hi, math.inf))
    point_ce = math.log(pair_sum(np.exp(y))) + pair_sum(point*delta)
    return ce, point_ce


def reconstructed_point(scale, codes, ids, lp):
    head = np.exp(lp.astype(float))
    h = pair_sum(head)
    weights = np.ones(len(codes))
    if 2**-30 <= scale <= 32/65535:
        k = np.arange(16, dtype=float)
        a = np.exp(scale*(4096*k-.5-1/32)-16)*(1-2**-44)
        b = np.exp(scale*(4096*(k+1)-.5+1/32)-16)*(1+2**-44)
        a[0] = 0.
        weights = (a+b)[codes]
    weights[ids] = 0.
    weights *= max(0., 1-h) / pair_sum(weights)
    weights[ids] = head / max(1., h)
    return weights


def check_frame(data, native, q4, rows_sha, doc, n, v, original):
    k = v//24
    k4 = original["topk"]["4"]["k"]
    binding = hashlib.sha256(bytes.fromhex(rows_sha)+b"\0"+doc.encode("ascii")).digest()
    assert H.unpack_from(data) == (b"SCM8", n, v, binding)
    assert H.unpack_from(native) == (b"SCN1", n, v, binding)
    assert H.unpack_from(q4) == (b"SCQ4", n, v, binding)
    prefix = H.size+n*(8+v//2)
    assert hashlib.sha256(native[:prefix]).hexdigest() == original["native"]["4"]["sha256"]
    assert hashlib.sha256(native).hexdigest() == original["native"]["8"]["sha256"]
    assert hashlib.sha256(q4).hexdigest() == original["topk"]["4"]["sha256"]
    assert len(data) == H.size+n*(8+v//2+12*k)
    assert len(native)-len(data) == n*((v%24)//2)
    for j in range(n):
        a = H.size+j*8
        b = H.size+n*8+j*(v//2)
        c = H.size+j*(12*k4+4)
        pos = H.size+j*(8+v//2+12*k)
        expect = native[a:a+8]+native[b:b+v//2]+q4[c:c+8*k]+q4[c+8*k4:c+8*k4+4*k]
        assert data[pos:pos+len(expect)] == expect
    return len(native)-len(data)


def check_scope(records, forecast, stats):
    n = len(records)
    for name, archived in forecast["scores"].items():
        mid = math.fsum(r[1][name] for r in records)/n
        stats["max_point_score_error"] = max(stats["max_point_score_error"], abs(mid-archived))
        assert abs(mid-archived) < 1e-11
    for mode in MODES:
        for key, (left, right) in forecast["bounds"][mode].items():
            a, b = key.split("/")
            lows = [Fraction(row[0][a][0])-Fraction(row[0][b][1]) for row in records]
            highs = [Fraction(row[0][a][1])-Fraction(row[0][b][0]) for row in records]
            lo, hi = sum(lows)/n, sum(highs)/n
            assert Fraction(left) <= lo <= hi <= Fraction(right), (mode, key, left, lo, hi, right)
            point_gap = math.fsum(row[1][a]-row[1][b] for row in records)/n
            archived_gap = forecast['scores'][a]-forecast['scores'][b]
            error = abs(point_gap-archived_gap)
            assert error < 2e-11
            stats['max_point_gap_error'] = max(stats['max_point_gap_error'], error)
            stats["scope_pair_intervals"] += 1


def run(panel, family, work, lock):
    if panel == "qa":
        qa_lock(lock)
        data = mats = work.parent/"publisher-qa"/family
        forecast_path = HERE/f"qa/{family}-forecast.json"
        files = data/"mixed-packets"
        src = r.read(data/"packets/packets.json")
    else:
        forecast_path = work/"mixed-record"/f"{panel}-{family}.json"
        files = forecast_path.with_suffix("")
        if panel == "census":
            data, mats = work/family, work/"census"/family
            src = r.read(STUDY/"records"/family/"packets.json")
        else:
            data = mats = work/"natural"/panel/family
            src = r.read(STUDY/"natural/records"/panel/(family+"-packets.json"))
    forecast = r.read(forecast_path)
    rows_sha = r.digest(data/"rows.json")
    assert rows_sha == src["rows_sha256"] == forecast["rows_sha256"]
    assert r.digest(data/"teacher.npy") == src["teacher_sha256"]
    teacher = np.load(data/"teacher.npy", mmap_mode="r")
    rows = r.read(data/"rows.json")
    docs = {}
    for row in rows["rows"]:
        docs.setdefault(row["doc"], []).append(row["row"])
    assert docs.keys() == forecast["packets"].keys() == src["docs"].keys()
    v = rows["width"]
    assert teacher.dtype == np.float32 and teacher.shape == (len(rows["rows"]), v)
    cand = {}
    for name, sha in forecast["candidates"].items():
        path = mats/(name+".npy")
        assert r.digest(path) == sha
        cand[name] = np.load(path, mmap_mode="r")
    stats = dict(panel=panel, family=family, rows=0, docs=len(docs), coordinates=0, scope_pair_intervals=0,
                 bytes=0, unused_ceiling_bytes=0, max_point_l1=0., max_point_score_error=0.,
                 max_mass_error=0., max_point_gap_error=0., decimal_coordinate_checks=0)
    all_rows = []
    for doc, ix in docs.items():
        receipt = forecast["packets"][doc]
        mixed = files/(doc+".mix8")
        original = data/"packets"/doc
        raw = mixed.read_bytes()
        stats["bytes"] += len(raw)
        stats["unused_ceiling_bytes"] += check_frame(raw, original.with_suffix(".native").read_bytes(),
               original.with_suffix(".q4").read_bytes(), rows_sha, doc, len(ix), v, src["docs"][doc])
        docrows = []
        for i, (scale, codes, ids, lp) in zip(ix, decode(mixed, doc, len(ix), v, rows_sha, receipt), strict=True):
            y, wlo, whi, slo, shi = reference_weights(teacher[i])
            reconstructed = reconstructed_point(scale, codes, ids, lp)
            point = point_weights(scale, codes, ids, lp)
            l1 = pair_sum(abs(reconstructed-point))
            me = abs(pair_sum(reconstructed)-1.)
            assert l1 < 1e-12 and me < 1e-13 and np.all(reconstructed >= 0)
            stats["max_mass_error"] = max(me, stats["max_mass_error"])
            stats["max_point_l1"] = max(l1, stats["max_point_l1"])
            for mode in MODES:
                box = feasible(scale, codes, ids, lp, mode)
                assert np.all(box.lower <= wlo) and np.all(whi <= box.upper), (panel, family, doc, i, mode)
                assert box.minimum <= slo <= shi <= box.maximum, (panel, family, doc, i, mode, slo, shi)
                for j in set((int(np.argmin(wlo-box.lower)),int(np.argmin(box.upper-whi)))):
                    with localcontext() as ctx:
                        ctx.prec = 80
                        exact = D(float(y[j])).exp()
                        lo, hi = (exact, exact) if y[j] == 0 else (exact.next_minus(), exact.next_plus())
                        assert D(float(box.lower[j])) <= lo <= hi <= D(float(box.upper[j]))
                    stats["decimal_coordinate_checks"] += 1
            ce, pts = {}, {}
            for name, arr in cand.items():
                ce[name], pts[name] = reference_scores(arr[i], reconstructed, wlo, whi, slo, shi)
            docrows.append((ce, pts))
            stats["rows"] += 1
            stats["coordinates"] += v
        if forecast["documents"]:
            check_scope(docrows, forecast["documents"][doc], stats)
        all_rows.extend(docrows)
    check_scope(all_rows, forecast["panel"], stats)
    assert stats["bytes"] == forecast["bytes"]
    return stats


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use normal Python assertion checking")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=ROOT.parent/"selfrun-common-input")
    cli.add_argument("--panel", required=True, choices=("census","panel1","panel2","qa"))
    cli.add_argument("--family", required=True)
    cli.add_argument("--qa-lock", default="")
    args = cli.parse_args()
    print(json.dumps(run(args.panel, args.family, args.work, args.qa_lock), sort_keys=True))

