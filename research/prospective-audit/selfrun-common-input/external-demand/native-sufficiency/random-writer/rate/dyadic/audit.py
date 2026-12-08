"""Check the power-of-two witness against the pinned native writer and row scorer."""
import argparse
import ctypes
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from native_oracle import ROOT, SOURCE, ZIG, compiled_oracle, subset
sys.path.insert(0, str(ROOT / "research/prospective-audit/native/orbits"))
from check_cpp_writer import compiled_writer

V, H = 248320, 124160
LEVEL = 60.625
UNIT = Fraction(1, 2048)
F = Fraction


def f32(number):
    return struct.unpack("<f", struct.pack("<f", number))[0]


def sha(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def check_row(name, writer, scorer, x, y, neutral, c):
    first = 2 * np.arange(H)
    x = np.where(neutral, 0, x)
    teacher = np.full(V, -128.0, dtype="<f4")
    teacher[first + x] = 0
    a = np.zeros(V, dtype="<f4")
    b = np.zeros(V, dtype="<f4")
    a[first + np.where(neutral, 1, y)] = -LEVEL
    b[first + np.where(neutral, 1, 1 - y)] = -LEVEL
    raw = writer(teacher)
    _, lp, active = subset(raw, V)
    assert np.array_equal(active, first + x)
    assert np.all(lp[active] == -c) and np.all(lp[first + 1 - x] <= -16)
    assert np.all(raw[4:][active] == 65535) and np.all(raw[4:][first + 1 - x] == 0)
    count_a = int(np.count_nonzero((x == y) & ~neutral))
    count_b = H - int(neutral.sum()) - count_a
    observed = [F(scorer.score(z, raw, 0)["kld"]) for z in (a, b)]
    assert observed == [count_a * UNIT, count_b * UNIT]
    return dict(name=name, neutral=int(neutral.sum()), counts=[count_a, count_b],
                native_kld=[str(q) for q in observed], row_sha256=sha(raw),
                candidate_sha256=[sha(a), sha(b)], header_hex=raw[:4].tobytes().hex())


def audit():
    row = np.arange(H)
    neutral = np.zeros(H, dtype=bool)
    alternating = row % 2
    with compiled_writer(SOURCE, ZIG) as (writer, writer_metadata), compiled_oracle() as scorer:
        e, lg = scorer.crt.expf, scorer.crt.log
        e.argtypes, e.restype = [ctypes.c_float], ctypes.c_float
        lg.argtypes, lg.restype = [ctypes.c_double], ctypes.c_double
        c = f32(lg(H))
        assert e(0) == 1 and e(-128) == 0 and 0 < H * F(e(-LEVEL)) < F(1, 2**53)
        p = e(-c)
        assert p.hex() == "0x1.0e40660000000p-17" and H * F(p) < F(101, 100)
        term = lambda z: F(f32(p * f32(f32(-c-z) + c)))
        assert term(0) == 0 and term(-LEVEL) == UNIT
        fixtures = [
            check_row("all matches", writer, scorer, alternating, alternating, neutral, c),
            check_row("no matches", writer, scorer, alternating, 1-alternating, neutral, c),
            check_row("alternating agreements", writer, scorer, alternating, np.zeros(H, int), neutral, c),
        ]
        signs_x, signs_y = np.array([0, 1, 1, 0, 1, 0, 1]), np.array([1, 0, 1, 0, 1, 0, 1])
        n, d = 3, len(signs_x)
        repeat, remainder = divmod(n*H, d)
        tiled = []
        for i in range(n):
            group = (i*H + row) // repeat
            good = group < d
            index = np.minimum(group, d-1)
            tiled.append(check_row(f"tiled row {i+1}", writer, scorer, signs_x[index], signs_y[index], ~good, c))
        assert sum(item["neutral"] for item in tiled) == remainder
        contrast = sum(F(item["native_kld"][0])-F(item["native_kld"][1]) for item in tiled) / n
        signed_count = sum(1 if x == y else -1 for x, y in zip(signs_x, signs_y))
        assert contrast == F(repeat*signed_count, n)*UNIT
        return dict(upstream_sha256=writer_metadata["upstream_source_sha256"],
                    writer_dll_sha256=writer_metadata["row_dll_sha256"],
                    scorer_dll_sha256=scorer.metadata["dll_sha256"],
                    ucrt_sha256=writer_metadata["ucrtbase_sha256"], compile_flags=scorer.metadata["compile_flags"],
                    vocabulary=V, pairs_per_row=H, candidate_negative=-LEVEL,
                    exp_negative_hex=e(-LEVEL).hex(), upper_bound_suppressed=str(H * F(e(-LEVEL))),
                    C_hex=c.hex(), decoded_active_hex=(-c).hex(), exp_active_hex=p.hex(),
                    active_mass=str(H * F(p)), term_at_zero=str(term(0)), term_at_negative=str(term(-LEVEL)),
                    lambda_exact=str(H*UNIT), max_exact_sum_rows=2**53//H,
                    max_post_division_contrast_error=str(H*UNIT / 2**53),
                    fixtures=fixtures, tiled=dict(d=d, repeat=repeat, remainder=remainder,
                    teacher_bits=signs_x.tolist(), menu_bits=signs_y.tolist(), sign_inner_product=signed_count,
                    exact_mean_contrast=str(contrast), rows=tiled))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result = json.dumps(audit(), indent=2, sort_keys=True) + "\n"
    if args.save:
        (HERE/"certificate.json").write_bytes(result.encode())
    print(result, end="")
