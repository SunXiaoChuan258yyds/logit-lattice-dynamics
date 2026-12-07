"""Verify progressive-price, finite-budget and writer witnesses on synthetic inputs."""

import argparse
from fractions import Fraction
from itertools import permutations, product
from math import comb, exp, log
from pathlib import Path
import hashlib
import struct
import subprocess
import tempfile
from random import Random

from policy import block_targets, progressive_order, sample_blocks, split_midpoints, verify_progressively

PRICES = (2, 2, 4, 4)
DEPTHS = (0, 2, 4, 8, 12)
BLOCKS = (((4,), 2), ((2, 4), 3), ((1, 2, 3, 4), 18))
SOURCE_SHA = "393eebf0974352aa5906aaef5051d1350090492b9102c60c1ce75b1aec65bd24"


def choose(n, k):
    return comb(n, k) if 0 <= k <= n else 0


def completion(ends, order):
    t = 0
    done = {}
    start = 0
    for end in ends:
        for i in order:
            for r in range(start + 1, end + 1):
                t += PRICES[r - 1]
                done[i, r] = t
        start = end
    return done


def budget_probability(ends, vector, budget):
    n = len(vector)
    if not any(vector):
        return Fraction(1)
    end = next(j for j in ends if j >= max(vector))
    start = max(j for j in (0, *ends) if j < end)
    left = budget - n * DEPTHS[start]
    if left < 0:
        return Fraction(0)
    q, s = divmod(left, DEPTHS[end] - DEPTHS[start])
    if q >= n:
        return Fraction(1)
    active = [r for r in vector if r > start]
    k = len(active)
    cheap = sum(DEPTHS[r] - DEPTHS[start] <= s for r in active)
    return (Fraction(choose(q, k), comb(n, k)) +
            Fraction(cheap * choose(q, k - 1), n * comb(n - 1, k - 1)))


def test_orders():
    instances = 0
    for n in range(1, 4):
        orders = list(permutations(range(n)))
        ratio = 1 + Fraction(18 * (n - 1), 23)
        loads = {(i, r): 0 for i in range(n) for r in range(1, 5)}
        outcomes = []
        for ends, weight in BLOCKS:
            times = [completion(ends, order) for order in orders]
            outcomes.append((ends, weight, times))
            for table in times:
                for (i, r), t in table.items():
                    loads[i, r] += weight * t
        for (i, r), load in loads.items():
            assert Fraction(load, 23 * len(orders)) == ratio * DEPTHS[r]
        for vector in product(range(5), repeat=n):
            cost = sum(DEPTHS[r] for r in vector)
            k = sum(r > 0 for r in vector)
            expected = Fraction(0)
            for ends, weight, times in outcomes:
                finish = [max((t[i, r] for i, r in enumerate(vector) if r), default=0) for t in times]
                for budget in range(12 * n + 1):
                    empirical = Fraction(sum(f <= budget for f in finish), len(orders))
                    assert empirical == budget_probability(ends, vector, budget)
                    instances += 1
                expected += Fraction(weight * sum(finish), 23 * len(orders))
            assert (k == 0 and expected == 0) or expected <= cost * ratio
    return instances


def test_hidden_witness():
    # Enumerate every admissible schedule of two four-stage chains.
    visited = 0

    def extend(a, b, lengths):
        nonlocal visited
        if a + b == 8:
            clock = total = 0
            for price in lengths:
                clock += price
                total += price * clock
            assert total == ((2 * 12) ** 2 + 2 * 40) // 2
            assert Fraction(total, 2 * (12 ** 2 + 40) // 2) == Fraction(41, 23)
            visited += 1
            return
        if a < 4:
            extend(a + 1, b, [*lengths, PRICES[a]])
        if b < 4:
            extend(a, b + 1, [*lengths, PRICES[b]])

    extend(0, 0, [])
    return visited


def test_arbitrary_prices():
    settings = 0
    for length in range(1, 6):
        for prices in product((1, 2, 5), repeat=length):
            slope, targets = block_targets(prices)
            depths = [sum(prices[:r]) for r in range(length + 1)]
            leaves = []

            def traverse(x, weight, depth):
                assert depth < length
                ends, split = split_midpoints(prices, x)
                if ends is None:
                    xp, xm, prob = split
                    assert all(p * prob + m * (1 - prob) == h for p, m, h in zip(xp, xm, x))
                    traverse(xp, weight * prob, depth + 1)
                    traverse(xm, weight * (1 - prob), depth + 1)
                else:
                    mids = []
                    start = 0
                    for end in ends:
                        mid = Fraction(depths[start] + depths[end], 2)
                        mids.extend([mid] * (end - start))
                        start = end
                    assert tuple(mids) == x
                    leaves.append((weight, mids))

            traverse(targets, Fraction(1), 0)
            assert sum(w for w, _ in leaves) == 1
            for j, target in enumerate(targets):
                assert sum(w * mid[j] for w, mid in leaves) == target <= slope * depths[j + 1]
            # The convex decomposition and the prefix lower bound agree.
            assert max(targets[j] / depths[j + 1] for j in range(length)) == slope
            assert sample_blocks(prices, Random(15))[-1] == length
            realized = [0, 0]
            for doc, old, new in progressive_order(range(2), Random(19), stages=depths):
                assert realized[doc] == old
                realized[doc] = new
            assert realized == [depths[-1]] * 2
            settings += 1
    return settings


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def writer_replay(values):
    """Numerical source replay. Optional --source invokes the original C++ instead."""
    high, low = max(values), min(values)
    low = max(low, f32(high - 16))
    acc = sum(f32(exp(f32(x - high))) for x in values)
    floor = f32(f32(low - high) - f32(log(acc)))
    scale = f32(f32(high - low) / 65535)
    codes = []
    for x in values:
        if x <= low:
            codes.append(0)
            continue
        nearest = f32(f32(f32(1 / scale) * f32(x - low)) + 12582912)
        bits = struct.unpack("<I", struct.pack("<f", nearest))[0]
        codes.append((bits & 0x7fffff) - 0x400000)
    return struct.pack(f"<ff{len(codes)}H", scale, floor, *codes)


def exp_bounds(x):
    """Positive Taylor terms with geometric majorant of the remainder."""
    term = partial = Fraction(1)
    for k in range(1, 81):
        term *= x / k
        partial += term
    upper = partial + (term * x / 81) / (1 - x / 82)
    return partial, upper


def check_writer():
    scale = Fraction(1, 8192)
    eps = Fraction(1, 256)
    center = 63000
    high = (center + Fraction(3, 2) - eps) * scale
    low = (center - Fraction(1, 2) + eps) * scale
    maximum = 65535 * scale
    raw = tuple(float(x) for x in (high, low, 0, maximum))
    assert all(f32(x) == x for x in raw)
    bad = writer_replay(raw)
    good = writer_replay((raw[1], raw[0], *raw[2:]))
    cb = struct.unpack("<4H", bad[8:])
    cg = struct.unpack("<4H", good[8:])
    assert cb == (63001, 63000, 0, 65535) and cg == (63000, 63001, 0, 65535)
    assert bad[:8] == good[:8] and tuple(x >> 1 for x in cb) == tuple(x >> 1 for x in cg)
    h0, h1 = exp_bounds(high)
    l0, l1 = exp_bounds(low)
    z0, z1 = exp_bounds(maximum)
    blo = (h0 - l1) / (1 + h1 + l1 + z1)
    bhi = (h1 - l0) / (1 + h0 + l0 + z0)
    outh0, outh1 = exp_bounds((center + Fraction(3, 2) + eps) * scale)
    outl0, outl1 = exp_bounds((center - Fraction(1, 2) - eps) * scale)
    anchor0, anchor1 = exp_bounds((Fraction(131067, 2) - eps) * scale)
    ulo = (outh0 - outl1) / (2 * outl1 + anchor1)
    uhi = (outh1 - outl0) / (2 * outl0 + anchor0)
    assert Fraction("0.00007231149") < blo <= bhi < Fraction("0.00007231150")
    assert Fraction("0.00007289928") < ulo <= uhi < Fraction("0.00007289929")
    tau = Fraction(1, 10000)
    margin = (blo - Fraction(23, 24) * uhi) / 2
    assert tau + margin > Fraction("0.0001012248") and tau - margin < Fraction("0.0000987752")
    assert tau - 200 * margin < -tau
    return bad.hex(), good.hex()


def seven_token_witness():
    s = Fraction(1, 8192)
    eps = Fraction(1, 256)
    low_anchor = 65535 - Fraction(1, 64)
    t = 61439
    donors = (57344, 60416, 61184, 61424)
    values = [(t + Fraction(1, 2) - eps) * s, *(n * s for n in donors), 0, 65535 * s]
    assert all(f32(float(x)) == x for x in values)
    rows = []
    for donor in range(5):
        alternative = list(map(float, values))
        alternative[0], alternative[donor] = alternative[donor], alternative[0]
        row = writer_replay(alternative)
        rows.append(row)
        if donor == 0:
            continue
        assert row[:8] == rows[0][:8]
        codes = struct.unpack("<7H", row[8:])
        original = struct.unpack("<7H", rows[0][8:])
        old, new = (4, 6, 8, 12)[donor - 1], (6, 8, 12, 16)[donor - 1]
        assert [x >> (16 - old) for x in codes] == [x >> (16 - old) for x in original]
        assert codes[0] >> (16 - new) != original[0] >> (16 - new)
        assert ((codes[0] >> (16 - new)) + 1) * (2 ** (16 - new)) - 1 <= t - 15
    # Bound each exponential by rational Taylor sums with a rigorously bounded tail.
    ranges = [exp_bounds(Fraction(x)) for x in values]
    norm_lo, norm_hi = map(sum, zip(*ranges))
    theta_inverse = exp_bounds((low_anchor - t - Fraction(1, 2) - eps) * s)
    theta_lo, theta_hi = (1 / theta_inverse[1], 1 / theta_inverse[0])
    num_lo = ranges[0][0] - theta_hi * ranges[-1][1]
    num_hi = ranges[0][1] - theta_lo * ranges[-1][0]
    assert num_hi < 0
    blo, bhi = num_lo / norm_lo, num_hi / norm_hi
    elo, ehi = exp_bounds(15 * s)
    eta_lo = theta_lo * (1 - 1 / elo) / 7
    eta_hi = theta_hi * (1 - 1 / ehi) / 7
    assert Fraction("-0.0000004686") < blo <= bhi < Fraction("-0.0000004685")
    assert Fraction("0.0000066050") < eta_lo / 24 <= eta_hi / 24 < Fraction("0.0000066051")
    assert 338 * (-blo) < eta_lo and 339 * (-bhi) > eta_hi
    center, tau = Fraction("-0.00038"), Fraction("0.0001")
    assert 80 * blo - center - Fraction(1, 65536) > tau
    assert -80 * eta_lo / 24 - center + Fraction(1, 65536) < -tau
    theta = float((theta_hi + theta_lo) / 2)
    x = (exp(float(center)) - 1 + (1 - exp(-80 * theta)) / 8) / (exp(80) - 1)
    qa = (x, *((1 - x - .125) / 5 for _ in range(5)), .125)
    ratios = (80, 0, 0, 0, 0, 0, -80 * theta)
    logits_a = [log(q) for q in qa]
    logits_b = [a + r - float(center) for a, r in zip(logits_a, ratios)]
    assert max(map(abs, logits_a + logits_b)) < 90
    assert abs(sum(exp(x) for x in logits_b) - 1) < 1e-12
    assert all(abs(f32(x) - x) <= 2 ** -18 for x in logits_a + logits_b)
    # The reader buys full registered groups, and can stop even inside a randomized block.
    visits = 0
    for doc, target in product(range(24), (6, 8, 12, 16)):
        state = [4] * 24

        def reveal(i, old, new):
            assert state[i] == old
            state[i] = new

        passed, cost = verify_progressively(range(24), Random(doc + target), reveal,
                                            lambda: state[doc] >= target, 4)
        assert passed and cost == 4 * sum(bits - 4 for bits in state)
        visits += 1
    return [r.hex() for r in rows], visits


def upstream_core(source_path):
    source = source_path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA:
        raise ValueError("Unexpected upstream C++ source checksum")
    decoded = source.decode()
    return decoded[decoded.index("static inline int nearest_int("):decoded.index("static void process_logits(")]


def native_replay(source_path, compiler):
    core = upstream_core(source_path)
    header = "#include <algorithm>\n#include <cstdint>\n#include <cmath>\n#include <cstdio>\n#include <cstring>\n"
    main = r"""
int main() {
    const float s = 1.0f / 8192;
    float x[7] = {(61439.5f - 1.f/256)*s,57344*s,60416*s,61184*s,61424*s,0,65535*s};
    for (int k = 0; k != 5; ++k) {
        std::swap(x[0], x[k]);
        alignas(float) uint16_t row[12] = {};
        log_softmax(7, x, row, 0);
        for (const auto c : *reinterpret_cast<unsigned char (*)[22]>(row)) std::printf("%02x", c);
        std::printf("\n");
        std::swap(x[0], x[k]);
    }
}
"""
    with tempfile.TemporaryDirectory() as temp:
        scratch = Path(temp)
        cpp, binary = scratch / "row.cpp", scratch / "row.exe"
        cpp.write_text(header + core + main, encoding="utf-8")
        subprocess.run([*compiler, "-O0", "-std=c++17", str(cpp), "-o", str(binary)], check=True)
        native = subprocess.check_output([str(binary)], text=True).strip().splitlines()
    assert len(native) == 5 and len({row[:16] for row in native}) == 1
    expected, _ = seven_token_witness()
    assert all(n[16:] == e[16:] for n, e in zip(native, expected))
    return native


def windows_scalar_replay(source_path, zig_path):
    """Compile the unchanged scalar functions; bind expf/log to the Windows UCRT."""
    import ctypes
    header = r"""
using uint16_t = unsigned short;
namespace std {
    template<class T> T max(T a,T b) { return a>b?a:b; }
    template<class T> T min(T a,T b) { return a<b?a:b; }
}
using EF = float(*)(float);
using LG = double(*)(double);
static EF expf;
static LG log;
static void* cp(void* d,const void* s,unsigned long long n) {
    for(unsigned long long j=0;j<n;++j) static_cast<unsigned char*>(d)[j]=static_cast<const unsigned char*>(s)[j];
    return d;
}
namespace std {
    static void* set_bytes(void* d,int v,unsigned long long n) {
        for(unsigned long long j=0;j<n;++j) static_cast<unsigned char*>(d)[j]=static_cast<unsigned char>(v);
        return d;
    }
}
#define memcpy cp
#define memset set_bytes
extern "C" { int _fltused=0; }
"""
    entry = r'''
extern "C" __declspec(dllexport) void encode(float* x,uint16_t* row,EF e,LG l) {
    expf=e; log=l; log_softmax(7,x,row,0);
}
'''
    with tempfile.TemporaryDirectory() as temp:
        wd = Path(temp)
        (wd / "row.cpp").write_text(header + upstream_core(source_path) + entry, encoding="utf-8")
        subprocess.run([str(zig_path), "clang", "-target", "x86_64-pc-windows-msvc", "-nostdinc",
                        "-ffreestanding", "-fno-exceptions", "-fno-rtti", "-O1", "-c", "row.cpp",
                        "-o", "row.obj"], cwd=wd, check=True)
        subprocess.run([str(zig_path), "lld-link", "/dll", "/noentry", "/nodefaultlib",
                        "/export:encode", "/out:row.dll", "row.obj"], cwd=wd, check=True)
        ucrt = ctypes.CDLL("ucrtbase")
        dll = ctypes.CDLL(str(wd / "row.dll"))
        dll.encode.argtypes = (ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_ushort),
                               ctypes.c_void_p, ctypes.c_void_p)
        dll.encode.restype = None
        results = []
        for i in range(5):
            values = [x / 8192 for x in (61439.5 - 1 / 256, 57344, 60416, 61184, 61424, 0, 65535)]
            values[0], values[i] = values[i], values[0]
            out = (ctypes.c_ushort * 12)()
            dll.encode((ctypes.c_float * 7)(*values), out, ucrt.expf, ucrt.log)
            results.append(bytes(out)[:22].hex())
        from _ctypes import FreeLibrary
        FreeLibrary(dll._handle)
    expected, _ = seven_token_witness()
    assert results == expected
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help="Exact b13032 tools/perplexity/perplexity.cpp")
    parser.add_argument("--compiler", nargs="+", default=["g++"], help="C++ compiler command")
    parser.add_argument("--windows-zig", type=Path, help="Compile a scalar DLL with Zig/Clang and bind Windows UCRT")
    args = parser.parse_args()
    print("Checked exact fixed-budget probabilities:", test_orders())
    print("Admissible unequal-price schedules checked:", test_hidden_witness())
    print("General price menus, all rounding branches checked:", test_arbitrary_prices())
    check_writer()
    rows, cases = seven_token_witness()
    print("Legal native document/depth scenarios:", cases)
    print("Seven-token source-math replayed rows (header + 7 words, hex):", *rows, sep="\n")
    if args.source:
        native = (windows_scalar_replay(args.source, args.windows_zig) if args.windows_zig
                  else native_replay(args.source, args.compiler))
        print("Direct upstream C++ rows (hex):", *native, sep="\n")
