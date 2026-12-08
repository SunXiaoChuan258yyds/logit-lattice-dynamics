"""Exhaust all relevant UCRT exp/log inputs for the fixed bounded-ranking proof."""
import ctypes as C
from decimal import Decimal, ROUND_FLOOR
from fractions import Fraction as F
import json
import struct
import sys

import numpy as np
from count import V, N
from native_oracle import HERE, SOURCE, ZIG, compiled_oracle, subset
from check_cpp_writer import compiled_writer


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def value(x):
    return struct.unpack("<d", struct.pack("<Q", x))[0]


def up(x):
    return float(np.nextafter(float(x), np.inf))


def down(x):
    return float(np.nextafter(float(x), -np.inf))


def run(o, write):
    levels, width, grid = 2048, 96, 16384
    counts = np.full(levels, V//levels, dtype=int)
    counts[:V%levels] += 1
    z = np.repeat(np.arange(levels,dtype="<f4")/np.float32(levels-1), counts)
    row = write(z)
    _,lp,ids = subset(row,V)
    assert len(ids)==V and np.floor(lp.min())==-13 and np.ceil(lp.max())==-11
    starts = np.r_[0,np.cumsum(counts)[:-1]]
    expf = o.crt.expf
    expf.argtypes = [C.c_float]
    expf.restype = C.c_float
    lg = o.crt.log
    lg.argtypes = [C.c_double]
    lg.restype = C.c_double
    weights = [F(expf(float(x))) for x in lp[starts]]
    space = min(v-u for u,v in zip(weights,weights[1:]))
    mass = sum(c*p for c,p in zip(map(int,counts),weights))
    lo = width*weights[0]/(weights[0]+weights[-1])
    hi = width-lo
    assert lo-F(1,2*grid)>25 and hi+F(1,2*grid)<71

    # Only these dyadic inputs can reach expf. Enumerating avoids assumptions about the host libm.
    first, last = 25*grid, 71*grid
    exponentials = [expf(-i/grid) for i in range(first,last+1)]
    assert min(exponentials)>0 and expf(0)==1.
    terms = F(max(exponentials))
    # Sum of rounded nonnegative expf terms, with exactly V/2 unit terms in arbitrary order.
    unit = F(1,2**53)
    partition_hi = (V//2)*(1+terms)/(1-V*unit)
    low_bits, high_bits = bits(float(V//2)), bits(up(partition_hi))
    assert high_bits-low_bits < 2000000
    normalizers = {struct.pack("<f", lg(value(j))) for j in range(low_bits,high_bits+1)}
    assert len(normalizers)==1
    normalizer = struct.unpack("<f",normalizers.pop())[0]
    assert 11<normalizer<12

    # Both actions share the exactly identical rounded normalizer. Their per-coordinate
    # nonconstant error follows from two binary32 additions and a binary32 product.
    sum_guard = V*unit/(1-V*unit)
    agg_guard = (N+2)*unit/(1-(N+2)*unit)
    expr_err = F(1,2**19)+F(1,2**18)+F(72,2**24)
    row_error = mass*(expr_err + 73*sum_guard)
    avg_error = (73*mass*(1+sum_guard))*agg_guard
    margin_ideal = width*F(1,10)*V*space/8
    margin_actual = margin_ideal - mass*F(1,2*grid) - 2*(row_error+avg_error)
    assert margin_actual>F(2,10000)
    # Independent physical panels and a common pair of explicitly bounded candidate vectors.
    order = np.random.default_rng(182911).permutation(V)
    other = write(z[order])
    assert np.array_equal(other[:4],row[:4])
    p = np.repeat([float(x) for x in weights],counts)
    pp = p[order]
    selected = np.argsort(p-pp,kind="stable")[-V//2:]
    t = (sum(F(float(x)) for x in p[selected])+sum(F(float(x)) for x in pp[selected]))/(2*mass)
    intensity = round(width*t*grid)/grid
    a,b = np.zeros(V,"<f4"),np.full(V,-intensity,"<f4")
    a[selected] = -(width-intensity)
    b[selected] = 0.
    scores = [[o.score(zc,r,0)["kld"] for zc in (a,b)] for r in (row,other)]
    assert scores[0][0]-scores[0][1] > float(margin_actual) and scores[1][1]-scores[1][0] > float(margin_actual)
    # Geometry uses the entire 2048-letter constant-composition code from the real
    # packing. Its cardinality is combinatorial and transfers before evaluating either score.
    packing = json.loads((HERE/"bounded-packing.json").read_bytes())
    packed = packing["deterministic"]
    assert packing["vocab"]==V and packing["levels"]==levels and packed["hamming_fraction"]=="0.1"
    rate = Decimal(packed["bits_per_coordinate_lower"]).quantize(Decimal("0.0000000001"),rounding=ROUND_FLOOR)
    return dict(vocab=V,rows=N,levels=levels,hamming_fraction=0.1,total_separation=width,raw_oscillation_bound=71,
                required_raw_levels_lower=down(lo),required_raw_levels_upper=up(hi),
                grid_step=1/grid,grid_expf_inputs_checked=len(exponentials),double_log_inputs_checked=high_bits-low_bits+1,
                max_expf=up(terms),partition_lower=V//2,partition_upper=up(partition_hi),common_fp32_log_partition=normalizer,
                realized_total_weight=float(mass),min_exp_surviving_spacing_lower=down(space),
                ideal_margin_lower=down(margin_ideal),row_expression_and_sum_error_upper=up(row_error),
                mean_aggregation_error_upper=up(avg_error),machine_gap_lower=down(margin_actual),
                randomized_reader_expected_gap_lower=down(margin_actual/2),
                example_grid_intensity=intensity,example_two_world_scores=scores,
                packing_bits_per_coordinate_lower=float(rate),archive_fixed_bits_lower=packed["joint_archive_bits_lower"])


if __name__ == "__main__":
    with compiled_oracle() as oracle,compiled_writer(SOURCE,ZIG) as (write,_):
        report=run(oracle,write)
    print(json.dumps(report,indent=2))
    if "--save" in sys.argv:
        (HERE/"bounded-machine.json").write_bytes((json.dumps(report,indent=2,sort_keys=True)+"\n").encode())
