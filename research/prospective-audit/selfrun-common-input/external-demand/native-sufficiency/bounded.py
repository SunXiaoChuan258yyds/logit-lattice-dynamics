"""Hamming packing with bounded log ratios for the real truncated native score."""
from decimal import Decimal as D, localcontext
import json
import sys
import numpy as np
from count import V, N, count_sequences
from native_oracle import HERE, SOURCE, ZIG, subset
from check_cpp_writer import compiled_writer


def bound(rho, levels, width, spacing, floor_log):
    # The 1e-60 allowances dominate 85-digit rounding in the entropy calculation.
    log2 = lambda x: x.ln() / D(2).ln()
    volume = -rho*log2(rho) - (1-rho)*log2(1-rho) + rho*log2(D(levels-1)) + D("1e-60")
    rate = D(floor_log)/V - volume - D("1e-60")
    margin = (width*rho*V*spacing/4).next_minus()
    assert margin > D("0.0001") and rate > 8 + D(64)/V
    return dict(hamming_fraction=str(rho), real_native_mean_regret_lower=str(margin),
                ball_upper_bits_per_coordinate=str(volume), bits_per_coordinate_lower=str(rate),
                row_bits_lower=int(rate*V), joint_archive_bits_lower=int(rate*V*N))


def run():
    levels = 2048
    counts = np.full(levels, V//levels, dtype=int)
    counts[:V%levels] += 1
    z = np.repeat(np.arange(levels, dtype="<f4")/np.float32(levels-1), counts)
    with compiled_writer(SOURCE,ZIG) as (write,_):
        words = write(z)
    _, lp, active = subset(words,V)
    starts = np.r_[0,np.cumsum(counts)[:-1]]
    assert len(active) == V and np.all(np.diff(lp[starts]) > 0)
    count = count_sequences(counts)
    floor_log = (count-1).bit_length()-1
    with localcontext() as c:
        c.prec = 85
        exps = [D.from_float(float(x)).exp() for x in lp[starts]]
        spacing = min((v.next_minus()-u.next_plus()).next_minus() for u,v in zip(exps,exps[1:]))
        deterministic = bound(D(1)/10,levels,16,spacing,floor_log)
        lottery = bound(D(1)/5,levels,16,spacing,floor_log)
        assert D(lottery["real_native_mean_regret_lower"])/2 > D("0.0001")
    report = dict(vocab=V,levels=levels,contrast_oscillation=16,decoded_exp_level_spacing_lower=str(spacing),
                  label_type_class_floor_log2=floor_log,candidate_raw_logit_oscillation_upper=17.01,
                  cached_min=float(lp.min()),cached_max=float(lp.max()),
                  deterministic=deterministic,randomized_reader=lottery)
    print(json.dumps(report,indent=2))
    if "--save" in sys.argv:
        (HERE/"bounded-packing.json").write_bytes((json.dumps(report,indent=2,sort_keys=True)+"\n").encode())


if __name__ == "__main__":
    run()
