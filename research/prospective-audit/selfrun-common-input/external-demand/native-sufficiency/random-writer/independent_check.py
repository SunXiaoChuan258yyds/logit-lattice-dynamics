"""Independent arithmetic for the private-writer separation, standard library only."""
import argparse
import ctypes
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
import hashlib
import json
import math
import os
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
N, V = 147838, 248320


def dec(x):
    x = F(x)
    return D(x.numerator) / D(x.denominator)


def bounds(certificate):
    g = lambda k: F(k, 2**53-k)
    m = F(101, 100)
    tiny = V * F(1, 2**150)
    relative = F(84, 2**24)
    row_error = m * (2*F(1, 2**18) + relative) + tiny
    sum_abs = m * (84 + relative) + tiny
    assert sum_abs < 85
    bias = 2*(row_error + 85*g(V) + 85*(1+g(V))*g(N+2))
    assert abs(dec(bias)-D(certificate["two_action_machine_bias"])) < D("1e-65")
    out = {}
    for q in (310400, 496640):
        cap = 101*q//100 + V
        rank_bits = (math.comb(V+cap, V)-1).bit_length()
        sigma = (dec(F(71**2*V, 4*q*q*N))).sqrt()
        cantelli = dec(bias) + sigma/2
        hoeffding = dec(bias) + sigma/D(1).exp().sqrt()
        row = certificate["rates"][str(q)]
        assert (row["largest_sum"],row["rank_bits"],row["bits_per_row_with_mass64"]) == (cap,rank_bits,rank_bits+64)
        assert abs(cantelli-D(row["cantelli_expected_regret"])) < D("1e-65")
        assert abs(hoeffding-D(row["hoeffding_expected_regret"])) < D("1e-65")
        joint = (dec(bias) + (dec(bias)**2 + sigma**2).sqrt()) / 2
        assert joint < cantelli
        out[q] = dict(cap=cap, bits=rank_bits+64, sigma=str(sigma), cantelli=str(cantelli),
                      maximized_joint_bound=str(joint))
    return str(dec(bias)), out


def packing_rate():
    # Robbins bounds for V!, with the small denominator factorials exact.
    m = 2048
    k, s = divmod(V, m)
    den = s*D(math.factorial(k+1)).ln() + (m-s)*D(math.factorial(k)).ln()
    v = D(V)
    floor_term = (v+D(".5"))*v.ln()-v-den
    pi_lo = D("3.141592653589793238462643383279")
    pi_hi = pi_lo + D("1e-30")
    lo = (floor_term+(2*pi_lo).ln()/2+1/(12*v+1))/D(2).ln()-D("1e-45")
    hi = (floor_term+(2*pi_hi).ln()/2+1/(12*v))/D(2).ln()+D("1e-45")
    assert int(lo) == int(hi) == 2721722
    rho = D(".1")
    cost = (-rho*rho.ln()-(1-rho)*(1-rho).ln()+rho*D(m-1).ln()) / D(2).ln()
    return D(int(lo))/V-cost


def check_ucrt(cert):
    path = Path(os.environ["SystemRoot"])/"System32/ucrtbase.dll"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == cert["ucrt_sha256"]
    dll = ctypes.CDLL(str(path))
    dll.expf.argtypes = [ctypes.c_float]
    dll.expf.restype = ctypes.c_float
    dll.log.argtypes = [ctypes.c_double]
    dll.log.restype = ctypes.c_double
    assert dll.fegetround() == 0 and dll._controlfp(0,0) == 0x8001f
    fl = lambda x: ctypes.c_float(x).value
    levels = [fl(i/2047) for i in range(2048)]
    counts = [V//2048 + (j < V%2048) for j in range(2048)]
    source_weights = [F(dll.expf(fl(x-1.))) for x in levels]
    assert all(w*2**25 == int(w*2**25) for w in source_weights)
    part = sum(n*w for n,w in zip(counts,source_weights))
    assert part*2**25 < 2**53
    lo, scale = fl(-1.-fl(dll.log(float(part)))), fl(1/65535)
    words = [int(fl(fl(fl(1/scale)*x) + 12582912.)-12582912.) for x in levels]
    decoded = [fl(lo+fl(scale*k)) for k in words]
    masses = [F(dll.expf(x)) for x in decoded]
    m = sum(n*p for n,p in zip(counts,masses))
    assert -16 < min(decoded) <= max(decoded) <= 0 and F(1,2**24) <= min(masses) <= max(masses) <= 1
    assert m <= F(101,100) and (m*2**47).denominator == 1
    assert (float(min(masses)),float(max(masses))) == (cert["one_bit_type_class"]["p_min"],cert["one_bit_type_class"]["p_max"])
    assert len(set(words)) == 2048 and all(a < b for a,b in zip(masses,masses[1:]))
    grid = 2**14
    tmin = 96*min(masses)/(min(masses)+max(masses))
    assert tmin-F(1,2*grid)>25 and 96-tmin+F(1,2*grid)<71
    max_exp = 0.
    for j in range(25*grid,71*grid+1):
        w = dll.expf(-j/grid)
        assert w > 0
        max_exp = max(max_exp,w)
    assert dll.expf(0.) == 1.
    # Below 2^17, each binary64 addition errs by at most half an ulp (2^-37).
    upper = V//2*(1+F(max_exp))+V*F(1,2**37)
    assert upper < 2**17
    as_bits = lambda x: struct.unpack("<Q",struct.pack("<d",x))[0]
    as_float = lambda x: struct.unpack("<d",struct.pack("<Q",x))[0]
    first,last = as_bits(V/2),as_bits(math.nextafter(float(upper),math.inf))
    normalizers = {fl(dll.log(as_float(i))) for i in range(first,last+1)}
    assert normalizers == {11.729326248168945}
    g = lambda n: F(n,2**53-n)
    er = m*(F(1,2**19)+F(1,2**18)+F(72,2**24)+73*g(V)+73*(1+g(V))*g(N+2))
    gap = F(96*V,80)*min(b-a for a,b in zip(masses,masses[1:]))-m/(2*grid)-2*er
    assert gap/2 > F(1,10000)
    onebit = 2*dec(er) + dec(12*(max(masses)-min(masses)))*dec(F(V,N)).sqrt()
    assert onebit < D("0.000082706")
    return dict(decoded=[min(decoded),max(decoded)], mass=f"{m.numerator}/{m.denominator}",
                partition_upper=float(upper), exp_inputs=46*grid+1, log_inputs=last-first+1,
                common_C=next(iter(normalizers)), deterministic_wrong_world=float(gap/2),
                onebit_cantelli=str(onebit))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ucrt",action="store_true",help="repeat the finite Windows binary32 domain and normalizer audit")
    a=p.parse_args()
    with localcontext() as c:
        c.prec=80
        cert=json.loads((HERE/"certificate.json").read_bytes())
        bias, rates = bounds(cert)
        rate = packing_rate()
        assert rate > D("9.3916177156")
        out=dict(bias=bias,random_writers=rates,packing_rate=str(rate))
        if a.ucrt:
            out["finite_windows_contract"]=check_ucrt(cert)
        print(json.dumps(out,indent=2))
