"""Verify the pinned UCRT log tables and an all-input error bound on [0.9, 2**25].

Use --capture on the measured Windows machine. Default verification is portable.
The PE hash binds the already audited instructions described in UCRT-LOG.md.
"""
import argparse
import ctypes
from decimal import Decimal, localcontext
from fractions import Fraction as F
import hashlib
import json
import os
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
DLL_SHA = "dedb7611e1abc1ff3852dcac3d4c93a048d729e25b061973b9969f22698f14ca"
CODE = ((0xa8c60, 0xa8c77, "58fad4d3de4f9dc68d9c3bf700b2cd4309a6c2f711f3aac1f01b4f3f64662698"),
        (0xa8f20, 0xa90ce, "5a109ab406a7e3e9d20065c7426fa0ec51b51e0a08ccf021f976dc8b98b14ee9"))
TABLES = {"reciprocal":0x10a650, "log_hi":0x109420, "log_lo":0x109c30}
CONSTANTS = {"near_c0":0x1075a0, "near_c1":0x1075b0, "near_c2":0x1075c0,"near_c3":0x1075d0,
             "ln2_hi":0x1075e0, "ln2_lo":0x1075f0, "c2":0x107510, "c3":0x107520,
             "c4":0x107530, "c5":0x107540, "c6":0x107550}
U = F(1, 2**53)


def capture():
    path = Path(os.environ["SystemRoot"])/"System32/ucrtbase.dll"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DLL_SHA
    crt = ctypes.CDLL(str(path))
    crt.fegetround.argtypes = []
    crt.fegetround.restype = ctypes.c_int
    rounding = crt.fegetround()
    assert rounding == 0, "UCRT logarithm audit requires round-to-nearest"
    base = crt._handle
    assert ctypes.cast(crt.log, ctypes.c_void_p).value-base == 0xa8c60
    mem = lambda r, n: ctypes.string_at(base+r, n)
    dispatch = struct.unpack("<i",mem(0x139e60,4))[0]
    assert dispatch != 0
    for begin,end,sha in CODE:
        assert hashlib.sha256(mem(begin,end-begin)).hexdigest() == sha
    number = lambda r: struct.unpack("<d",mem(r,8))[0].hex()
    return {"dll_sha256":DLL_SHA, "code_sha256":[k[2] for k in CODE], "fegetround":rounding, "dispatch":dispatch,
            "tables":{k:[number(r+8*j) for j in range(257)] for k,r in TABLES.items()},
            "constants":{k:number(r) for k,r in CONSTANTS.items()}}


def upper_argument_error(v, error):
    # v is an absolute bound on the exact arithmetic node; error bounds input propagation.
    return error + (v+error)*U + F(1,2**1074)


class Term:
    """Bound exact magnitude and absolute evaluation error at a scalar arithmetic node."""
    def __init__(self, size, error=0):
        self.size, self.error = F(size), F(error)

    def __add__(self, other):
        mag = self.size + other.size
        return Term(mag, upper_argument_error(mag, self.error+other.error))

    def __mul__(self, other):
        mag = self.size * other.size
        prop = self.size*other.error + other.size*self.error + self.error*other.error
        return Term(mag, upper_argument_error(mag,prop))


def bound_steps():
    # Separate rounding on a product and sum is an upper bound also for a single FMA.
    # The operands in subtractions are bounded here by the sum of absolute values.
    r = Term(F(1,512), 4*U/512)
    r2 = r*r
    h1 = Term(F(1,2),U) + r*Term(F(1,3),U)
    h2 = Term(F(1,4),U) + r*(Term(F(1,5),U)+r*Term(F(1,6),U))
    poly = r + h1*r2 + h2*(r2*r2)
    e = Term(25)
    far = (Term(1) + e*Term(1)) + (Term(F(1,10**6)) + (e*Term(F(1,10**6)) + poly))
    # d=x-1 is exact; q=d/(2+d) has magnitude <=1/31.
    # The addition in the denominator and the division each give <=u relative error.
    d = Term(F(1,16))
    q = Term(F(1,31), 4*U/31)
    v = q+q
    v2 = v*v
    v3 = v2*v
    v7 = (v3*v3)*v
    small = (Term(F(1,12)+F(1,10**10)) + Term(F(13,1000))*v2)*v3
    tail = (Term(F(3,1000)) + Term(F(5,10000))*v2)*v7
    near = d + ((small + tail) + d*q)
    assert far.error < F(1,2**35) and near.error < F(1,2**35)
    return far.error,near.error


def assess(record):
    assert record["dll_sha256"] == DLL_SHA and record["code_sha256"] == [k[2] for k in CODE]
    assert record["fegetround"] == 0 and record["dispatch"] != 0
    tab = {k:[F(float.fromhex(q)) for q in v] for k,v in record["tables"].items()}
    c = {k:F(float.fromhex(q)) for k,q in record["constants"].items()}
    assert abs(c["ln2_hi"]) < 1 and abs(c["ln2_lo"]) < F(1,10**6)
    assert all(len(v) == 257 for v in tab.values())
    with localcontext() as context:
        context.prec = 85
        def ln_ok(value, guess):
            ref = (Decimal(value.numerator)/Decimal(value.denominator)).ln()
            return max(abs(F(ref.next_minus())-guess),abs(F(ref.next_plus())-guess)) < F(1,2**52)
        assert ln_ok(F(2),c["ln2_hi"]+c["ln2_lo"])
        for j in range(257):
            t = F(256+j,256)
            assert abs(tab["reciprocal"][j]-2/t) <= F(1,2**52)
            assert ln_ok(t, tab["log_hi"][j]+tab["log_lo"][j])
        assert max(abs(v) for v in tab["log_hi"]) < 1 and max(abs(v) for v in tab["log_lo"]) < F(1,10**6)
    for j in range(2,7):
        assert abs(c["c"+str(j)]-F(1,j)) < U
    assert abs(c["near_c0"]-F(1,12)) < F(1,10**10)
    assert abs(c["near_c1"]) < F(13,1000) and abs(c["near_c2"]) < F(3,1000) and abs(c["near_c3"]) < F(5,10000)
    # Both source paths before adding exponent terms have operands below 3.
    # See the operation-by-operation proof, which keeps polynomial intermediates below one.
    ff, nf = bound_steps()
    r=F(1,512)
    taylor = r**7/(7*(1-r))
    general = taylor + 26*F(1,2**52) + ff
    v=F(2,31)
    near = (v**3/F(10**10) + v**5/(80*(1-v*v/4)) + F(13,1000)*v**5
            + F(3,1000)*v**7 + F(5,10000)*v**9 + nf)
    assert general < F(1,10**7) and near < F(1,10**7)
    return float(general),float(near)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", action="store_true")
    args = p.parse_args()
    file=HERE/"ucrt-log-tables.json"
    if args.capture:
        data=capture()
        assess(data)
        file.write_bytes((json.dumps(data,indent=2,sort_keys=True)+"\n").encode("ascii"))
    print("Upper absolute log errors, general and near-one branches", assess(json.loads(file.read_bytes())))
