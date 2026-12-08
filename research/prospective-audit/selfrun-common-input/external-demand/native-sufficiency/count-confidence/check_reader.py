"""Focused boundary fixtures for interval arithmetic and the live input allowlist."""
from decimal import Decimal,localcontext
from fractions import Fraction as F
from pathlib import Path

from certificate import GAMMA,interval,log_upper,squared_norm,sqrt_upper
from reader import AuditedInputs,CROSS,FLASH,FLASH_RAW,RAW
from wire import np


def main():
    for a in ([0,1,-1],[-(1<<58)+69,(1<<59)-7,0,52],[-(1<<87),1<<60,13]):
        x=np.array(a,dtype="i8" if max(map(abs,a))<2**62 else object)
        assert squared_norm(x)==sum(k*k for k in a)
    for m in (1,14,28):
        bound=log_upper(40*m)
        with localcontext() as ctx:
            ctx.prec=90
            assert Decimal(bound.numerator)/Decimal(bound.denominator)>=Decimal(40*m).ln()
    for x in (F(0),F(1,3),F(51,7),F(1,10**50)):
        s=sqrt_upper(x)
        assert s*s>=x and (s==0 or (s-F(1,10**18))**2<=x)
    # At a deterministic tie both choices fall below gamma. At equality, a gamma difference need not be < gamma.
    tie=interval(F(0),F(0),F(0),1,1)
    assert tie["strict_winner"] is None and tie["gamma_eligible"]==["A","B"] and tie["gamma_choice"]=="A"
    assert interval(GAMMA,F(0),F(0),1,1)["gamma_eligible"]==["B"]
    paths=[CROSS/"scores/target.json",RAW/"packets/147/659.raw",FLASH/"scorer-transfer/scores.json",
           FLASH/"count-transfer/results.json",FLASH_RAW/"rows/teacher/wiki2_r0-243.bin"]
    audit=AuditedInputs()
    for p in paths:
        try:
            p.read_bytes()
        except PermissionError:
            continue
        raise AssertionError("Unexpected access to teacher or scoring receipt")
    assert not audit.seen
    print("Wide integer coefficients, outward radii, strict boundary decisions and five forbidden inputs checked.")


if __name__=="__main__":
    main()

