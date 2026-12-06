"""Outward allowances for native binary32 logits in the adaptive-head experiment."""
from decimal import Decimal, localcontext
from functools import lru_cache
import numpy as np

U = 2.0**-53


@lru_cache(maxsize=1)
def exp_table():
    # Decimal exp is correctly rounded; 60 decimal digits before conversion to binary64.
    with localcontext() as ctx:
        ctx.prec = 60
        return np.array([float((-Decimal(j)/16).exp()) for j in range(8193)])


def enclose(z, *, observed_logp=None, grid_p=None):
    z = np.asarray(z)
    if z.dtype != np.float32 or z.ndim != 1 or not 0 < len(z) <= 1_000_000:
        raise ValueError("Certificate expects a finite native binary32 row")
    z = z.astype('f8')
    x = z.max()-z
    if not np.isfinite(x).all() or x.max() > 512:
        raise ValueError("Certified range is 512 logits")
    j = (16*x).astype(np.int64)
    f = x-j/16
    a = np.ones(len(z))
    for k in range(8,0,-1):
        a = 1-f*a/k
    terms = exp_table()[j]*a
    s = terms.sum()
    # All summands are positive; gamma_(V-1) bounds any binary summation tree.
    eta = 2e-13 + 2*len(z)*U
    result = {}
    if grid_p is not None:
        p = terms/s
        # TV(grid, native) via a correctly bounded sum of positive absolute errors.
        l1 = np.abs(np.asarray(grid_p)-p).sum()
        result['tv'] = float(0.5*l1*(1+3*len(z)*U) + 2*eta + 5e-15)
    if observed_logp is not None:
        with localcontext() as ctx:
            ctx.prec = 60
            log_s = float(Decimal.from_float(float(s)).ln())
        approximate = -x-log_s
        result['log_error'] = float(np.abs(np.asarray(observed_logp)-approximate).max() + 2*eta + 5e-13)
    return result

