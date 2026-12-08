"""Exact rank certificate for pre-round linear changes achieving either specified old target."""
from fractions import Fraction as F
import json
import sys
import numpy as np
from native_state import HERE, RAW, WEIGHT, WORK, read
sys.path.insert(0, str(HERE.parent / "heldout-layout/real-menu-witness"))
from reconstruct import alternative, corpus


def inverse(matrix):
    n = len(matrix)
    rows = [row + [F(int(i == j)) for j in range(n)] for i, row in enumerate(matrix)]
    for i in range(n):
        k = next(k for k in range(i,n) if rows[k][i] != 0)
        rows[i], rows[k] = rows[k], rows[i]
        rows[i] = [x/rows[i][i] for x in rows[i]]
        for j in range(n):
            if j != i:
                factor = rows[j][i]
                rows[j] = [a-factor*b for a,b in zip(rows[j],rows[i])]
    return [row[n:] for row in rows]


def prove():
    native = np.load(RAW / "native-logits.npy", allow_pickle=False)[12:]
    recipe = read(HERE.parent / "heldout-layout/real-menu-witness/recipes.json")
    mats, paid = corpus(recipe, WORK)
    head = read(RAW / "state-receipt.json")["head"]
    assert head["dtype"] == "bf16_le"
    original = np.memmap(WEIGHT, mode="r", dtype="<u2", offset=head["offset"], shape=tuple(head["shape"]))
    squares = 0.0
    for i in range(0, original.shape[0], 1024):
        block = (original[i:i+1024].astype("<u4") << 16).view("<f4").astype(float)
        squares += float(np.square(block).sum())
    norm_original = squares**0.5
    fit = read(RAW / "fit.json")["heads"]
    out = {}
    for w in recipe["worlds"]:
        target = np.frombuffer(b"".join(alternative(w, recipe["worlds"], mats, paid)), "<f4").reshape(native.shape)
        residual = target.astype(float) - native
        columns = []
        # Select a well conditioned square submatrix; all subsequent arithmetic is exact.
        rr = residual.copy()
        for _ in range(12):
            j = int(np.argmax(np.sum(rr**2,axis=0)))
            columns.append(j)
            a = rr[:,j].copy()
            rr -= np.outer(a, a@rr/(a@a))
        matrix = [[F(float(target[i,j]))-F(float(native[i,j])) for j in columns] for i in range(12)]
        inv = inverse(matrix)
        norm = max(sum(map(abs,row)) for row in inv)
        # Every selected FP32 target has magnitude strictly below 128; round-to-nearest
        # with this output changes its real pre-round value by at most 2^-18, including zero.
        assert np.max(np.abs(target[:,columns])) < 128
        bound = norm*12*F(1,2**18)
        assert bound < 1
        out[w] = dict(native_head_frobenius=norm_original, adapter_relative_frobenius=fit[w]["frobenius"]/norm_original,
                      token_ids=columns,rank=12,norm_infinity_inverse_fraction=str(norm),
                      rounding_bound_per_entry="1/262144",perturbation_product_upper_fraction=str(bound),
                      perturbation_product_upper_decimal=float(np.nextafter(float(bound),np.inf)))
    (RAW/"rank-check.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print({w:obj["perturbation_product_upper_decimal"] for w,obj in out.items()})


if __name__=="__main__":
    prove()
