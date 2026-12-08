"""Execute the finite-catalogue lower-bound construction with the archived native kernels."""
import argparse
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "dyadic"))
from audit import H, LEVEL, SOURCE, UNIT, V, ZIG, compiled_oracle, compiled_writer, np, sha


def exercise():
    rows, blocks, signs = 2, 3, 5
    x = np.array([[0, 1, 1, 0, 1], [1, 0, 0, 1, 0], [0, 0, 1, 1, 0]])
    switched = np.array([[1, 1, 1, 1, 1], [0, 0, 1, 0, 0], [1, 1, 0, 1, 0]])
    y = x ^ switched
    inner = np.sum(1 - 2 * switched, axis=1).tolist()
    repeat, remainder = divmod(rows * H, blocks * signs)
    files = {}
    with compiled_writer(SOURCE, ZIG) as (writer, metadata), compiled_oracle() as scorer:
        for j in product((-1, 1), repeat=blocks):
            key = ",".join(map(str, j))
            losses, bindings = [], []
            for i in range(rows):
                slot = np.arange(H)
                idx = (i * H + slot) // repeat
                active = idx < blocks * signs
                group, coord = np.divmod(np.minimum(idx, blocks * signs - 1), signs)
                teacher = np.full(V, -128.0, dtype="<f4")
                teacher[2 * slot + np.where(active, x[group, coord], 0)] = 0
                low = y[group, coord] ^ (np.array(j)[group] == 1)
                candidate = np.zeros(V, dtype="<f4")
                candidate[2 * slot + np.where(active, low, 1)] = -LEVEL
                native = writer(teacher)
                observed = Fraction(scorer.score(candidate, native, 0)["kld"])
                assert observed == UNIT * int(np.count_nonzero(active & (x[group, coord] == low)))
                losses.append(observed)
                bindings.append({"native_row": sha(native), "candidate": sha(candidate)})
            expected = UNIT * repeat * (blocks * signs - sum(a*b for a,b in zip(j,inner))) / (2 * rows)
            assert sum(losses) / rows == expected
            files[key] = {"row_losses": list(map(str,losses)), "mean": str(expected), "bindings": bindings}
        kernel = scorer.metadata["dll_sha256"]
    verified = 0
    for size in range(1, len(files) + 1):
        for subset in combinations(files, size):
            observed = min(subset, key=lambda k: Fraction(files[k]["mean"]))
            predicted = max(subset, key=lambda k: sum(a*b for a,b in zip(map(int,k.split(",")),inner)))
            assert observed == predicted
            verified += 1
    assert remainder == 10 and verified == 255
    return {"writer": metadata["row_dll_sha256"], "scorer": kernel, "rows": rows, "blocks": blocks,
            "signs_per_block": signs, "repeat": repeat, "neutral": remainder, "block_inner_products": inner,
            "files": files, "nonempty_subsets_checked": verified}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    out = (json.dumps(exercise(), indent=2) + "\n").encode()
    receipt = HERE / "catalogue-native.json"
    if args.record and not receipt.exists():
        receipt.write_bytes(out)
    if out != receipt.read_bytes():
        raise SystemExit("Native catalogue differs from the recorded bytes")
    print("Verified eight native candidate files, 16 scored rows and all 255 nonempty subsets.")
