"""Fit two alternative untied linear head adapters to the frozen RFC state matrix."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import json
import sys
import numpy as np

from native_state import HERE, RAW, WORK, read, digest_file
WITNESS = HERE.parent / "heldout-layout/real-menu-witness"
sys.path.insert(0, str(WITNESS))
from reconstruct import alternative, corpus


def fit():
    state = read(RAW / "state-receipt.json")
    for key in ("ordinary", "ordinary_with_tensor_observer", "projected_states"):
        assert state[key]["unequal_fp32_bits"] == 0
    assert digest_file(RAW / "hidden.npy") == state["hidden_sha256"]
    hidden = np.load(RAW / "hidden.npy", allow_pickle=False)[12:].astype(np.float64)
    original = np.load(RAW / "native-logits.npy", allow_pickle=False)[12:].astype(np.float64)
    left, sigma, right = np.linalg.svd(hidden, full_matrices=False)
    assert sigma[-1] > np.finfo(float).eps * sigma[0] * max(hidden.shape)
    # The basis contains only right singular vectors of the unlabelled hidden states.
    basis = np.ascontiguousarray(right.T)
    recipes = read(WITNESS / "recipes.json")
    mats, paid = corpus(recipes, WORK)
    diag = dict(hidden_singular_values=sigma.tolist(), hidden_condition=float(sigma[0] / sigma[-1]), heads={})
    for name in recipes["worlds"]:
        target = np.frombuffer(b"".join(alternative(name, recipes["worlds"], mats, paid)), dtype="<f4").reshape(original.shape)
        diff = target.astype(float) - original
        decoder = np.ascontiguousarray((left.T @ diff) / sigma[:, None])
        output = RAW / (name + ".npz")
        np.savez(output, basis=basis, decoder=decoder)
        singular = np.linalg.svd(decoder, compute_uv=False)
        diag["heads"][name] = dict(basis_shape=list(basis.shape),decoder_shape=list(decoder.shape),
            parameters=int(basis.size + decoder.size), stored_parameter_bytes=basis.nbytes + decoder.nbytes,
            singular_values=singular.tolist(), frobenius=float(np.linalg.norm(decoder)),
            spectral=float(singular[0]), parameters_file_sha256=digest_file(output))
    (RAW / "fit.json").write_text(json.dumps(diag, sort_keys=True, indent=2) + "\n")
    print(json.dumps(diag, sort_keys=True))


if __name__ == "__main__":
    fit()
