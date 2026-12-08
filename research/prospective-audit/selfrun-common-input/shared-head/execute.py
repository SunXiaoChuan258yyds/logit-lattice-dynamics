"""Execute the saved shared heads during a fresh GGUF forward, before loading any outcomes."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
from head import SharedHead
from native_state import RAW, digest_file, perform, read


def execute():
    heads = {}
    targets = read(RAW / "fit.json")["heads"]
    for name, meta in targets.items():
        path = RAW / (name + ".npz")
        assert digest_file(path) == meta["parameters_file_sha256"]
        for dtype in (np.float64, np.float32):
            heads[name + "-" + np.dtype(dtype).name] = SharedHead.load(path, dtype)
    outputs = {key: [] for key in heads}

    def consume(hidden, native):
        for h, z in zip(hidden, native, strict=True):
            for key, head in heads.items():
                outputs[key].append(head(h, z))

    perform(consume)
    for key, values in outputs.items():
        np.save(RAW / (key + ".npy"), np.stack(values), allow_pickle=False)


if __name__ == "__main__":
    execute()
