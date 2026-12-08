"""An untied, bias-free residual output head, shared across all contexts."""
import numpy as np


class SharedHead:
    def __init__(self, basis, decoder):
        if basis.ndim != 2 or decoder.ndim != 2 or basis.shape[1] != decoder.shape[0]:
            raise ValueError("Incompatible linear factors")
        if basis.dtype != decoder.dtype or basis.dtype not in (np.float32, np.float64):
            raise ValueError("Expected shared floating-point arithmetic")
        self.basis = basis
        self.decoder = decoder

    def __call__(self, hidden, original_logits):
        dtype = self.basis.dtype
        # One vector at a time makes the inference algorithm independent of batching.
        code = np.asarray(hidden, dtype=dtype) @ self.basis
        delta = code @ self.decoder
        return (np.asarray(original_logits, dtype=dtype) + delta).astype("<f4")

    @classmethod
    def load(cls, path, dtype):
        with np.load(path, allow_pickle=False) as saved:
            return cls(saved["basis"].astype(dtype), saved["decoder"].astype(dtype))
