"""Compute the derived, directed four-answer KL from published log likelihoods."""
import numpy as np


def directed_kl(scores):
    logp = scores - np.logaddexp.reduce(scores, axis=2, keepdims=True)
    p = np.exp(logp)
    loss = np.sum(p * logp, axis=2)[:, :, None] - np.einsum("itk,iak->ita", p, logp)
    # All diagonal values equal zero mathematically and enter no teacher/menu decision.
    i = np.arange(loss.shape[1])
    loss[:, i, i] = 0
    return loss
