"""Boost the selected gate without changing the relaxed or discrete function."""
import numpy as np


def boost_selected_pair(probabilities, fraction=0.5):
    """Redistribute equal amounts within complement pairs; last axis has 16 gates."""
    p = np.asarray(probabilities, dtype=np.float64)
    if p.shape[-1] != 16 or not 0 < fraction < 1:
        raise ValueError("Expected 16 probabilities and fraction strictly between 0 and 1")
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(-1), 1, rtol=0, atol=1e-12):
        raise ValueError("Expected finite nonnegative normalised probabilities")
    shape = p.shape
    p = p.reshape(-1, 16)
    best = p.argmax(-1)
    best_pair = np.minimum(best, 15-best)
    # Codes 0..7 represent the eight pairs; each complement is 15-code.
    donations = fraction*np.minimum(p[:, :8], p[:, 8:][:, ::-1])
    rows = np.arange(len(p))
    donations[rows, best_pair] = 0
    result = p.copy()
    result[:, :8] -= donations
    result[:, 8:] -= donations[:, ::-1]
    received = donations.sum(-1)
    result[rows, best] += received
    result[rows, 15-best] += received
    if not np.array_equal(result.argmax(-1), best):
        raise AssertionError("Unexpected hard gate change")
    return result.reshape(shape)
