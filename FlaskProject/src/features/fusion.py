import numpy as np


def l2_norm(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a vector safely."""
    norm = np.linalg.norm(v)
    if norm < eps:
        return v.astype(np.float32)
    return (v / norm).astype(np.float32)


def fuse(embedding: np.ndarray, lbp_vec: np.ndarray) -> np.ndarray:
    """Fuse embedding and LBP vector by normalizing each, concatenating,
    then L2-normalizing the resulting fused vector.

    Returns a float32 unit-length vector suitable for cosine similarity.
    """
    emb = l2_norm(np.asarray(embedding, dtype=np.float32))
    lbp = l2_norm(np.asarray(lbp_vec, dtype=np.float32))
    fused = np.concatenate([emb, lbp])
    return l2_norm(fused)
