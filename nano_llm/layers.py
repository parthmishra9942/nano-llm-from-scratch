import numpy as np
from typing import Tuple, Optional

class RMSNorm:
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""
    def __init__(self, dim: int, eps: float = 1e-6):
        self.eps = eps
        self.weight = np.ones(dim, dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        variance = np.mean(x ** 2, axis=-1, keepdims=True)
        return x * (1.0 / np.sqrt(variance + self.eps)) * self.weight

class SwiGLU:
    """Swish Gated Linear Unit Activation (Shazeer, 2020)."""
    def __init__(self, dim: int, hidden_dim: int):
        self.w1 = np.random.randn(dim, hidden_dim).astype(np.float32) * 0.02
        self.w2 = np.random.randn(hidden_dim, dim).astype(np.float32) * 0.02
        self.w3 = np.random.randn(dim, hidden_dim).astype(np.float32) * 0.02

    def __call__(self, x: np.ndarray) -> np.ndarray:
        # swish(x * W1) * (x * W3) * W2
        gate = x @ self.w1
        swish = gate / (1.0 + np.exp(-gate))
        return (swish * (x @ self.w3)) @ self.w2

def apply_rotary_emb(xq: np.ndarray, xk: np.ndarray, seq_len: int, dim: int) -> Tuple[np.ndarray, np.ndarray]:
    """Rotary Position Embeddings (Su et al., 2021) for length generalization."""
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    t = np.arange(seq_len, dtype=np.float32)
    freqs = np.outer(t, inv_freq)
    emb = np.repeat(freqs, 2, axis=-1)
    cos = np.cos(emb)[np.newaxis, :, :]
    sin = np.sin(emb)[np.newaxis, :, :]

    def rotate_half(x):
        x1 = x[..., :dim//2]
        x2 = x[..., dim//2:]
        return np.concatenate((-x2, x1), axis=-1)

    xq_out = (xq * cos) + (rotate_half(xq) * sin)
    xk_out = (xk * cos) + (rotate_half(xk) * sin)
    return xq_out, xk_out
