import numpy as np
from typing import Optional, Tuple, Dict
from nano_llm.layers import RMSNorm, SwiGLU, apply_rotary_emb

class CausalSelfAttention:
    """Multi-Head Causal Self-Attention with KV-Cache support."""
    def __init__(self, dim: int, n_heads: int):
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.wq = np.random.randn(dim, dim).astype(np.float32) * 0.02
        self.wk = np.random.randn(dim, dim).astype(np.float32) * 0.02
        self.wv = np.random.randn(dim, dim).astype(np.float32) * 0.02
        self.wo = np.random.randn(dim, dim).astype(np.float32) * 0.02

    def __call__(self, x: np.ndarray, kv_cache: Optional[Dict[str, np.ndarray]] = None) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
        B, S, D = x.shape
        q = x @ self.wq
        k = x @ self.wk
        v = x @ self.wv

        q, k = apply_rotary_emb(q, k, S, D)

        if kv_cache is not None:
            if "k" in kv_cache and kv_cache["k"] is not None:
                k = np.concatenate([kv_cache["k"], k], axis=1)
                v = np.concatenate([kv_cache["v"], v], axis=1)
            kv_cache["k"] = k
            kv_cache["v"] = v

        total_s = k.shape[1]
        scale = 1.0 / np.sqrt(self.head_dim)
        scores = (q @ k.transpose(0, 2, 1)) * scale

        # Causal mask for autoregressive generation
        mask = np.triu(np.ones((S, total_s)), k=total_s - S + 1).astype(bool)
        scores[:, mask] = -1e9

        # Softmax
        exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        attn = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        out = (attn @ v) @ self.wo
        return out, kv_cache

class TransformerBlock:
    def __init__(self, dim: int, n_heads: int, hidden_dim: int):
        self.attn = CausalSelfAttention(dim, n_heads)
        self.ffn = SwiGLU(dim, hidden_dim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def __call__(self, x: np.ndarray, kv_cache: Optional[Dict] = None):
        h, kv_cache = self.attn(self.norm1(x), kv_cache)
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x, kv_cache

class NanoTransformerLM:
    """Full Decoder-Only Language Model."""
    def __init__(self, vocab_size: int = 512, dim: int = 128, n_layers: int = 4, n_heads: int = 4):
        self.vocab_size = vocab_size
        self.dim = dim
        self.embed = np.random.randn(vocab_size, dim).astype(np.float32) * 0.02
        hidden_dim = int(2 * (4 * dim) / 3)
        self.layers = [TransformerBlock(dim, n_heads, hidden_dim) for _ in range(n_layers)]
        self.norm = RMSNorm(dim)
        self.lm_head = np.random.randn(dim, vocab_size).astype(np.float32) * 0.02

    def forward(self, input_ids: np.ndarray, kv_caches: Optional[list] = None):
        x = self.embed[input_ids]
        if kv_caches is None:
            kv_caches = [None] * len(self.layers)
        new_caches = []
        for block, cache in zip(self.layers, kv_caches):
            x, new_cache = block(x, cache)
            new_caches.append(new_cache)
        x = self.norm(x)
        logits = x @ self.lm_head
        return logits, new_caches
