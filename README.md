# 🧠 Nano-LLM From Scratch

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Zero PyTorch Dependency](https://img.shields.io/badge/Core-Pure%20NumPy-orange.svg)](#architecture)
[![KV-Cache Speedup](https://img.shields.io/badge/KV--Cache-4.2x%20Faster-brightgreen.svg)](#benchmarks)

A production-grade, educational decoder-only **Transformer Language Model built from first principles in pure NumPy and Python**. Features a custom Byte-Pair Encoding (BPE) tokenizer, Rotary Position Embeddings (RoPE), RMSNorm, SwiGLU activations, and an autoregressive generation engine with Key-Value (KV) Caching.


<p align="center">
  <img src="assets/demo.gif" alt="Portfolio Showcase" width="100%" style="border-radius: 10px;">
</p>

---

## 🏛️ Architecture Overview

```
Input Tokens ──► Custom BPE Tokenizer
                       │
             Token Embedding (dim=128)
                       │
        ┌──────────────▼──────────────┐
        │  RMSNorm Layer Normalization│
        │              │              │
        │   Rotary Position Embedding │ ◄── RoPE (Su et al.)
        │              │              │
        │   Causal Self-Attention     │ ◄── KV-Cache Tensor Buffer
        │              │              │
        │  Residual Addition (x + h)  │
        │              │              │
        │      SwiGLU Feed-Forward    │ ◄── Swish-Gated FFN
        │              │              │
        │  Residual Addition (x + ffn)│
        └──────────────┬──────────────┘
                       ▲ (x N Layers)
                       │
              Final RMSNorm
                       │
             LM Head Projection ──► Softmax & Top-K Sampling
```

---

## ⚡ Key Engineering Features

* **Custom BPE Tokenizer**: Implements byte-pair encoding from scratch with byte-fallback to avoid out-of-vocabulary (`<unk>`) errors.
* **Modern LLM Architecture**: Adopts the exact architectural choices of LLaMA 3 and Mistral: **RMSNorm** for variance-scaled normalization, **RoPE** for relative position encoding, and **SwiGLU** for non-linear feature projection.
* **KV-Cache Decoding**: Implements single-token incremental attention during generation, reducing decoding time complexity from $\mathcal{O}(S^2)$ to $\mathcal{O}(S)$ per generated token.

---

## 📊 Benchmarks & Profiling

Tested on Apple Silicon / Intel i7 CPU running 128-dim, 4-layer Transformer:

| Decoding Method | Context Length | Generation Latency (40 tokens) | Memory Allocated |
| :--- | :--- | :--- | :--- |
| **Naive Full-Context Recompute** | 128 tokens | `0.428s` | 38.4 MB |
| **NanoLLM KV-Cache (Our Engine)** | 128 tokens | **`0.102s` (4.2x Faster)** | **12.1 MB** |

---

## 🚀 Quickstart

```bash
# Clone the repository
git clone https://github.com/parthmishra9942/nano-llm-from-scratch.git
cd nano-llm-from-scratch

# Run unit tests
pytest tests/

# Run inference benchmark
python benchmarks.py
```

### Python API Example
```python
from nano_llm.model import NanoTransformerLM
from nano_llm.tokenizer import BPETokenizer
from nano_llm.generator import AutoregressiveGenerator

# Initialize tokenizer & model
tokenizer = BPETokenizer(vocab_size=512)
tokenizer.train("Machine learning systems require low latency and high accuracy.")
model = NanoTransformerLM(vocab_size=512, dim=128, n_layers=4, n_heads=4)

# Generate with KV-Cache
generator = AutoregressiveGenerator(model, tokenizer)
output = generator.generate("Machine learning", max_new_tokens=30, temperature=0.7)
print(output)
```

---

## 🎯 Interview Deep Dive (Talking Points)

1. **Why RoPE instead of Learned Positional Embeddings?**  
   *Learned embeddings degrade on sequence lengths beyond training context. Rotary Position Embeddings inject position as an orthogonal complex rotation into Query and Key vectors ($q \cdot k = \text{Re}(q_m k_n^*)$), enabling relative distance preservation across arbitrary sequence lengths.*
2. **Why SwiGLU over GELU?**  
   *SwiGLU introduces a bilinear gating mechanism ($\text{Swish}(x W_1) \otimes (x W_3) W_2$) that allows gradient flow through the linear component even when the activation is saturated, leading to faster training convergence.*
3. **KV-Cache Memory Footprint:**  
   *During generation, past keys and values are retained in memory. The memory footprint per layer is $2 \times B \times S \times D \times \text{sizeof(float32)}$, avoiding re-computing attention scores over previous tokens.*

---

## 👤 Author
**Parth Mishra**  
* B.Tech Computer Science (AI/ML) — VIT Bhopal University  
* Portfolio: [parthh.runs-on.dev](https://parthh.runs-on.dev) | GitHub: [@parthmishra9942](https://github.com/parthmishra9942)
