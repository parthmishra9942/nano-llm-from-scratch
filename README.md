# nano-llm-from-scratch

A short learning exercise, not a finished product.

## What is here

A decoder-only transformer forward pass in plain NumPy: causal self-attention with a key-value cache, rotary embeddings, SwiGLU and RMSNorm, plus a small tokenizer and sampler.

## What it is not

The weights are random and there is no training, so the text it generates is not meaningful.

```bash
pip install -r requirements.txt pytest
pytest -q
```

Parth Mishra · [GitHub](https://github.com/parthmishra9942) · [Portfolio](https://parthh.runs-on.dev)
