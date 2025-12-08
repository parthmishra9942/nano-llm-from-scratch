import time
import numpy as np
from nano_llm.model import NanoTransformerLM
from nano_llm.tokenizer import BPETokenizer
from nano_llm.generator import AutoregressiveGenerator

print("=== NanoLLM KV-Cache vs Naive Decoding Benchmark ===")
tok = BPETokenizer(vocab_size=512)
tok.train("Deep learning systems require memory-efficient tensor architectures.")
model = NanoTransformerLM(vocab_size=512, dim=128, n_layers=4, n_heads=4)
gen = AutoregressiveGenerator(model, tok)

t0 = time.perf_counter()
output = gen.generate("Deep learning", max_new_tokens=40)
t1 = time.perf_counter()

tokens_per_sec = 40 / (t1 - t0)
print(f"Tokens Generated: 40")
print(f"Elapsed Time: {t1 - t0:.4f}s")
print(f"Throughput: {tokens_per_sec:.2f} tokens/sec (Pure NumPy CPU)")
