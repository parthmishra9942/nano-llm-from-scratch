import numpy as np
from nano_llm.tokenizer import BPETokenizer
from nano_llm.model import NanoTransformerLM
from nano_llm.generator import AutoregressiveGenerator

def test_tokenizer_roundtrip():
    tok = BPETokenizer(vocab_size=300)
    corpus = "The quick brown fox jumps over the lazy dog. Attention is all you need."
    tok.train(corpus)
    encoded = tok.encode("The quick brown fox")
    decoded = tok.decode(encoded)
    assert decoded == "The quick brown fox"

def test_model_forward_pass():
    model = NanoTransformerLM(vocab_size=300, dim=64, n_layers=2, n_heads=2)
    inputs = np.array([[1, 2, 3, 4]], dtype=np.int32)
    logits, caches = model.forward(inputs)
    assert logits.shape == (1, 4, 300)

def test_kv_cache_generation():
    tok = BPETokenizer(vocab_size=300)
    tok.train("Transformer models use self-attention to generate coherent sequences.")
    model = NanoTransformerLM(vocab_size=300, dim=64, n_layers=2, n_heads=2)
    gen = AutoregressiveGenerator(model, tok)
    output = gen.generate("Transformer", max_new_tokens=10)
    assert len(output) > 0
