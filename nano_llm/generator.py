import numpy as np
from typing import List
from nano_llm.model import NanoTransformerLM
from nano_llm.tokenizer import BPETokenizer

class AutoregressiveGenerator:
    """High-performance text generation engine with KV-caching."""
    def __init__(self, model: NanoTransformerLM, tokenizer: BPETokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def generate(self, prompt: str, max_new_tokens: int = 32, temperature: float = 0.8, top_k: int = 20) -> str:
        input_ids = np.array([self.tokenizer.encode(prompt)], dtype=np.int32)
        kv_caches = [{} for _ in range(len(self.model.layers))]
        generated_tokens = list(input_ids[0])

        # Prefill phase
        logits, kv_caches = self.model.forward(input_ids, kv_caches)
        next_token_logits = logits[0, -1, :] / max(temperature, 1e-5)
        next_token = self._sample_top_k(next_token_logits, top_k)
        generated_tokens.append(next_token)

        # Decoding phase with single-token inference via KV-Cache
        for _ in range(max_new_tokens - 1):
            curr_token = np.array([[next_token]], dtype=np.int32)
            logits, kv_caches = self.model.forward(curr_token, kv_caches)
            next_token_logits = logits[0, -1, :] / max(temperature, 1e-5)
            next_token = self._sample_top_k(next_token_logits, top_k)
            generated_tokens.append(next_token)
            if next_token == self.tokenizer.special_tokens.get("<eos>", 3):
                break

        return self.tokenizer.decode(generated_tokens)

    def _sample_top_k(self, logits: np.ndarray, top_k: int) -> int:
        indices = np.argsort(logits)[-top_k:]
        filtered_logits = logits[indices]
        probs = np.exp(filtered_logits - np.max(filtered_logits))
        probs = probs / np.sum(probs)
        chosen_idx = np.random.choice(len(indices), p=probs)
        return int(indices[chosen_idx])
