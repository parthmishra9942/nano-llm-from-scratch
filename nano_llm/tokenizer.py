import re
from typing import List, Dict, Tuple

class BPETokenizer:
    """Byte-Pair Encoding (BPE) Tokenizer built from first principles."""
    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.merges: Dict[Tuple[int, int], int] = {}
        self.special_tokens = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
        for token, idx in self.special_tokens.items():
            self.vocab[idx] = token.encode("utf-8")

    def train(self, text: str):
        tokens = list(text.encode("utf-8"))
        num_merges = self.vocab_size - len(self.vocab)
        for _ in range(num_merges):
            stats = self._get_stats(tokens)
            if not stats:
                break
            best_pair = max(stats, key=stats.get)
            new_idx = len(self.vocab)
            self.merges[best_pair] = new_idx
            self.vocab[new_idx] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            tokens = self._merge(tokens, best_pair, new_idx)

    def _get_stats(self, tokens: List[int]) -> Dict[Tuple[int, int], int]:
        counts = {}
        for pair in zip(tokens, tokens[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    def _merge(self, tokens: List[int], pair: Tuple[int, int], new_idx: int) -> List[int]:
        new_tokens = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i+1]) == pair:
                new_tokens.append(new_idx)
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        return new_tokens

    def encode(self, text: str) -> List[int]:
        tokens = list(text.encode("utf-8"))
        while len(tokens) >= 2:
            stats = self._get_stats(tokens)
            pair = min(stats.keys(), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            tokens = self._merge(tokens, pair, self.merges[pair])
        return tokens

    def decode(self, tokens: List[int]) -> str:
        raw_bytes = b"".join(self.vocab.get(t, b"") for t in tokens)
        return raw_bytes.decode("utf-8", errors="replace")
