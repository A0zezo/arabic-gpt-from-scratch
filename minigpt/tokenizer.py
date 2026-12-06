"""A small BPE tokenizer written from scratch (no tokenizers/sentencepiece).

Training works on whitespace-delimited word types with their frequencies:
every word is prefixed with the word-boundary marker "▁", adjacent symbol
pairs are merged greedily by frequency, and the learned merge list is saved
to JSON next to the checkpoint.
"""
from __future__ import annotations

import collections
import json
import re

BOUNDARY = "\u2581"  # ▁ marks the start of a word
NEWLINE = "\n"
SPACE = " "


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


class BPETokenizer:
    def __init__(self, vocab, merges):
        self.vocab = list(vocab)
        self.merges = [tuple(m) for m in merges]
        self.token_to_id = {tok: i for i, tok in enumerate(self.vocab)}
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self._cache = {}
        self.unk_id = self.token_to_id.get("<unk>", 0)
        self.newline_id = self.token_to_id[NEWLINE]

    # ---------- training ----------
    @classmethod
    def train(cls, text: str, num_merges: int = 512, min_freq: int = 2, verbose: bool = False):
        text = normalize_whitespace(text)
        counts = collections.Counter()
        for para in text.split(NEWLINE):
            for word in para.split(SPACE):
                if word:
                    counts[BOUNDARY + word] += 1

        words = [w for w, c in counts.items() if c >= min_freq]
        freqs = [counts[w] for w in words]
        symbols = [list(w) for w in words]

        base = set(text) | {BOUNDARY, NEWLINE, "<unk>"}
        vocab = sorted(base)

        merges = []
        for step in range(num_merges):
            pair_counts = collections.Counter()
            for syms, f in zip(symbols, freqs):
                for a, b in zip(syms, syms[1:]):
                    pair_counts[(a, b)] += f
            if not pair_counts:
                break
            best, best_count = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
            if best_count < min_freq:
                break
            a, b = best
            merged = a + b
            merges.append([a, b])
            vocab.append(merged)
            new_symbols = []
            for syms in symbols:
                out = []
                i = 0
                while i < len(syms):
                    if i < len(syms) - 1 and syms[i] == a and syms[i + 1] == b:
                        out.append(merged)
                        i += 2
                    else:
                        out.append(syms[i])
                        i += 1
                new_symbols.append(out)
            symbols = new_symbols
            if verbose and (step + 1) % 100 == 0:
                print(f"merge {step + 1}/{num_merges}: {merged!r} count={best_count}")
        return cls(vocab, merges)

    # ---------- encoding ----------
    def _encode_word(self, word: str):
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        syms = list(word)
        if len(syms) > 1:
            while True:
                best_rank = None
                best_pos = None
                for i in range(len(syms) - 1):
                    rank = self.ranks.get((syms[i], syms[i + 1]))
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank, best_pos = rank, i
                if best_rank is None:
                    break
                a, b = syms[best_pos], syms[best_pos + 1]
                syms = syms[:best_pos] + [a + b] + syms[best_pos + 2:]
        ids = [self.token_to_id.get(s, self.unk_id) for s in syms]
        if len(self._cache) < 200_000:
            self._cache[word] = ids
        return ids

    def encode(self, text: str, add_eos: bool = False, eos_id: int | None = None):
        text = normalize_whitespace(text)
        ids = []
        for i, para in enumerate(text.split(NEWLINE)):
            if i:
                ids.append(self.newline_id)
            for word in para.split(SPACE):
                if word:
                    ids.extend(self._encode_word(BOUNDARY + word))
        if add_eos and eos_id is not None:
            ids.append(eos_id)
        return ids

    def decode(self, ids) -> str:
        text = "".join(self.vocab[i] for i in ids).replace(BOUNDARY, SPACE)
        # paragraphs never start with a space (see normalize_whitespace)
        return re.sub(r"(^|\n) ", r"\1", text)

    # ---------- io ----------
    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.vocab, "merges": self.merges}, f, ensure_ascii=False, indent=0)

    @classmethod
    def load(cls, path: str):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["vocab"], d["merges"])

    def __len__(self):
        return len(self.vocab)
