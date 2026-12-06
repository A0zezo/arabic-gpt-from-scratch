"""Train the BPE tokenizer on the corpus and tokenise the corpus into ids.

    python scripts/build_tokenizer.py --corpus data/corpus.txt \
        --tokenizer checkpoints/tokenizer.json --tokens data/tokens.pt --merges 512
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from minigpt.tokenizer import BPETokenizer, normalize_whitespace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus.txt")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--tokens", default="data/tokens.pt")
    ap.add_argument("--merges", type=int, default=512)
    ap.add_argument("--min-freq", type=int, default=2)
    args = ap.parse_args()

    text = normalize_whitespace(open(args.corpus, encoding="utf-8").read())
    print(f"corpus: {len(text):,} characters")
    tok = BPETokenizer.train(text, num_merges=args.merges, min_freq=args.min_freq, verbose=True)
    print(f"vocabulary: {len(tok)} tokens, {len(tok.merges)} merges")

    ids = tok.encode(text)
    print(f"tokenised: {len(ids):,} tokens ({len(text) / len(ids):.2f} chars/token)")
    roundtrip = tok.decode(ids)
    ok = roundtrip.replace(" ", "") == text.replace(" ", "").replace("\n", "")
    print(f"round-trip decode matches corpus (ignoring whitespace): {ok}")

    os.makedirs(os.path.dirname(args.tokenizer), exist_ok=True)
    tok.save(args.tokenizer)
    torch.save(torch.tensor(ids, dtype=torch.long), args.tokens)
    print(f"saved {args.tokenizer} and {args.tokens}")


if __name__ == "__main__":
    main()
