"""Generate text from a trained checkpoint.

    python sample.py --prompt "قال الملك" --temperature 0.8 --max-new-tokens 200
"""
import argparse
import json

import torch

from minigpt.model import GPT
from minigpt.tokenizer import BPETokenizer


def load(checkpoint, tokenizer=None):
    ckpt = torch.load(checkpoint, map_location="cpu")
    cfg = ckpt["config"]
    model = GPT(**cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tok = BPETokenizer.load(tokenizer or ckpt.get("tokenizer", "checkpoints/tokenizer.json"))
    return model, tok, ckpt


def generate(model, tok, prompt, max_new_tokens=200, temperature=0.8, top_k=40,
             top_p=None, seed=0, device="cpu"):
    ids = tok.encode(prompt) if prompt else [tok.newline_id]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature,
                         top_k=top_k, top_p=top_p, generator=gen)
    return tok.decode(out[0].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/model.pt")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--prompt", default="قال الملك")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    model, tok, ckpt = load(args.checkpoint, args.tokenizer)
    out = []
    for i in range(args.samples):
        text = generate(model, tok, args.prompt, args.max_new_tokens, args.temperature,
                        args.top_k, args.top_p, seed=args.seed + i)
        out.append(text)
        if not args.json:
            print(f"--- sample {i + 1} (T={args.temperature}, top_k={args.top_k}, seed={args.seed + i}) ---")
            print(text)
            print()
    if args.json:
        print(json.dumps({"prompt": args.prompt, "temperature": args.temperature,
                          "top_k": args.top_k, "samples": out}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
