"""Train the from-scratch GPT on the tokenised corpus.

    python train.py --tokens data/tokens.pt --tokenizer checkpoints/tokenizer.json \
        --steps 3000 --batch-size 24 --block-size 128
"""
import argparse
import json
import math
import os
import time

import torch

from minigpt.model import GPT


def get_batch(data, block_size, batch_size, generator):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y


@torch.no_grad()
def estimate_loss(model, splits, block_size, batch_size, eval_batches, generator):
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(eval_batches)
        for k in range(eval_batches):
            x, y = get_batch(data, block_size, batch_size, generator)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="data/tokens.pt")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--out", default="checkpoints/model.pt")
    ap.add_argument("--log", default="logs/train_log.jsonl")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=160)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--val-fraction", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--resume", action="store_true",
                    help="continue from an existing checkpoint at --out (optimizer state included)")
    ap.add_argument("--time-budget", type=float, default=0.0,
                    help="stop after this many seconds and checkpoint (0 = run to --steps)")
    ap.add_argument("--save-every", type=int, default=0,
                    help="write a checkpoint every N steps (0 = only at the end)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    data = torch.load(args.tokens)
    n_val = int(len(data) * args.val_fraction)
    splits = {"train": data[:-n_val], "val": data[-n_val:]}
    print(f"tokens: {len(data):,} (train {len(splits['train']):,} / val {len(splits['val']):,})")

    tok_meta = json.load(open(args.tokenizer, encoding="utf-8"))
    vocab_size = len(tok_meta["vocab"])

    model = GPT(vocab_size=vocab_size, block_size=args.block_size, n_layer=args.n_layer,
                n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout)
    n_params = model.num_params()
    print(f"model: {args.n_layer} layers, {args.n_head} heads, {args.n_embd} dim -> {n_params:,} parameters")
    print(f"training: {args.steps} steps, batch {args.batch_size} x block {args.block_size} "
          f"= {args.batch_size * args.block_size:,} tokens/step")

    decay, no_decay = [], []
    for _, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8)

    optim_path = args.out.replace(".pt", "_optim.pt")

    def save(step_done, train_loss, val_loss):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        torch.save({"optimizer_state": optimizer.state_dict()}, optim_path)
        torch.save({
            "model_state": model.state_dict(),
            "config": model.config,
            "step": step_done,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_args": vars(args),
            "tokenizer": args.tokenizer,
            "num_params": n_params,
        }, args.out)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * cosine)

    start_step = 0
    if args.resume and os.path.exists(args.out):
        ckpt = torch.load(args.out, map_location="cpu")
        model.load_state_dict(ckpt["model_state"])
        opt_path = args.out.replace(".pt", "_optim.pt")
        optimizer.load_state_dict(torch.load(opt_path, map_location="cpu")["optimizer_state"])
        start_step = int(ckpt["step"])
        print(f"resumed {args.out} at step {start_step}")

    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    log_f = open(args.log, "a" if start_step else "w", encoding="utf-8")
    gen = torch.Generator().manual_seed(args.seed)
    model.train()
    t0 = time.time()
    running = None
    stopped_early = False

    for step in range(start_step, args.steps):
        if args.time_budget and time.time() - t0 > args.time_budget:
            print(f"time budget reached at step {step}; checkpointing", flush=True)
            stopped_early = True
            break
        for g in optimizer.param_groups:
            g["lr"] = lr_at(step)
        x, y = get_batch(splits["train"], args.block_size, args.batch_size, gen)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        l = loss.item()
        running = l if running is None else 0.95 * running + 0.05 * l
        if step % args.log_every == 0 or step == args.steps - 1:
            elapsed = time.time() - t0
            tps = (step + 1) * args.batch_size * args.block_size / max(elapsed, 1e-6)
            print(f"step {step:5d}/{args.steps} | loss {l:.4f} | ema {running:.4f} | "
                  f"lr {optimizer.param_groups[0]['lr']:.2e} | {tps:,.0f} tok/s | {elapsed:6.1f}s", flush=True)
            rec = {"step": step, "loss": l, "loss_ema": running, "lr": optimizer.param_groups[0]["lr"],
                   "tokens_per_sec": tps, "elapsed_s": elapsed}
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
        if args.save_every and (step + 1) % args.save_every == 0:
            save(step + 1, float(running or l), float("nan"))
        if args.eval_every and (step + 1) % args.eval_every == 0:
            ev = estimate_loss(model, splits, args.block_size, args.batch_size, args.eval_batches, gen)
            print(f"  eval @ step {step + 1}: train {ev['train']:.4f} | val {ev['val']:.4f}", flush=True)
            rec = {"step": step + 1, "eval_train": ev["train"], "eval_val": ev["val"]}
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()

    done_step = step + 1 if args.steps else start_step
    final = estimate_loss(model, splits, args.block_size, args.batch_size, args.eval_batches, gen)
    total_time = time.time() - t0
    print(f"final: train loss {final['train']:.4f} | val loss {final['val']:.4f} | "
          f"perplexity {math.exp(final['val']):.1f} | {total_time / 60:.1f} min | step {done_step}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"optimizer_state": optimizer.state_dict()}, optim_path)
    torch.save({
        "model_state": model.state_dict(),
        "config": model.config,
        "step": done_step,
        "train_loss": final["train"],
        "val_loss": final["val"],
        "train_args": vars(args),
        "tokenizer": args.tokenizer,
        "num_params": n_params,
    }, args.out)
    print(f"saved checkpoint to {args.out}")
    log_f.close()
    if stopped_early:
        print("stopped early: re-run with --resume to continue")


if __name__ == "__main__":
    main()
