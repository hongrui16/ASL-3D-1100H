"""Train one English-to-motion baseline with validation-based model selection."""
import argparse
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from .data import Motions, load_clips
from .hub import CHECKSUMS, SOURCES
from .model import DIM, Generator, configuration, encode, precision_context, text_modules


class Buckets:
    """Shuffle each epoch, sort pools of 50 batches by length, then shuffle the batches."""
    def __init__(self, lengths, batch_size, seed):
        if not 1 <= batch_size <= len(lengths):
            raise ValueError("Batch size must be between one and the number of training clips")
        self.lengths = np.asarray(lengths)
        self.batch_size = batch_size
        self.seed = seed

    def __iter__(self):
        b = self.batch_size
        epoch = 0
        while True:
            rng = np.random.default_rng(self.seed + epoch)
            order = rng.permutation(len(self.lengths))
            batches = []
            for start in range(0, len(order), 50 * b):
                group = order[start:start + 50 * b]
                group = group[np.argsort(self.lengths[group], kind="stable")]
                batches.extend(group[i:i+b].tolist() for i in range(0, len(group) - b + 1, b))
            rng.shuffle(batches)
            yield from batches
            epoch += 1


def collate(batch):
    clips, texts = zip(*batch)
    x = pad_sequence(clips, batch_first=True)
    valid = torch.arange(x.size(1))[None] < torch.tensor([len(c) for c in clips])[:, None]
    return x, valid, list(texts)


def stats(dataset, count):
    """Compute frame-weighted moments on a fixed random sample of training clips."""
    sums, squares, frames = np.zeros(DIM), np.zeros(DIM), 0
    for i in random.Random(1).sample(range(len(dataset)), min(count, len(dataset))):
        x = dataset[i][0].numpy().astype(np.float64)
        sums += x.sum(axis=0)
        squares += (x*x).sum(axis=0)
        frames += len(x)
    mean = sums / frames
    std = np.sqrt(np.maximum(squares / frames - mean*mean, 0.0))
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(std.clip(min=0.01), dtype=torch.float32)


def masked_mse(pred, target, valid):
    errors = (pred.float() - target).square() * valid[:, :, None].float()
    return errors.sum() / (valid.sum() * DIM).clamp_min(1)


def loss_for_batch(model, tokenizer, batch, bf16, noise):
    x, valid, texts = batch
    device = model.mu.device
    tokens = encode(tokenizer, texts, model.config["max_text"], device)
    target = (x.to(device) - model.mu) / model.sd
    valid = valid.to(device)
    with precision_context(device, bf16):
        out = model(tokens.input_ids, tokens.attention_mask, valid, target, noise)
    return masked_mse(out, target, valid)


@torch.no_grad()
def validation(model, tokenizer, loader, bf16):
    # The AR validation loss uses ground-truth history only for checkpoint selection.
    model.eval()
    total, count = 0., 0
    for batch in loader:
        n = len(batch[2])
        total += loss_for_batch(model, tokenizer, batch, bf16, 0.).item() * n
        count += n
    model.train()
    return total / count


def learning_rate(step, total, lr, warmup):
    return lr * min(1., (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * step / total))


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    cfg = configuration(args.model)
    ar = args.model == "autoregressive"
    lr, warmup = (1e-4, 5000) if ar else (2e-4, 2000)
    device = torch.device(args.device)
    bf16 = not args.fp32 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    args.output.mkdir(parents=True, exist_ok=True)
    best_path = args.output / "best.safetensors"
    last = args.output / "last.pt"
    if not args.resume and (best_path.exists() or last.exists()):
        raise FileExistsError("Choose a new run directory or pass --resume")
    state = torch.load(last, map_location="cpu", weights_only=True) if args.resume else None
    if state is not None and state["config"] != cfg:
        raise ValueError("Resume configuration does not match the selected model")

    def dataset(split):
        clips = load_clips(args.data, split, args.corpus, args.limit)
        return Motions(args.data, clips, cfg["max_frames"])

    train_set = dataset("train")
    val_set = dataset("validation")
    print(f"{len(train_set)} training clips, {len(val_set)} validation clips", flush=True)
    if len(train_set) < args.batch_size:
        raise ValueError("Reduce --batch-size for this training subset")
    encoder, tokenizer = text_modules(args.t5_dir)
    model = Generator(cfg, encoder)
    if state is None:
        mu, sd = stats(train_set, args.stats_clips)
        model.mu.copy_(mu)
        model.sd.copy_(sd)
        start, best = 0, math.inf
    else:
        wrong = model.load_state_dict(state["weights"], strict=False)
        if wrong.unexpected_keys or any(not k.startswith("text.") for k in wrong.missing_keys):
            raise ValueError("Incomplete resume state")
        start, best = state["step"], state["best"]
    model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    if state is not None:
        opt.load_state_dict(state["optimizer"])
        del state

    lengths = [min(c.frames, cfg["max_frames"]) for c in train_set.clips]
    sampler = Buckets(lengths, args.batch_size, args.seed + start)
    options = dict(persistent_workers=True, prefetch_factor=4) if args.workers else {}
    loader = DataLoader(train_set, batch_sampler=sampler, num_workers=args.workers,
                        collate_fn=collate, **options)
    val = DataLoader(val_set, batch_size=args.batch_size, num_workers=min(args.workers, 4),
                     collate_fn=collate)
    batches = iter(loader)
    for step in range(start + 1, args.steps + 1):
        for group in opt.param_groups:
            group["lr"] = learning_rate(step, args.steps, lr, warmup)
        loss = loss_for_batch(model, tokenizer, next(batches), bf16, 0.2 if ar else 0.)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
        opt.step()
        if step % 100 == 0 or step == start + 1:
            print(f"Step {step}  train MSE {loss.item():.6f}", flush=True)
        if step % args.validate_every == 0 or step == args.steps:
            score = validation(model, tokenizer, val, bf16)
            if not math.isfinite(score):
                raise FloatingPointError("Nonfinite validation loss")
            if score < best:
                best = score
                model.save(best_path, step)
            print(f"Step {step}  validation MSE {score:.6f}  best {best:.6f}", flush=True)
            tmp = last.with_suffix(".tmp")
            weights = {k: v for k, v in model.state_dict().items() if not k.startswith("text.")}
            torch.save(dict(config=cfg, weights=weights, optimizer=opt.state_dict(),
                            step=step, best=best), tmp)
            tmp.replace(last)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=CHECKSUMS)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--stats-clips", type=int, default=3000)
    parser.add_argument("--validate-every", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--t5-dir", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--corpus", choices=sorted(set(SOURCES) - {"ytsl25"}),
                        help="Optional subset with its own validation clips")
    parser.add_argument("--limit", type=int, help="Use the first N rows of each selected split")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.stats_clips, args.validate_every) < 1 or args.workers < 0:
        parser.error("Use positive counts and a nonnegative worker count")
    train(args)


if __name__ == "__main__":
    main()
