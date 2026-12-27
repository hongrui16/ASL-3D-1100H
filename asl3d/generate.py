"""Generate motion from a caption or from the released test captions."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .data import load_clips
from .hub import CHECKSUMS, SOURCES, checkpoint
from .model import Generator, encode, text_modules


def generate_batch(model, tokenizer, texts, lengths, bf16=False):
    """Return one float32 array per caption. Only text and frame counts enter the model."""
    if len(lengths) != len(texts) or not lengths:
        raise ValueError("Supply one length per caption")
    if min(lengths) < 1 or max(lengths) > model.config["max_frames"]:
        raise ValueError(f"Lengths must be in [1, {model.config['max_frames']}]")
    device = model.mu.device
    batch = encode(tokenizer, texts, model.config["max_text"], device)
    valid = torch.arange(max(lengths), device=device)[None] < torch.tensor(lengths, device=device)[:, None]
    out = model.generate(batch.input_ids, batch.attention_mask, valid, bf16=bf16)
    values = out.cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite generated features")
    return [x[:length].copy() for x, length in zip(values, lengths)]


def save(path, motion):
    if path.suffix != ".npy":
        raise ValueError("Choose an output path ending in .npy")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.save(f, motion, allow_pickle=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="English sentence")
    source.add_argument("--test-data", type=Path, help="Directory containing splits/ and metadata/")
    weights = p.add_mutually_exclusive_group(required=True)
    weights.add_argument("--model", choices=CHECKSUMS, help="Load a pinned public checkpoint")
    weights.add_argument("--checkpoint", type=Path, help="Local generator .safetensors file")
    p.add_argument("--frames", type=int, help="Required with --text, at 25 fps")
    p.add_argument("--output", type=Path, required=True, help="New .npy file or a directory in test mode")
    p.add_argument("--corpus", choices=sorted(set(SOURCES) - {"ytsl25"}))
    p.add_argument("--limit", type=int, help="First N test captions")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--t5-dir", type=Path, help="Local T5-base model and tokenizer directory")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--fp32", action="store_true", help="Disable CUDA BF16 mixed precision")
    args = p.parse_args()

    if args.text is not None:
        if not args.text.strip() or args.frames is None or not 1 <= args.frames <= 1024:
            p.error("Provide a nonempty --text and --frames between 1 and 1024")
        if args.corpus or args.limit is not None:
            p.error("--corpus and --limit require --test-data")
        if args.output.suffix != ".npy" or args.output.exists():
            p.error("Choose a new file ending in .npy")
    elif args.frames is not None:
        p.error("Test mode takes durations from the public index")
    if args.batch_size < 1:
        p.error("--batch-size must be positive")
    path = args.checkpoint or checkpoint(args.model)
    encoder, tokenizer = text_modules(args.t5_dir)
    device = torch.device(args.device)
    model = Generator.load(path, encoder).to(device)
    bf16 = not args.fp32 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    if args.text is not None:
        motion, = generate_batch(model, tokenizer, [args.text], [args.frames], bf16)
        save(args.output, motion)
        print(f"Saved {args.output} {motion.shape} at 25 fps")
        return

    rows = load_clips(args.test_data, "test", args.corpus, args.limit)
    if model.ar:
        rows.sort(key=lambda item: item.frames)
    args.output.mkdir(parents=True, exist_ok=True)
    for r in rows:
        if Path(r.uid).name != r.uid or (args.output / f"{r.uid}.npy").exists():
            p.error("Choose a new output directory and check release IDs")
    for i in range(0, len(rows), args.batch_size):
        group = rows[i:i+args.batch_size]
        lengths = [min(r.frames, model.config["max_frames"]) for r in group]
        motions = generate_batch(model, tokenizer, [r.text for r in group], lengths, bf16)
        for row, motion in zip(group, motions):
            save(args.output / f"{row.uid}.npy", motion)
        print(f"Saved {i + len(group)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
