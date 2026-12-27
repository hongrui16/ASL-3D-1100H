"""Measure joint matching and individual caption choices on natural pairs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re

import numpy as np
import torch

from .data import Motions, decode_member, load_clips
from .generate import generate_batch
from .hub import CHECKSUMS, DATASET, REVISION, checkpoint
from .model import Generator, text_modules
from .translator import Translator


def select_pairs(clips):
    """Select one pair per English template, before looking at motions or scores."""
    groups = defaultdict(lambda: defaultdict(list))
    for clip in clips:
        words = tuple(re.findall("[a-z0-9]+", clip.text.lower()))
        if len(words) < 3:
            continue
        for i, word in enumerate(words):
            key = words[:i] + ("_",) + words[i+1:]
            groups[key][word].append(clip)
    rng = random.Random(20261224)
    selected = []
    for _, alternatives in sorted(groups.items()):
        if len(alternatives) > 1:
            a, b = rng.sample(sorted(alternatives), 2)
            selected.extend((rng.choice(alternatives[a]), rng.choice(alternatives[b])))
    if not selected:
        raise ValueError("No one-word contrast pairs in this split")
    return selected


def report(differences):
    """Rows give the translator's log odds for A over B on motion A and motion B."""
    d = np.asarray(differences)
    if d.ndim != 2 or d.shape[1] != 2 or not np.isfinite(d).all():
        raise ValueError("Expected finite paired log odds")
    a, b = d.T
    return {
        "pairs": len(d),
        "joint_correct": int((a > b).sum()),
        "joint_tied": int((a == b).sum()),
        "both_correct": int(((a > 0) & (b < 0)).sum()),
        "same_choice": int((((a > 0) & (b > 0)) | ((a < 0) & (b < 0))).sum()),
    }


def stream_recordings(clips):
    """Read each distinct test member once via an anonymous HTTP range request."""
    import requests
    from huggingface_hub import hf_hub_url
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    members = defaultdict(list)
    for i, clip in enumerate(clips):
        if not re.fullmatch(r"fused/[a-z0-9_]+/[a-z0-9_-]+\.tar", clip.shard):
            raise ValueError("Unexpected shard name")
        members[(clip.shard, clip.offset, clip.size)].append((i, clip))
    tracks = [None] * len(clips)
    with requests.Session() as session:
        session.trust_env = False
        retry = Retry(total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retry))
        for (shard, offset, size), entries in members.items():
            if offset < 512 or offset % 512 or not 0 < size <= 128 * 1024**2:
                raise ValueError("Invalid member location")
            url = hf_hub_url(DATASET, shard, revision=REVISION, repo_type="dataset")
            interval = f"{offset-512}-{offset+size-1}"
            headers = {"Range": f"bytes={interval}", "Accept-Encoding": "identity"}
            with session.get(url, headers=headers, timeout=(15, 120), stream=True) as resp:
                span = resp.headers.get("Content-Range", "")
                if resp.status_code != 206 or not span.startswith(f"bytes {interval}/"):
                    raise IOError(f"Expected an HTTP range response for {shard}")
                header = resp.raw.read(512)
                payload = resp.raw.read(size)
            for i, clip in entries:
                x = decode_member(header, payload, clip, 1024)
                tracks[i] = x[np.linspace(0, len(x)-1, 100).round().astype(int)]
    return tracks


def motions(args, clips):
    if args.source == "recorded":
        if args.stream:
            return stream_recordings(clips)
        dataset = Motions(args.data, clips, 1024)
        out = []
        for x, _ in dataset:
            positions = np.linspace(0, len(x)-1, 100).round().astype(int)
            out.append(x.numpy()[positions])
        return out

    encoder, tok = text_modules(args.t5_dir)
    model = Generator.load(args.checkpoint or checkpoint(args.source), encoder).to(args.device)
    if model.config["architecture"] != args.source:
        raise ValueError("Checkpoint and requested source disagree")
    # The contrast experiment uses FP32 parallel decoding and BF16 AR steps on CUDA.
    bf16 = model.ar and model.mu.is_cuda and torch.cuda.is_bf16_supported()
    out = []
    for i in range(0, len(clips), 16):
        texts = [row.text for row in clips[i:i+16]]
        batch = generate_batch(model, tok, texts, [100] * len(texts), bf16)
        out.extend(x.astype(np.float16) for x in batch)
    return out


def evaluate(args):
    clips = select_pairs(load_clips(args.data, "test"))
    tracks = motions(args, clips)
    translator = Translator.load(args.translator or args.data / "translator", args.device)
    scores = []
    for i in range(0, len(clips), 16):
        group = clips[i:i+16]
        scores.extend(translator.contrast(tracks[i:i+16], [c.text for c in group]))
    results = {
        "source": args.source,
        "summary": report(scores),
        "pairs": [
            {"ids": [a.uid, b.uid], "log_odds_a_over_b": s.tolist()}
            for a, b, s in zip(clips[::2], clips[1::2], scores)
        ],
    }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, choices=["recorded", *CHECKSUMS])
    parser.add_argument("--data", type=Path, required=True, help="Root containing metadata/ and splits/")
    parser.add_argument("--translator", type=Path, help="Defaults to DATA/translator")
    parser.add_argument("--stream", action="store_true",
                        help="Read only the selected recorded clips from the public archive")
    parser.add_argument("--checkpoint", type=Path, help="Optional local generator weights")
    parser.add_argument("--t5-dir", type=Path, help="Optional local generator T5-base files")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, help="Optional JSON file with scores for each pair")
    args = parser.parse_args()
    if args.stream and args.source != "recorded":
        parser.error("--stream is for recorded inputs only")
    if args.source == "recorded" and (args.checkpoint or args.t5_dir):
        parser.error("Recorded motions use no generator")
    if args.output is not None and args.output.exists():
        parser.error("Choose a new output file")
    result = evaluate(args)
    print(json.dumps(result["summary"], indent=2))
    if args.output is not None:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
