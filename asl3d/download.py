"""Download selected public data files. Large motion archives are opt-in."""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from .hub import CAPTIONS, CAPTION_REVISION, DATASET, REVISION, SOURCES

MOTION_DIRS = {
    "how2sign": ("how2sign", "how2sign_extra"),
    "stem": ("stem",),
    "openasl": ("openasl",),
    "ytasl": ("ytasl", "ytasl_rest"),
    "ytsl25": ("ytsl25",),
}


def subsets(parts, corpus=None):
    sources = [corpus] if corpus else sorted(SOURCES)
    files, metadata = [], []
    if "index" in parts:
        files.extend(f"splits/{s}.tsv.gz" for s in ("train", "validation", "test"))
        metadata.extend(f"metadata/{SOURCES[name]}.jsonl" for name in sources)
    if "translator" in parts:
        files.extend(("translator/config.json", "translator/model.safetensors",
                      "translator/tokenizer/*", "translator/T5-LICENSE.txt"))
    if "motions" in parts:
        files.extend(f"fused/{d}/*.tar" for name in sources for d in MOTION_DIRS[name])
    return files, metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--parts", nargs="+", choices=["index", "motions", "translator"],
                   required=True, help="All motion archives together are about 114 GB")
    p.add_argument("--corpus", choices=sorted(SOURCES), help="Restrict captions and motion archives")
    args = p.parse_args()
    files, metadata = subsets(args.parts, args.corpus)
    for repo, revision, wanted in [(DATASET, REVISION, files), (CAPTIONS, CAPTION_REVISION, metadata)]:
        if wanted:
            snapshot_download(repo, repo_type="dataset", revision=revision, local_dir=args.data,
                              allow_patterns=wanted, max_workers=3, token=False)


if __name__ == "__main__":
    main()
