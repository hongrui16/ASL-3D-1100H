"""Join released SMPL-X clips to MoGloss English captions by release ID."""
import csv
from dataclasses import dataclass, replace
import gzip
from io import BytesIO
import json
from pathlib import Path
import tarfile

import numpy as np
import torch
from torch.utils.data import Dataset

from .hub import SOURCES


# These two STEM releases use different names for a single training caption.
CAPTION_ALIASES = {"stem__8398_0_8": "stem__1125701571640707-8398_0_8"}


@dataclass(frozen=True, slots=True)
class Clip:
    uid: str
    corpus: str
    shard: str
    member: str
    offset: int
    size: int
    start: int
    stop: int
    text: str = ""

    @property
    def frames(self):
        return self.stop - self.start


def index(root, split, corpus=None, limit=None):
    """The published frame ranges are zero-based, with an exclusive stop."""
    if split not in {"train", "validation", "test"}:
        raise ValueError("Invalid split")
    if limit is not None and limit < 1:
        raise ValueError("Limit must be positive")
    file = Path(root) / "splits" / f"{split}.tsv.gz"
    count = 0
    with gzip.open(file, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if corpus and r["corpus"] != corpus:
                continue
            item = Clip(r["release_id"], r["corpus"], r["shard"], r["member"],
                        int(r["byte_offset"]), int(r["byte_count"]),
                        int(r["start_frame"]), int(r["stop_frame"]))
            if item.start < 0 or item.frames < 1 or item.corpus not in SOURCES:
                raise ValueError(f"Invalid index entry {item.uid}")
            yield item
            count += 1
            if count == limit:
                break


def load_clips(root, split, corpus=None, limit=None):
    rows = list(index(root, split, corpus, limit))
    if not rows:
        raise ValueError(f"No clips selected from {split} for {corpus or 'all corpora'}")
    wanted = {CAPTION_ALIASES.get(r.uid, r.uid) for r in rows}
    captions = {}
    for source in sorted({row.corpus for row in rows}):
        path = Path(root) / "metadata" / (SOURCES[source] + ".jsonl")
        with path.open(encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                key = record["id"]
                if key in wanted:
                    text = (record.get("setting_b") or {}).get("caption")
                    if text and text.strip():
                        captions[key] = text.strip()
    missing = wanted - captions.keys()
    if missing:
        raise KeyError(f"Missing {len(missing)} captions, including {min(missing)}")
    return [replace(r, text=captions[CAPTION_ALIASES.get(r.uid, r.uid)]) for r in rows]


def features(axis_angle, expression):
    """Keep SMPL-X joints 1..52. Convert each rotation to its first two columns."""
    aa = np.asarray(axis_angle, dtype=np.float32)
    ex = np.asarray(expression, dtype=np.float32)
    if aa.shape != (len(aa), 53, 3) or ex.shape != (len(aa), 10) or not len(aa):
        raise ValueError("Expected SMPL-X shapes (T,53,3) and (T,10)")
    aa = aa[:, 1:]
    angle = np.linalg.norm(aa, axis=-1, keepdims=True)
    x, y, z = np.split(aa / np.maximum(angle, 1e-8), 3, axis=-1)
    c, s = np.cos(angle), np.sin(angle)
    d = 1 - c
    columns = (c + x*x*d, z*s + x*y*d, -y*s + x*z*d,
               -z*s + x*y*d, c + y*y*d, x*s + y*z*d)
    result = np.concatenate([np.concatenate(columns, axis=-1).reshape(len(aa), -1), ex], axis=1)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite motion features")
    return result


def shard_path(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path.suffix != ".tar":
        raise ValueError("Invalid archive path")
    return path


def read_motion(path, clip, max_frames):
    """Read the exact member from a local, uncompressed tar without extracting files."""
    if clip.offset < 512 or clip.offset % 512 or clip.size <= 0 or max_frames < 1:
        raise ValueError(f"Invalid range for {clip.uid}")
    with path.open("rb") as f:
        f.seek(clip.offset - 512)
        return decode_member(f.read(512), f.read(clip.size), clip, max_frames)


def decode_member(header_bytes, data, clip, max_frames):
    header = tarfile.TarInfo.frombuf(header_bytes, "utf-8", "strict")
    if not header.isfile() or header.name != clip.member or header.size != clip.size:
        raise ValueError(f"Archive and split versions disagree for {clip.uid}")
    if len(data) != clip.size:
        raise ValueError(f"Truncated archive member for {clip.uid}")
    with np.load(BytesIO(data), allow_pickle=False) as z:
        if float(z["fps"]) != 25 or not 0 <= clip.start < clip.stop <= int(z["T"]):
            raise ValueError(f"Invalid frame interval for {clip.uid}")
        section = slice(clip.start, min(clip.stop, clip.start + max_frames))
        result = features(z["axis_angle"][section], z["expression"][section])
    if len(result) != min(max_frames, clip.frames):
        raise ValueError(f"Truncated clip {clip.uid}")
    return result


class Motions(Dataset):
    def __init__(self, root, clips, max_frames):
        self.clips = clips
        self.max_frames = max_frames
        self.files = {name: shard_path(root, name) for name in {r.shard for r in clips}}
        missing = [name for name, f in self.files.items() if not f.is_file()]
        if missing:
            raise FileNotFoundError(f"Download {len(missing)} missing archives, including {min(missing)}")

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        row = self.clips[i]
        x = read_motion(self.files[row.shard], row, self.max_frames)
        return torch.from_numpy(x), row.text
