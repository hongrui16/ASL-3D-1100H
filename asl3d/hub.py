"""Pinned public resources. A generation request only needs one checkpoint and T5."""
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download

DATASET = "HenryH101/fused"
REVISION = "4f11fb4625e2409efcc38ffd3d26e9e601cb896d"
CAPTIONS = "HenryH101/MoGloss"
CAPTION_REVISION = "cc8ee24bf556ae7efea39d96e0a1b22e620c99f1"
ENCODER = "t5-base"
ENCODER_REVISION = "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1"
CHECKSUMS = {
    "parallel": "3cff2e0716a8875264e4aae452b861b0ebcb4df2c13059523e0a960fe574ff8b",
    "autoregressive": "8680062ec3fa6d584cea7fac33b5b01a85e3dc87a465959470180161e77e6ab7",
}
SOURCES = {
    "how2sign": "how2sign",
    "stem": "asl_stem_wiki",
    "openasl": "openasl",
    "ytasl": "youtube_asl",
    "ytsl25": "youtube_sl25_ase",
}


def checkpoint(name: str) -> Path:
    """Download and verify the requested safetensors file, reusing the Hub cache."""
    expected = CHECKSUMS[name]
    path = Path(hf_hub_download(
        repo_id=DATASET, repo_type="dataset", revision=REVISION,
        filename=f"generators/{name}.safetensors", token=False,
    ))
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Checkpoint checksum mismatch for {name}")
    return path
