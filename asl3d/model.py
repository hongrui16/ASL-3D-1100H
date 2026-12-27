"""Parallel and autoregressive text-to-motion regression with a frozen T5 encoder."""
import json
from contextlib import nullcontext
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoTokenizer, T5EncoderModel

from .hub import CHECKSUMS, ENCODER, ENCODER_REVISION

DIM = 322


def configuration(architecture: str) -> dict:
    if architecture not in CHECKSUMS:
        raise ValueError("Unknown generator")
    return dict(
        architecture=architecture, d=512, layers=8, heads=8, dropout=0.1,
        max_frames=1024, max_text=64, feature_dim=DIM, fps=25,
        feature_order=["body_6d", "left_hand_6d", "right_hand_6d", "jaw_6d", "expression"],
        feature_dims=[126, 90, 90, 6, 10], global_orientation=False,
        rotation_6d="first two columns, column-major", duration_input="frames",
        normalization={"mean_key": "mu", "std_key": "sd", "output": "prediction * sd + mu"},
        text_encoder=ENCODER, text_encoder_revision=ENCODER_REVISION,
        text_encoder_included=False, text_encoder_frozen=True,
    )


def text_modules(local_dir=None):
    """Resolve only the fixed T5 encoder or an explicitly supplied local copy."""
    if local_dir is not None:
        if not Path(local_dir).is_dir():
            raise FileNotFoundError(local_dir)
        options = dict(pretrained_model_name_or_path=str(local_dir), local_files_only=True)
    else:
        options = dict(pretrained_model_name_or_path=ENCODER, revision=ENCODER_REVISION, token=False)
    encoder = T5EncoderModel.from_pretrained(**options, use_safetensors=True)
    return encoder, AutoTokenizer.from_pretrained(**options)


def precision_context(device, bf16):
    if bf16:
        if device.type != "cuda" or not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 requires a compatible CUDA device")
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


class Generator(nn.Module):
    """Map English tokens to standardized motion. Use generate() for physical features."""

    def __init__(self, config, encoder):
        super().__init__()
        self.config = dict(config)
        self.ar = config["architecture"] == "autoregressive"
        if config["architecture"] not in CHECKSUMS or config["feature_dim"] != DIM:
            raise ValueError("Unsupported generator configuration")
        self.text = encoder.requires_grad_(False).eval()
        d = config["d"]
        self.mem = nn.Sequential(nn.Linear(encoder.config.d_model, d), nn.LayerNorm(d))
        if self.ar:
            self.inp = nn.Linear(DIM, d)
            self.pos = nn.Embedding(config["max_frames"], d)
            nn.init.normal_(self.pos.weight, std=0.02)
        else:
            self.query = nn.Embedding(config["max_frames"], d)
            nn.init.normal_(self.query.weight, std=0.02)
        layer = nn.TransformerDecoderLayer(
            d, config["heads"], 4 * d, config["dropout"], activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.dec = nn.TransformerDecoder(layer, config["layers"])
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, DIM)
        self.register_buffer("mu", torch.zeros(DIM))
        self.register_buffer("sd", torch.ones(DIM))

    def train(self, mode=True):
        super().train(mode)
        self.text.eval()
        return self

    def memory(self, ids, attention):
        # T5 runs in FP32 even when the decoder uses BF16.
        with torch.no_grad(), torch.autocast(ids.device.type, enabled=False):
            h = self.text(input_ids=ids, attention_mask=attention).last_hidden_state.float()
        return self.mem(h)

    def decode(self, memory, attention, valid, previous=None):
        n, length = valid.shape
        causal = None
        if self.ar:
            if previous is None:
                raise ValueError("Autoregressive decoding requires previous frames")
            q = self.inp(previous) + self.pos.weight[:length][None]
            causal = torch.ones(length, length, device=q.device, dtype=torch.bool).triu(1)
        else:
            q = self.query.weight[:length][None].expand(n, -1, -1)
        h = self.dec(q, memory, tgt_mask=causal, tgt_key_padding_mask=~valid,
                     memory_key_padding_mask=~attention.bool())
        return self.out(self.ln(h))

    def forward(self, ids, attention, valid, target=None, noise=0.0):
        """Teacher forcing in AR training. Target motion is standardized."""
        previous = None
        if self.ar:
            if target is None:
                raise ValueError("Provide standardized targets for teacher forcing")
            previous = torch.cat([torch.zeros_like(target[:, :1]), target[:, :-1]], dim=1)
            if noise:
                noninitial = torch.arange(target.size(1), device=target.device) > 0
                previous = previous + noise * torch.randn_like(previous) * noninitial[None, :, None]
        return self.decode(self.memory(ids, attention), attention, valid, previous)

    @torch.inference_mode()
    def generate(self, ids, attention, valid, bf16=False):
        """Return a padded batch of unnormalized 322-D features, without a motion prompt."""
        if self.training:
            raise RuntimeError("Call eval() before generation")
        n, length = valid.shape
        if not 1 <= length <= self.config["max_frames"]:
            raise ValueError("Motion length outside the configured range")
        if not self.ar:
            with precision_context(ids.device, bf16):
                pred = self(ids, attention, valid).float()
        else:
            memory = self.memory(ids, attention)
            # The initial standardized pose is zero, i.e. the training mean.
            previous = self.mu.new_zeros(n, 1, DIM)
            for t in range(length):
                with precision_context(ids.device, bf16):
                    frame = self.decode(memory, attention, valid[:, :t+1], previous)[:, -1:].float()
                previous = torch.cat([previous, frame], dim=1)
            pred = previous[:, 1:]
        return pred * self.sd + self.mu

    def save(self, path, step):
        """Save trainable parameters and normalization in the released format."""
        path = Path(path)
        state = {k: t.detach().cpu().contiguous() for k, t in self.state_dict().items()
                 if not k.startswith("text.")}
        meta = {"format": "pt", "config": json.dumps(dict(self.config, step=step), sort_keys=True)}
        tmp = path.with_name(path.name + ".tmp")
        save_file(state, tmp, metadata=meta)
        tmp.replace(path)

    @classmethod
    def load(cls, path, encoder):
        with safe_open(path, framework="pt", device="cpu") as f:
            cfg = json.loads(f.metadata()["config"])
        standard = configuration(cfg["architecture"])
        for key in ("text_encoder", "text_encoder_revision", "feature_order", "feature_dim", "fps"):
            if cfg[key] != standard[key]:
                raise ValueError(f"Unsupported checkpoint field {key}")
        model = cls(cfg, encoder)
        state = load_file(path, device="cpu")
        expected = {k for k in model.state_dict() if not k.startswith("text.")}
        if set(state) != expected:
            raise ValueError(f"Unexpected or missing tensors: {sorted(set(state) ^ expected)}")
        model.load_state_dict(state, strict=False)
        if not torch.isfinite(model.mu).all() or not torch.isfinite(model.sd).all() or (model.sd <= 0).any():
            raise ValueError("Invalid normalization statistics")
        return model.eval()


def encode(tokenizer, texts, max_text, device):
    if not texts or any(not text.strip() for text in texts):
        raise ValueError("Provide a nonempty English caption for each clip")
    return tokenizer(texts, padding=True, truncation=True, max_length=max_text,
                     return_tensors="pt").to(device)
