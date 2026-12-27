"""Inference module for the frozen 3D translator distributed with the motion data."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from safetensors.torch import load_model
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

FEATURES = 322
MAX_FRAMES = 1024


def validate(track):
    track = np.asarray(track, dtype=np.float32)
    if track.ndim != 2 or track.shape[1] != FEATURES or not len(track):
        raise ValueError("Expected a nonempty motion with shape (T, 322)")
    if not np.isfinite(track).all():
        raise ValueError("The motion contains non-finite data")
    return track


class MotionEncoder(nn.Module):
    def __init__(self, din, d, layers, heads, max_len):
        super().__init__()
        self.inp = nn.Linear(din, d)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4*d, 0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, mask):
        steps = torch.arange(x.shape[1], device=x.device)
        h = self.inp(x) + self.pos(steps)[None]
        return self.norm(self.enc(h, src_key_padding_mask=~mask))


class Translator(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = config['motion']
        self.enc = MotionEncoder(**c)
        self.register_buffer('mu', torch.zeros(c['din']))
        self.register_buffer('sd', torch.ones(c['din']))
        self.t5 = T5ForConditionalGeneration(T5Config.from_dict(config['text']))
        self.proj = nn.Linear(c['d'], self.t5.config.d_model)
        self.tokenizer = None

    @classmethod
    def load(cls, folder, device=None):
        folder = Path(folder)
        config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        if config.get('format') != 'smplx-asl-translator-v1':
            raise ValueError("Unknown model configuration")
        model = cls(config)
        load_model(model, str(folder / 'model.safetensors'), strict=True, device='cpu')
        model.tokenizer = AutoTokenizer.from_pretrained(folder / 'tokenizer', local_files_only=True)
        return model.to(device or ('cuda' if torch.cuda.is_available() else 'cpu')).eval()

    def _encode(self, motions):
        if not len(motions):
            raise ValueError("Provide at least one motion")
        tracks = [torch.from_numpy(np.ascontiguousarray(validate(a)[:MAX_FRAMES])) for a in motions]
        x = nn.utils.rnn.pad_sequence(tracks, batch_first=True).to(self.mu.device)
        lengths = torch.tensor([len(t) for t in tracks], device=x.device)
        mask = torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None]
        x = x.repeat(1, 1, self.mu.numel() // FEATURES)
        h = self.proj(self.enc((x - self.mu) / self.sd, mask))
        out = self.t5.encoder(inputs_embeds=h, attention_mask=mask.long())
        return out.last_hidden_state, mask.long()

    @torch.inference_mode()
    def translate(self, motions, beams=4, max_new_tokens=64):
        """Return one English translation for each input matrix."""
        h, mask = self._encode(motions)
        y = self.t5.generate(encoder_outputs=BaseModelOutput(last_hidden_state=h),
                             attention_mask=mask, num_beams=beams, max_new_tokens=max_new_tokens)
        return self.tokenizer.batch_decode(y, skip_special_tokens=True)

    @torch.inference_mode()
    def score(self, motions, captions):
        """Return a motion-by-caption array of summed log probabilities, including EOS."""
        if not captions or any(not isinstance(c, str) or not c.strip() for c in captions):
            raise ValueError("Provide nonempty English candidates")
        h, mask = self._encode(motions)
        y = self.tokenizer(captions, padding=True, return_tensors='pt').to(h.device)
        labels = y.input_ids.masked_fill(y.attention_mask == 0, -100).repeat(len(motions), 1)
        output = BaseModelOutput(last_hidden_state=h.repeat_interleave(len(captions), dim=0))
        logits = self.t5(encoder_outputs=output, attention_mask=mask.repeat_interleave(
            len(captions), dim=0), labels=labels).logits
        losses = nn.functional.cross_entropy(logits.transpose(1, 2), labels, reduction='none')
        return -losses.double().sum(1).reshape(len(motions), len(captions)).cpu().numpy()

    @torch.inference_mode()
    def contrast(self, motions, captions):
        """Score adjacent A,B pairs, returning one log p(A) - log p(B) per motion."""
        if len(motions) != len(captions) or len(captions) % 2:
            raise ValueError("Supply one caption per motion in adjacent pairs")
        h, mask = self._encode(motions)
        y = self.tokenizer(captions, padding=True, return_tensors="pt").to(h.device)
        labels = y.input_ids.masked_fill(y.attention_mask == 0, -100)
        labels = labels.reshape(-1, 2, labels.size(1)).repeat(1, 2, 1).flatten(0, 1)
        output = BaseModelOutput(last_hidden_state=h.repeat_interleave(2, dim=0))
        logits = self.t5(encoder_outputs=output, attention_mask=mask.repeat_interleave(2, dim=0),
                         labels=labels).logits
        loss = nn.functional.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
        scores = -loss.double().sum(1).view(-1, 2, 2)
        return (scores[:, :, 0] - scores[:, :, 1]).cpu().numpy()
