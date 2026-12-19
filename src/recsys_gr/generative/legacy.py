"""Two-layer Transformer encoder/decoder with the same causal anchors as M3."""

import torch
from torch import nn

from ..dense.model import SASRecEncoder
from .model import Generator, Memory


class Legacy(Generator):
    def __init__(self, d=256, heads=4, inner=768, max_len=100, dropout=0.1, **kwargs):
        super().__init__(d=d, heads=heads, inner=inner, max_len=max_len, dropout=dropout, **kwargs)
        self.encoder = SASRecEncoder(d, heads, 2, max_len, dropout)
        self.kv = nn.Identity()
        self.blocks = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d, heads, inner, dropout, batch_first=True), 2
        )

    def memory(self, h, valid):
        return Memory((h,), valid)

    def decode(self, memory, anchor, prefix):
        b, r, t = prefix.shape
        h = memory.kv[0]
        bos = self.bos.view(1, 1, 1, -1).expand(b, r, 1, -1)
        past = self.prev(prefix.long() + self.levels[:t] * self.k)
        x = torch.cat((bos, past), 2) + self.level(self.levels[: t + 1])
        # Block-diagonal causal interactions without copying B*beam memory.
        index = torch.arange(r * (t + 1), device=h.device)
        block = index // (t + 1)
        causal = (block[:, None] != block[None, :]) | (index[:, None] < index[None, :])
        left = anchor.repeat_interleave(t + 1, dim=1)
        mask = (torch.arange(h.shape[1], device=h.device) > left[:, :, None]) | ~memory.valid[:, None]
        y = self.blocks(
            x.flatten(1, 2),
            h,
            tgt_mask=causal,
            tgt_is_causal=False,
            memory_mask=mask.repeat_interleave(self.heads, 0),
        )
        return self.output(y.reshape(b, r, t + 1, -1)).float()


def make_model(legacy=False):
    return Legacy() if legacy else Generator()
