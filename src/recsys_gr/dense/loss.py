"""One shared with-replacement sample per optimization step."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SampledSoftmaxLogQLoss(nn.Module):
    def __init__(self, logq, negatives=1024, temperature=0.07):
        super().__init__()
        logq = torch.as_tensor(logq, dtype=torch.float32)
        if (
            logq.ndim != 1
            or negatives < 1
            or temperature <= 0
            or not torch.isfinite(logq).all()
            or not torch.isclose(logq.exp().sum(), logq.new_tensor(1.0), atol=1e-6)
        ):
            raise ValueError("invalid sampling configuration")
        self.register_buffer("logq", logq)
        self.register_buffer("prob", logq.exp())
        self.negatives = negatives
        self.temperature = temperature

    def sample(self):
        return torch.multinomial(self.prob, self.negatives, replacement=True)

    def forward(self, query, targets, positive, draws, negative, hard_ids=None, hard_vectors=None):
        """[G,P] targets have -1 padding. Each row has at least one reachable label."""
        pos = (query[:, None] * positive).sum(-1) / self.temperature
        neg = (query @ negative.T).float() / self.temperature
        neg = neg - self.logq[draws] - math.log(len(draws))
        # Do not resample collisions or deduplicate repeated draws. Denominator
        # estimates the mass outside the *whole* true set with the original M.
        collision = (targets[:, :, None] == draws).any(1)
        if hard_ids is not None:
            # Count a deterministic exposure once, excluding its sampled copies.
            collision |= draws == hard_ids[:, None]
            hard = (query * hard_vectors).sum(-1) / self.temperature
            invalid = (hard_ids < 0) | (targets == hard_ids[:, None]).any(1)
            neg = torch.cat([neg, hard.masked_fill(invalid, -torch.inf)[:, None]], 1)
        neg[:, : len(draws)] = neg[:, : len(draws)].masked_fill(collision, -torch.inf)
        # Avoid undefined logsumexp gradients even on an all-collision row.
        mass = torch.logsumexp(neg.clamp_min(torch.finfo(neg.dtype).min), dim=1)
        loss = F.softplus(mass[:, None] - pos)
        keep = targets >= 0
        return ((loss * keep).sum(1) / keep.sum(1).clamp_min(1)).mean()
