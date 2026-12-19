"""Group-weighted CE and paired alignment against an immutable CE snapshot."""

import copy

import torch
from torch.nn import functional as F


def reference(model):
    return copy.deepcopy(model).requires_grad_(False).eval()


def token_logp(logits, sid):
    return logits.float().log_softmax(-1).gather(-1, sid.long().unsqueeze(-1)).squeeze(-1)


def group_ce(logits, sid, weights=None):
    """weights = reciprocal reachable label count per group, zero for padded anchors."""
    nll = -token_logp(logits, sid).mean(-1)
    if weights is None:
        return nll.mean()
    return (nll * weights).sum() / weights.sum().clamp_min(1)


def pair_gap(model, history, anchor, win, lose, mode="prefix"):
    # Both alternatives share one stochastic encoder evaluation, and therefore
    # identical memory at the first divergence. BOS is internal to decode().
    mem = model.encode(**history)
    a = anchor.repeat(1, 2)
    sid = torch.cat((win, lose), 1)
    logits = model.decode(mem, a, sid[..., :2])
    good, bad = token_logp(logits, sid).chunk(2, dim=1)
    diff = win != lose
    first = diff.int().argmax(-1)
    level = torch.where(diff.any(-1), first + 1, 0)
    delta = good - bad
    if mode == "prefix":
        return delta.gather(-1, first[..., None]).squeeze(-1), level
    if mode == "full":
        return delta.sum(-1), level
    raise ValueError("expected prefix or full")


def alignment(ce, gap, ref_gap, level, beta=0.1, weight=0.1, fine_mass=None, kind="prefix", offset=0.5):
    """Return objective and per-level sums/counts for reduction across steps or ranks."""
    if beta <= 0 or weight < 0:
        raise ValueError("invalid scale")
    valid = level > 0
    margin = beta * (gap - ref_gap.detach())
    if kind == "margin":
        margin = gap - offset
        losses = F.relu(-margin)
    elif kind == "simpo":
        margin = beta * gap / 3 - offset
        losses = F.softplus(-margin)
    else:
        losses = F.softplus(-margin)
    indicator = (level[..., None] == torch.arange(1, 4, device=level.device)).reshape(-1, 3).float()
    total = losses.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)
    if fine_mass is not None:
        if not 0 < fine_mass < 1:
            raise ValueError("expected both strata")
        # The caller supplies a stratified batch containing both coarse and fine pairs.
        coarse = level == 1
        fine = level > 1
        torch._assert_async(coarse.any() & fine.any(), "missing coarse or fine stratum")
        total = (1 - fine_mass) * (losses * coarse).sum() / coarse.sum().clamp_min(1) + fine_mass * (
            losses * fine
        ).sum() / fine.sum().clamp_min(1)
    # Do not let BF16 round per-level totals. Keep gradients on the objective only.
    with torch.no_grad(), torch.autocast(device_type=margin.device.type, enabled=False):
        m = margin.float().flatten()
        stats = {
            "counts": indicator.sum(0),
            "loss_sum": losses.float().flatten() @ indicator,
            "win_sum": ((m > 0).float() + 0.5 * (m == 0)) @ indicator,
            "tie_sum": (m == 0).float() @ indicator,
            "margin_sum": m @ indicator,
        }
    return ce + weight * total, stats


def mixed_loss(
    model, ce, ref, pair_batch, mode="prefix", beta=0.1, weight=0.1, fine_mass=None, offset=0.5
):
    if mode == "ce-eq":
        return ce, {}
    if mode not in ("prefix", "full", "simpo", "margin"):
        raise ValueError("invalid comparison")
    likelihood = "prefix" if mode == "prefix" else "full"
    baseline = 0.0
    if mode in ("prefix", "full"):
        if ref is None or ref is model or ref.training or any(p.requires_grad for p in ref.parameters()):
            raise ValueError("expected a separately frozen reference model")
        with torch.no_grad():
            baseline, _ = pair_gap(ref, *pair_batch, likelihood)
    # Compare deterministic policy probabilities with gradients on. This
    # also preserves the CE-only RNG stream for equal-step continuations.
    training = model.training
    try:
        model.eval()
        gap, level = pair_gap(model, *pair_batch, likelihood)
    finally:
        model.train(training)
    return alignment(
        ce,
        gap.float(),
        torch.as_tensor(baseline, device=gap.device),
        level,
        beta,
        weight,
        fine_mass,
        mode,
        offset,
    )


def anchor_scores(model, pair_batch, anchor_sid):
    """One history pass, two preference paths plus up to 16 protected paths."""
    history, anchor, win, lose = pair_batch
    sid = torch.cat((win, lose, anchor_sid.long()), 1)
    training = model.training
    try:
        model.eval()
        mem = model.encode(**history)
        logits = model.decode(mem, anchor.expand(-1, sid.size(1)), sid[..., :2])
        lp = token_logp(logits, sid)
    finally:
        model.train(training)
    diff = win[:, 0] != lose[:, 0]
    first = diff.int().argmax(-1, keepdim=True)
    level = (first + 1) * diff.any(-1, keepdim=True)
    gap = (lp[:, 0] - lp[:, 1]).gather(1, first)
    return gap, level, lp[:, 2:].sum(-1)


def neighborhood_kl(scores, ref_scores, mask):
    """KL(reference || policy) on each eligible neighborhood, averaged over eligible pairs."""
    if mask.dtype != torch.bool or scores.shape != mask.shape or ref_scores.shape != mask.shape:
        raise ValueError("expected aligned [batch, neighbors]")
    eligible = mask.sum(-1) >= 2
    valid = mask & eligible[:, None]

    def normalized(x):
        logits = x.float().masked_fill(~valid, -torch.inf).masked_fill(~eligible[:, None], 0)
        return logits.log_softmax(-1).masked_fill(~valid, 0)

    ref = normalized(ref_scores.detach())
    policy = normalized(scores)
    kl = (ref.exp() * (ref - policy)).sum(-1)
    return kl.sum() / eligible.sum().clamp_min(1), eligible


def anchored_prefix_loss(
    model,
    ce,
    pair_batch,
    anchor_sid,
    mask,
    ref_scores,
    ref_gap,
    *,
    beta=0.1,
    weight=0.3,
    fine_mass=8167 / 95151,
    anchor_weight=0.1,
):
    """Stratified first-fork preference plus an independently weighted frozen-beam KL."""
    if anchor_weight < 0 or anchor_sid.shape != (*mask.shape, 3) or ref_gap.shape != (len(mask), 1):
        raise ValueError("invalid anchor contract")
    gap, level, scores = anchor_scores(model, pair_batch, anchor_sid.masked_fill(~mask[..., None], 0))
    loss, stats = alignment(ce, gap, ref_gap, level, beta, weight, fine_mass)
    kl, eligible = neighborhood_kl(scores, ref_scores, mask)
    stats.update(
        kl_sum=kl.detach() * eligible.sum(), kl_count=eligible.sum(), kl_skipped=(~eligible).sum()
    )
    return loss + anchor_weight * kl, stats
