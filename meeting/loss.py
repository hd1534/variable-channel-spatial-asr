"""Losses: match queries to talkers, then ask for existence, activity and place.

The hidden-microphone loss asks which delay pattern the reference microphone and
one that was not given have at this instant, from the position tokens and that
microphone's offset alone (after wav2vec 2.0: pick the true one among distractors
of the same recording).  Distractors are instants at which *another* talker
speaks, and every pattern has the recording's mean removed: a plain cosine is
already 0.86 for the mean pattern alone, so it can fall without any knowledge of
where the talker is.  Targets hold no magnitude.  The share picked correctly is
reported next to the same score for copying the nearest given microphone.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from meeting.config import MeetingConfig
from meeting.model import PAIRS, MeetingModel, pair_offsets

DISTANCE_EDGES = (0.4, 5.0)
NO_TALKER_WEIGHT = 1.0
"""Eight queries for two to six talkers are balanced, so the usual down-weighting would only bias the count upward."""


def azimuth_targets(xy: torch.Tensor, n: int) -> torch.Tensor:
    """Soft azimuth labels (about 10 degrees wide) of positions ``[..., 2]``."""
    az = torch.atan2(xy[..., 1], xy[..., 0])
    centres = -math.pi + (torch.arange(n, device=xy.device) + 0.5) * 2 * math.pi / n
    logits = torch.cos(az[..., None] - centres) / math.radians(10.0) ** 2
    return logits.softmax(-1)


def distance_targets(xy: torch.Tensor, n: int) -> torch.Tensor:
    lo, hi = (math.log(v) for v in DISTANCE_EDGES)
    return (((xy.norm(dim=-1).clamp(*DISTANCE_EDGES).log() - lo) / (hi - lo)) * n).long().clamp(0, n - 1)


def match(layer: dict[str, torch.Tensor], activity: torch.Tensor, present: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """``(queries, talkers)`` per recording, the cheapest one-to-one assignment."""
    from scipy.optimize import linear_sum_assignment

    out = []
    with torch.no_grad():
        for b in range(len(activity)):
            talkers = present[b].nonzero().flatten()
            logit, y = layer["activity"][b], activity[b, talkers].float()
            T = logit.shape[-1]
            bce = (F.softplus(-logit) @ y.T + F.softplus(logit) @ (1 - y).T) / T
            p = logit.sigmoid()
            dice = 1 - 2 * (p @ y.T) / (p.sum(1, keepdim=True) + y.sum(1)[None] + 1e-6)
            cost = 2 * bce + 2 * dice - layer["exist"][b].sigmoid()[:, None]
            # a broken recording must not end the run: its loss is not finite, so the step is skipped and counted
            q, t = linear_sum_assignment(cost.float().nan_to_num(1e4, 1e4, -1e4).cpu().numpy())
            out.append((torch.as_tensor(q, device=logit.device), talkers[torch.as_tensor(t, device=logit.device)]))
    return out


def talker_loss(output: dict[str, Any], batch: dict[str, torch.Tensor], cfg: MeetingConfig) -> tuple[torch.Tensor, dict[str, float]]:
    activity, present, xy = batch["activity"], batch["present"], batch["xy"]
    multi = batch["mask"].sum(1) >= 2
    total = activity.new_zeros((), dtype=torch.float32)
    stats: dict[str, float] = {}
    for layer in output["layers"]:
        pairs = match(layer, activity, present)
        exist_t = torch.zeros_like(layer["exist"])
        b_idx = torch.cat([torch.full_like(q, b) for b, (q, _) in enumerate(pairs)])
        q_idx, t_idx = (torch.cat([p[k] for p in pairs]) for k in (0, 1))
        exist_t[b_idx, q_idx] = 1.0
        weight = torch.where(exist_t > 0, torch.ones_like(exist_t), torch.full_like(exist_t, NO_TALKER_WEIGHT))
        exist = (F.binary_cross_entropy_with_logits(layer["exist"], exist_t, reduction="none") * weight).sum() / weight.sum()
        logit, y = layer["activity"][b_idx, q_idx], activity[b_idx, t_idx].float()
        bce = F.binary_cross_entropy_with_logits(logit, y)
        p = logit.sigmoid()
        dice = (1 - (2 * (p * y).sum(1) + 1) / (p.sum(1) + y.sum(1) + 1)).mean()
        loss = exist + 2 * bce + dice
        stats = {"exist": float(exist.detach()), "activity": float(bce.detach()), "dice": float(dice.detach())}
        spatial = multi[b_idx]
        if cfg.use_space and bool(spatial.any()):
            place = xy[b_idx, t_idx][spatial]
            az = F.cross_entropy(layer["azimuth"][b_idx, q_idx][spatial], azimuth_targets(place, cfg.n_azimuth))
            dist = F.cross_entropy(layer["distance"][b_idx, q_idx][spatial], distance_targets(place, cfg.n_distance))
            loss = loss + 0.3 * az + 0.1 * dist
            stats.update(azimuth=float(az.detach()), distance=float(dist.detach()))
        total = total + loss
    return total / len(output["layers"]), stats


def token_azimuth_loss(output: dict[str, Any], batch: dict[str, torch.Tensor], cfg: MeetingConfig) -> torch.Tensor:
    """Where the one talker of this instant is, read from the position token alone."""
    alone = (batch["activity"].sum(1) == 1) & (batch["mask"].sum(1) >= 2)[:, None]
    if not cfg.use_space or not bool(alone.any()):
        return output["token_azimuth"].sum() * 0.0
    return F.cross_entropy(output["token_azimuth"][alone], azimuth_targets(batch["token_xy"][alone], cfg.n_azimuth))


def contrast_loss(output: dict[str, Any], batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Instants of one talker against the talkers' mean embeddings of the same recording."""
    e, act = output["frame_embedding"], batch["activity"].float()
    alone = batch["activity"].sum(1) == 1
    weight = act * alone[:, None].float()
    centre = F.normalize(torch.einsum("bnt,btd->bnd", weight, e), dim=-1)
    logits = torch.einsum("btd,bnd->btn", e, centre) * 10.0
    logits = logits.masked_fill(weight.sum(-1)[:, None] < 1, -1e4)
    target = act.argmax(1)
    if not bool(alone.any()):
        return e.sum() * 0.0
    return F.cross_entropy(logits[alone], target[alone])


def hidden_mic_loss(model: MeetingModel, output: dict[str, Any], batch: dict[str, torch.Tensor], gcc: torch.Tensor,
                    cfg: MeetingConfig, anchors: int = 64) -> tuple[torch.Tensor, dict[str, float]]:
    """Cross-entropy of picking the true pattern among ``mic_negatives`` of other talkers.

    Random guessing picks ``1 / (1 + K)``; one fixed pattern for everybody can be right for all instants of
    one talker, so its share can reach that talker's part of the speech, but not beyond."""
    mic_xy, masks = batch["mic_xy"], batch["mask"].cpu().numpy()
    losses, hits, copies = [], [], []
    for b, m in enumerate(masks):
        given, rest = np.flatnonzero(m), np.flatnonzero(~m)
        if len(given) < 2 or len(rest) == 0:
            continue  # one microphone cannot know a direction
        alone = (batch["activity"][b].sum(0) == 1).nonzero().flatten()
        who = batch["activity"][b][:, alone].float().argmax(0)
        if len(torch.unique(who)) < 2:
            continue
        ref, hid = int(given[0]), int(rest[torch.randint(len(rest), ()).item()])
        near = min((int(g) for g in given[1:]), key=lambda g: (mic_xy[b, g] - mic_xy[b, hid]).norm().item())
        pattern = gcc[b, PAIRS.index((ref, hid)), alone]
        mean = pattern.mean(0, keepdim=True)
        target = F.normalize(pattern - mean, dim=-1)
        pick = torch.randperm(len(alone), device=gcc.device)[:anchors]
        other = (who[None, :] != who[pick][:, None]).float()
        wrong = torch.multinomial(other, cfg.mic_negatives, replacement=True)
        choices = torch.cat([target[pick][:, None], target[wrong]], dim=1)  # [anchors, 1 + K, L], the true one first
        offset = pair_offsets(mic_xy[b : b + 1])[:, PAIRS.index((ref, hid))]
        guess = model.predict_hidden_mic(output["position_tokens"][b : b + 1, alone[pick]], offset)[0]
        logits = torch.einsum("ad,akd->ak", F.normalize(guess, dim=-1), choices) / cfg.mic_temperature
        losses.append(F.cross_entropy(logits, torch.zeros(len(pick), dtype=torch.long, device=gcc.device)))
        hits.append((logits.argmax(1) == 0).float().mean())
        copied = gcc[b, PAIRS.index((ref, near)), alone]
        copied = F.normalize(copied - copied.mean(0, keepdim=True), dim=-1)[pick]
        copies.append((torch.einsum("ad,akd->ak", copied, choices).argmax(1) == 0).float().mean())
    if not losses:
        return output["position_tokens"].sum() * 0.0, {}
    return torch.stack(losses).mean(), {"mic_acc": float(torch.stack(hits).mean()),
                                        "mic_copy_acc": float(torch.stack(copies).mean())}


def voice_hiding(mask: torch.Tensor, T: int, cfg: MeetingConfig, clean: torch.Tensor | None = None) -> torch.Tensor:
    """Which voice tokens to hide, ``[B, T]``.  Never with one microphone, where only the voice is left."""
    hide = torch.zeros(len(mask), T, dtype=torch.bool, device=mask.device)
    for b in ((mask.sum(1) >= 2) if clean is None else (mask.sum(1) >= 2) & ~clean).nonzero().flatten().tolist():
        if torch.rand(()).item() < cfg.voice_full_mask_prob:
            hide[b] = True
            continue
        while cfg.voice_span_mask > 0 and hide[b].float().mean().item() < cfg.voice_span_mask:
            length = int(torch.randint(4, 25, ()))  # 0.5-3 s
            start = int(torch.randint(0, max(1, T - length + 1), ()))
            hide[b, start : start + length] = True
    return hide


def raw_hiding(mask: torch.Tensor, T: int, cfg: MeetingConfig, clean: torch.Tensor) -> dict[str, torch.Tensor]:
    """Which raw features to take away, per kind ``[B, T]``; never in a clean session."""
    out = {}
    for kind, rate in (("phase", cfg.drop_phase), ("difference", cfg.drop_difference), ("level", cfg.drop_level)):
        gone = (torch.rand(len(mask), device=mask.device) < rate) & ~clean
        out[kind] = gone[:, None].expand(-1, T)
    return out
