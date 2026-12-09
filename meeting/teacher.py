"""A frozen finished run whose answers a new run learns to follow (``MeetingConfig.distill``).

``affinity`` (meeting_x, teacher meeting_voice): on one-microphone sessions, at instants where one talker speaks,
how likely two instants are the same talker.  Query numbers differ between the two models, this does not, so
nothing has to be matched.  ``queries`` (meeting_m, teacher meeting_x): the same structure with another ASR
encoder; the student's queries are matched one-to-one to the teacher's and follow their activity and existence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from meeting.config import MeetingConfig
from meeting.model import MeetingModel


class Teacher:
    """The best weights of a run, frozen; reads the student's features and computes only what differs (its ASR states)."""

    def __init__(self, best: Path, device: str, student: MeetingConfig) -> None:
        weights = torch.load(best, map_location=device, weights_only=False)
        self.cfg = MeetingConfig(**weights["config"])
        if self.cfg.use_voice and self.cfg.voice != student.voice:
            raise ValueError(f"teacher voice {self.cfg.voice} differs from the student's {student.voice}")
        self.model = MeetingModel(self.cfg).to(device).eval().requires_grad_(False)
        self.model.load_state_dict(weights["model"])
        self.source = {"teacher": str(best), "teacher_step": weights["step"], "teacher_fingerprint": weights["fingerprint"]}
        self.asr = None
        if self.cfg.asr and self.cfg.asr != student.asr:
            from meeting.asr import AsrEncoder

            self.asr = AsrEncoder(self.cfg.asr, device)

    @torch.no_grad()
    def __call__(self, b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Last decoder layer on the inputs as given (nothing hidden): ``activity [B, Q, T]`` and ``exist [B, Q]`` logits."""
        asr = None
        if self.cfg.asr:
            if self.asr is None:
                asr = b.get("asr")
            else:
                ref = b["mask"].float().argmax(1)
                wave = b["audio"][torch.arange(len(ref), device=ref.device), ref]
                asr = self.asr(wave, b["mel"].shape[1])
        out = self.model(b["gcc"], b["mic_xy"], b["mask"], b["voice"], b["mel"], b["energy"], None, b.get("raw"), None, asr)
        last = out["layers"][-1]
        return {"activity": last["activity"].float(), "exist": last["exist"].float()}


def talker_share(activity: torch.Tensor, exist: torch.Tensor) -> torch.Tensor:
    """``[B, T, Q]``: which query an instant belongs to, as a distribution (speaking x existing, normalised)."""
    p = activity.sigmoid() * exist.sigmoid()[..., None]
    return (p / p.sum(1, keepdim=True).clamp_min(1e-6)).transpose(1, 2)


def affinity_loss(student: dict[str, torch.Tensor], teacher: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """BCE between the two models' "same talker" probabilities, over pairs of one-talker instants of one-microphone sessions.

    Twins and seats play no part on one microphone, so the teacher (voice only) is never asked what it cannot know.
    """
    keep = (batch["mask"].sum(1) == 1)[:, None] & (batch["activity"].sum(1) == 1)  # [B, T]
    if not bool(keep.any()):
        return student["activity"].sum() * 0.0
    # π·πᵀ is a probability, not a logit, so the BCE is written out by hand in float32 with autocast off:
    # F.binary_cross_entropy refuses to run under CUDA autocast (CPU autocast lets it through, so CPU tests miss it).
    losses = []
    with torch.autocast(device_type=student["activity"].device.type, enabled=False):
        for b in keep.any(1).nonzero().flatten().tolist():
            t = keep[b].nonzero().flatten()
            s = talker_share(student["activity"][b : b + 1, :, t].float(), student["exist"][b : b + 1].float())[0]
            with torch.no_grad():
                u = talker_share(teacher["activity"][b : b + 1, :, t].float(), teacher["exist"][b : b + 1].float())[0]
                target = (u @ u.T).clamp(0, 1)
            same = (s @ s.T).clamp(1e-4, 1 - 1e-4)
            losses.append(-(target * same.log() + (1 - target) * (1 - same).log()).mean())
    return torch.stack(losses).mean()


def query_loss(student: dict[str, torch.Tensor], teacher: dict[str, torch.Tensor]) -> torch.Tensor:
    """Each student query follows the teacher query it is matched to: activity and existence, as probabilities."""
    from scipy.optimize import linear_sum_assignment

    s_act, t_act = student["activity"], teacher["activity"].sigmoid()
    T = s_act.shape[-1]
    losses = []
    for b in range(len(s_act)):
        with torch.no_grad():
            cost = (F.softplus(-s_act[b]) @ t_act[b].T + F.softplus(s_act[b]) @ (1 - t_act[b]).T) / T  # [Qs, Qt]
            qs, qt = linear_sum_assignment(cost.float().nan_to_num(1e4, 1e4, -1e4).cpu().numpy())
        qs, qt = (torch.as_tensor(x, device=s_act.device) for x in (qs, qt))
        act = F.binary_cross_entropy_with_logits(s_act[b, qs], t_act[b, qt])
        ex = F.binary_cross_entropy_with_logits(student["exist"][b, qs], teacher["exist"][b, qt].sigmoid())
        losses.append(act + ex)
    return torch.stack(losses).mean()


def distill_loss(kind: str, output: dict[str, Any], teacher: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> torch.Tensor:
    last = output["layers"][-1]
    return affinity_loss(last, teacher, batch) if kind == "affinity" else query_loss(last, teacher)
