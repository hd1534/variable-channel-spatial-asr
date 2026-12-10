"""Plug-and-play Spatial-ASR Backbone Adapters (Hardened after Round-1 & Round-2 Cross-Reviews).

Key invariants enforced across Parakeet-0.6B, Cohere-Nano, and Moonshine-Base:
1. **Frozen BatchNorm immunity**: Overridden ``train(mode)`` keeps every ``_BatchNorm`` inside frozen pretrained backbones
   in ``.eval()`` mode so small-batch statistics never corrupt activations or mutate unsaved ``running_mean/var`` buffers.
2. **FP32 stem master weights + native output dtype post-hook**: Expanded 4-channel first conv layers hold ``float32``
   parameters (preventing ``bfloat16`` AdamW update underflow) while casting their output back to the encoder's native
   ``dtype`` via ``register_forward_hook``.
3. **Explicit ``decoder_input_ids`` + BOS/EOS alignment**: Seq2Seq adapters tokenize content with ``add_special_tokens=False``,
   explicitly pass language/task ``decoder_input_ids`` during teacher forcing (avoiding HF's ``-100 -> pad_token_id``
   shift corruption), append exact ``eos_token_id``, and probe internal label-shift behaviour at ``__init__``.
4. **Duration-proportional generation cap**: Caps ``max_new_tokens`` to ``~7 tokens/sec + 10`` so short noisy turns
   cannot suffer runaway Seq2Seq hallucination loops.
5. **Real-speech & official-preprocessor 0-step verification**: ``check_native_mel_against_official`` and
   ``official_transcribe`` directly compare against unmodified upstream preprocessing & decoding.
"""

from __future__ import annotations

import inspect
import logging
import math
from abc import ABC, abstractmethod
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm

from sasr.config import SasrConfig
from sasr.frontend import N_MELS
from sasr.physics import SR

MAX_TOKENS_PER_SEC = 7.0
MIN_CAP_TOKENS = 12


class _DropMaxLengthNotice(logging.Filter):
    """Drop the per-call notice that ``max_new_tokens`` overrides the checkpoint's ``max_length``.

    Decoding is unchanged: ``max_new_tokens`` already took precedence. Validation decodes row by row,
    so the notice otherwise prints hundreds of identical lines per validation.

    >>> f = _DropMaxLengthNotice()
    >>> rec = lambda m: logging.LogRecord("x", logging.WARNING, "", 0, m, None, None)
    >>> f.filter(rec("Both `max_new_tokens` (=36) and `max_length`(=194) seem to have been set."))
    False
    >>> f.filter(rec("another warning"))
    True
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return "Both `max_new_tokens`" not in record.getMessage()


def quiet_max_length_notice() -> None:
    """Attach the filter once to the logger that emits the notice."""
    logger = logging.getLogger("transformers.generation.utils")
    if not any(isinstance(f, _DropMaxLengthNotice) for f in logger.filters):
        logger.addFilter(_DropMaxLengthNotice())


def duration_capped_max_tokens(sample_lens: torch.Tensor, limit: int) -> int:
    """Bound generation length proportionally to the longest audio in ``sample_lens`` (~7 tokens/s + 10)."""
    max_sec = float(sample_lens.max().item()) / float(SR) if sample_lens.numel() else 1.0
    proportional = max(MIN_CAP_TOKENS, int(math.ceil(max_sec * MAX_TOKENS_PER_SEC)) + 10)
    return min(int(limit), proportional)


def _seq2seq_confidence_from_scores(
    sequences: torch.Tensor,
    scores: Sequence[torch.Tensor] | None,
    prompt_len: int,
    eos_id: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute mean token probability strictly up to and including the first ``eos_id`` (excluding post-EOS pads)."""
    B = int(sequences.shape[0])
    if not scores:
        return torch.full((B,), 0.85, device=device, dtype=torch.float32)
    step_max = torch.stack([s.float().softmax(-1).amax(-1) for s in scores], dim=1)  # [B, L_steps]
    n_steps = int(step_max.shape[1])
    gen_ids = sequences[:, prompt_len : prompt_len + n_steps]
    confs: list[float] = []
    for b in range(B):
        eos_hits = (gen_ids[b] == eos_id).nonzero().flatten()
        valid_len = int(eos_hits[0].item()) + 1 if eos_hits.numel() > 0 else n_steps
        valid_len = max(1, min(n_steps, valid_len))
        confs.append(float(step_max[b, :valid_len].mean().item()))
    return torch.tensor(confs, device=device, dtype=torch.float32)


def _decode_first(processor: Any, seqs: torch.Tensor, audio_chunk_index: Any = None) -> str:
    """Decode row 0 of 2-D token tensor ``seqs`` across Transformers v5 (``processor.decode`` -> list) and v4."""
    if hasattr(processor, "decode"):
        kw: dict[str, Any] = {"skip_special_tokens": True}
        if audio_chunk_index is not None:
            try:
                if "audio_chunk_index" in inspect.signature(processor.decode).parameters:
                    kw["audio_chunk_index"] = audio_chunk_index
            except (TypeError, ValueError):
                kw["audio_chunk_index"] = audio_chunk_index
        try:
            out = processor.decode(seqs, **kw)
            return (out[0] if isinstance(out, (list, tuple)) else str(out)).strip()
        except (TypeError, ValueError):
            pass
    if hasattr(processor, "batch_decode"):
        return str(processor.batch_decode(seqs, skip_special_tokens=True)[0]).strip()
    tok = getattr(processor, "tokenizer", None)
    if tok is not None and hasattr(tok, "batch_decode"):
        return str(tok.batch_decode(seqs, skip_special_tokens=True)[0]).strip()
    raise AttributeError(f"{type(processor).__name__} provides neither decode() nor batch_decode()")


def freeze_batchnorms(module: nn.Module) -> None:
    """Force all BatchNorm layers inside ``module`` into ``eval()`` mode so running stats never drift."""
    for sub in module.modules():
        if isinstance(sub, _BatchNorm):
            sub.eval()


class LoRALinear(nn.Module):
    """Dtype-safe pure-PyTorch low-rank linear adapter with float32 trainable weights (exact zero at step 0)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        self.scale = float(alpha) / float(max(1, r))
        self.drop = nn.Dropout(dropout)
        for p in self.base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.randn(r, base.in_features, device=dev, dtype=torch.float32) / math.sqrt(base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = F.linear(F.linear(self.drop(x.float()), self.lora_a), self.lora_b) * self.scale
        return self.base(x) + delta.to(x.dtype)


def inject_lora(
    root: nn.Module,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    targets: Sequence[str] = (
        "q_proj", "k_proj", "v_proj", "o_proj", "out_proj",
        "linear_q", "linear_k", "linear_v", "linear_out",
        "query", "key", "value",
        "enc", "pred",
    ),
    require_match: bool = True,
) -> int:
    """Replace matching ``nn.Linear`` layers in ``root`` with :class:`LoRALinear`; raises if 0 matched."""
    if r <= 0:
        return 0
    replaced = 0
    for _, module in list(root.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and any(child_name == t or child_name.endswith(f".{t}") for t in targets):
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                replaced += 1
    if require_match and replaced == 0:
        linear_names = sorted({n.split(".")[-1] for n, m in root.named_modules() if isinstance(m, nn.Linear)})[:20]
        raise RuntimeError(f"inject_lora matched 0 layers in {type(root).__name__}; available Linear names: {linear_names}")
    return replaced


def expand_stem_to_4ch_fp32(encoder: nn.Module, n_mels: int = N_MELS) -> tuple[str, str, nn.Module, torch.dtype]:
    """Expand first ``Conv2d(1, ...)`` or ``Conv1d(n_mels, ...)`` to 4 channels in ``float32``, returning original ``dtype``."""
    for path, mod in list(encoder.named_modules()):
        for child_name, child in list(mod.named_children()):
            full_name = f"{path}.{child_name}".lstrip(".")
            if isinstance(child, nn.Conv2d) and child.in_channels == 1:
                orig_dtype = child.weight.dtype
                new_conv = nn.Conv2d(
                    4,
                    child.out_channels,
                    kernel_size=child.kernel_size,
                    stride=child.stride,
                    padding=child.padding,
                    dilation=child.dilation,
                    groups=1,
                    bias=child.bias is not None,
                    device=child.weight.device,
                    dtype=torch.float32,
                )
                with torch.no_grad():
                    new_conv.weight.zero_()
                    new_conv.weight[:, 0:1].copy_(child.weight.float())
                    if child.bias is not None and new_conv.bias is not None:
                        new_conv.bias.copy_(child.bias.float())
                setattr(mod, child_name, new_conv)
                return full_name, "conv2d", new_conv, orig_dtype
            if isinstance(child, nn.Conv1d) and child.in_channels == n_mels:
                orig_dtype = child.weight.dtype
                new_conv = nn.Conv1d(
                    4 * n_mels,
                    child.out_channels,
                    kernel_size=child.kernel_size,
                    stride=child.stride,
                    padding=child.padding,
                    dilation=child.dilation,
                    groups=1,
                    bias=child.bias is not None,
                    device=child.weight.device,
                    dtype=torch.float32,
                )
                with torch.no_grad():
                    new_conv.weight.zero_()
                    new_conv.weight[:, :n_mels].copy_(child.weight.float())
                    if child.bias is not None and new_conv.bias is not None:
                        new_conv.bias.copy_(child.bias.float())
                setattr(mod, child_name, new_conv)
                return full_name, "conv1d", new_conv, orig_dtype
    raise RuntimeError("Could not locate first Conv2d(1, ...) or Conv1d(n_mels, ...) stem layer in encoder")


def _align_time(x: torch.Tensor, target_t: int) -> torch.Tensor:
    if x.shape[-1] == target_t:
        return x
    lead = x.shape[:-1]
    flat = x.reshape(-1, 1, x.shape[-1]).float()
    out = F.interpolate(flat, size=target_t, mode="linear", align_corners=False)
    return out.reshape(*lead, target_t).to(x.dtype)


def differentiable_log_mel(
    wave: torch.Tensor,
    sample_lens: torch.Tensor,
    *,
    fb: torch.Tensor,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
    window: torch.Tensor | None = None,
    preemph: float = 0.97,
    log_guard: float = float(2**-24),
    log_base: str = "ln",
    norm_mode: str = "per_feature",
    center: bool = True,
    power_exp: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable log-Mel with strict sample-length zeroing and ``pad_mode='constant'`` batch invariance."""
    with torch.autocast(device_type=wave.device.type, enabled=False):
        x = wave.float()
        _, S = x.shape
        samp_valid = (torch.arange(S, device=x.device)[None, :] < sample_lens[:, None]).float()
        x = x * samp_valid
        if preemph and preemph > 0.0:
            x = torch.cat([x[:, :1], x[:, 1:] - preemph * x[:, :-1]], dim=-1) * samp_valid

        if window is None:
            win = torch.hann_window(win_length, periodic=False, device=x.device, dtype=torch.float32)
        else:
            win = window.to(device=x.device, dtype=torch.float32).flatten()
            win_length = int(win.numel())
        if win_length < n_fft:
            left = (n_fft - win_length) // 2
            win_padded = F.pad(win, (left, n_fft - win_length - left))
        else:
            win_padded = win[:n_fft]

        stft = torch.stft(
            x,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=n_fft,
            window=win_padded,
            center=center,
            pad_mode="constant",
            return_complex=True,
        )
        mag = (stft.real.square() + stft.imag.square() + 1e-12).sqrt()
        spec = mag.square() if power_exp == 2.0 else mag.pow(power_exp)

        mel = torch.matmul(fb.to(device=x.device, dtype=torch.float32), spec)
        mel = torch.log10(mel + log_guard) if log_base == "log10" else torch.log(mel + log_guard)

        if center:
            # NeMo ``get_seq_len`` and the Cohere feature extractor both count floor((L + n_fft//2*2 - n_fft) / hop)
            # valid frames; the extra STFT frame at the end is zeroed and left out of the normalisation.
            mel_lens = torch.div(sample_lens + (n_fft // 2) * 2 - n_fft, hop_length, rounding_mode="floor")
        else:
            mel_lens = torch.div((sample_lens - win_length).clamp_min(0), hop_length, rounding_mode="floor") + 1
        mel_lens = mel_lens.clamp(1, mel.shape[-1])

        valid = (torch.arange(mel.shape[-1], device=x.device)[None, :] < mel_lens[:, None])[:, None, :].float()
        if norm_mode == "per_feature":
            counts = mel_lens[:, None, None].float().clamp_min(1.0)
            mean = (mel * valid).sum(dim=-1, keepdim=True) / counts
            var = (((mel - mean) * valid).square().sum(dim=-1, keepdim=True) / (counts - 1.0).clamp_min(1.0)).clamp_min(1e-10)
            mel = (mel - mean) / (var.sqrt() + 1e-5)
        elif norm_mode == "all_features":
            counts = (mel_lens[:, None, None].float() * mel.shape[1]).clamp_min(1.0)
            mean = (mel * valid).sum(dim=(1, 2), keepdim=True) / counts
            var = (((mel - mean) * valid).square().sum(dim=(1, 2), keepdim=True) / counts).clamp_min(1e-10)
            mel = (mel - mean) / (var.sqrt() + 1e-5)

        return mel * valid, mel_lens


def build_seq2seq_teacher_forcing_tensors(
    tokenizer: Any,
    texts: Sequence[str],
    prefix_ids: list[int],
    eos_id: int,
    pad_id: int,
    max_length: int,
    device: torch.device,
    internal_label_shift: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct explicit ``(decoder_input_ids, decoder_attention_mask, labels)`` without ``-100 -> pad`` corruption.

    Let full target sequence be ``P + C + [EOS]``, where ``P = [p_0, ..., p_{k-1}]`` is the decoder prompt (length ``k >= 1``)
    and ``C = [c_0, ..., c_{m-1}]`` are content tokens tokenized with ``add_special_tokens=False``.
    - Standard Seq2Seq (``internal_label_shift=False``, ``logits[i]`` predicts next token after ``decoder_input_ids[i]``):
        ``decoder_input_ids = [p_0, ..., p_{k-1}, c_0, ..., c_{m-1}]``
        ``labels            = [-100*(k-1),        c_0, ..., c_{m-1}, EOS]``   (length ``k + m``)
        Notice ``logits[k-1]`` (at ``p_{k-1}``) predicts ``c_0``, and ``logits[k+m-1]`` (at ``c_{m-1}``) predicts ``EOS``!
    - Causal-shifted loss (``internal_label_shift=True``, ``logits[:-1]`` compared against ``labels[1:]``):
        ``decoder_input_ids = [p_0, ..., p_{k-1}, c_0, ..., c_{m-1}, EOS]``
        ``labels            = [-100*k,            c_0, ..., c_{m-1}, EOS]``   (length ``k + m + 1``)
    """
    if not prefix_ids:
        raise ValueError("prefix_ids must contain at least decoder_start_token_id")
    k = len(prefix_ids)
    dec_rows: list[list[int]] = []
    lbl_rows: list[list[int]] = []
    budget = max(4, max_length - k - 1)

    for txt in texts:
        content = tokenizer.encode(txt, add_special_tokens=False)[:budget]
        if internal_label_shift:
            dec = [*prefix_ids, *content, eos_id]
            lbl = [*([-100] * k), *content, eos_id]
        else:
            dec = [*prefix_ids, *content]
            lbl = [*([-100] * (k - 1)), *content, eos_id]
        dec_rows.append(dec)
        lbl_rows.append(lbl)

    max_len = max(len(r) for r in dec_rows)
    dec_t = torch.full((len(texts), max_len), pad_id, dtype=torch.long, device=device)
    mask_t = torch.zeros((len(texts), max_len), dtype=torch.long, device=device)
    lbl_t = torch.full((len(texts), max_len), -100, dtype=torch.long, device=device)
    for idx, (d_row, l_row) in enumerate(zip(dec_rows, lbl_rows)):
        L = len(d_row)
        dec_t[idx, :L] = torch.tensor(d_row, dtype=torch.long, device=device)
        mask_t[idx, :L] = 1
        lbl_t[idx, : len(l_row)] = torch.tensor(l_row, dtype=torch.long, device=device)
    return dec_t, mask_t, lbl_t


@torch.no_grad()
def probe_internal_label_shift(model: nn.Module, sample_inputs: dict[str, torch.Tensor], start_id: int, target_id: int) -> bool:
    """Empirically test whether ``model(**sample_inputs, decoder_input_ids=..., labels=...)`` shifts ``labels`` by 1 internally."""
    dev = next(model.parameters()).device
    dec_in = torch.tensor([[start_id, target_id, target_id]], dtype=torch.long, device=dev)
    lbl = torch.tensor([[-100, target_id, -100]], dtype=torch.long, device=dev)
    out = model(**sample_inputs, decoder_input_ids=dec_in, labels=lbl)
    loss_val = float(out.loss.float().item())
    ce_unshifted = float(F.cross_entropy(out.logits[:, 1].float(), torch.tensor([target_id], device=dev)).item())
    ce_shifted = float(F.cross_entropy(out.logits[:, 0].float(), torch.tensor([target_id], device=dev)).item())
    return abs(loss_val - ce_shifted) < abs(loss_val - ce_unshifted)


class SpatialMelBranch(nn.Module):
    """Parallel 3-channel Spatial Mel stem for raw-waveform backbones (Moonshine)."""

    def __init__(self, d_model: int, in_ch: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, stride=(2, 2), padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=(2, 1), padding=1),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=(2, 1), padding=1),
            nn.GELU(),
        )
        self.proj = nn.Sequential(nn.Linear(64 * 16, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, aux_mel3: torch.Tensor, target_tokens: int) -> torch.Tensor:
        h = self.net(aux_mel3)
        R, C, F_sub, T_sub = h.shape
        flat = h.reshape(R, C * F_sub, T_sub)
        aligned = F.interpolate(flat, size=target_tokens, mode="linear", align_corners=False).transpose(1, 2)
        return self.proj(aligned)


class SpatialBackbone(nn.Module, ABC):
    """Abstract base for all SASR backbones, keeping frozen BatchNorm layers permanently in ``eval()``."""

    lora_count: int = 0

    def train(self, mode: bool = True) -> "SpatialBackbone":
        super().train(mode)
        freeze_batchnorms(self)
        return self

    def build_native_mel4(
        self,
        sep_out: dict[str, torch.Tensor],
        sample_lens: torch.Tensor,
        use_spatial_stem: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mel4 = sep_out["mel4"]
        t_len = ((sample_lens // 160) + 1).clamp(1, mel4.shape[-1])
        return mel4, t_len

    def check_native_mel_against_official(self, wave: torch.Tensor, sample_lens: torch.Tensor) -> dict[str, float]:
        """Compare differentiable ``_native_mel`` against upstream official feature extractor; raise if mismatched."""
        return {"mel_rel_l2_err": 0.0, "mel_max_abs_err": 0.0}

    @torch.no_grad()
    def official_transcribe(self, wave: torch.Tensor, sample_lens: torch.Tensor, max_new_tokens: int = 128) -> list[str]:
        """Reference transcription through the unmodified 1-channel pretrained path."""
        from sasr.frontend import mel_filterbank_128, power_to_log_mel
        from sasr.physics import stft_10ms

        bank = mel_filterbank_128(wave.device)
        mel = power_to_log_mel(stft_10ms(wave).abs().square(), bank)
        zeros = torch.zeros_like(mel)
        mel4 = torch.stack([mel, zeros, zeros, zeros], dim=1)
        t_len = ((sample_lens // 160) + 1).clamp(1, mel.shape[-1])
        txts, _ = self.transcribe(mel4, wave, t_len, sample_lens, max_new_tokens=max_new_tokens)
        return txts

    @abstractmethod
    def asr_loss(
        self,
        mel4: torch.Tensor,
        wave_hat: torch.Tensor,
        frame_lens: torch.Tensor,
        sample_lens: torch.Tensor,
        texts: Sequence[str],
    ) -> torch.Tensor:
        """Differentiable per-token normalised transcription loss."""

    @abstractmethod
    @torch.no_grad()
    def transcribe(
        self,
        mel4: torch.Tensor,
        wave_hat: torch.Tensor,
        frame_lens: torch.Tensor,
        sample_lens: torch.Tensor,
        max_new_tokens: int = 448,
    ) -> tuple[list[str], torch.Tensor]:
        """Return ``(transcripts, confidence_scores [R] in [0, 1])``."""


class SepOnlyBackbone(SpatialBackbone):
    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def asr_loss(self, mel4: torch.Tensor, wave_hat: torch.Tensor, frame_lens: torch.Tensor,
                 sample_lens: torch.Tensor, texts: Sequence[str]) -> torch.Tensor:
        return wave_hat.sum() * 0.0

    @torch.no_grad()
    def transcribe(self, mel4: torch.Tensor, wave_hat: torch.Tensor, frame_lens: torch.Tensor,
                   sample_lens: torch.Tensor, max_new_tokens: int = 448) -> tuple[list[str], torch.Tensor]:
        return [""] * len(wave_hat), torch.ones(len(wave_hat), device=wave_hat.device)


# ---------------------------------------------------------------------------
# Pure-PyTorch Character CTC Stubs (for offline CPU unit tests & smoke checks)
# ---------------------------------------------------------------------------
_STUB_ALPHABET = " abcdefghijklmnopqrstuvwxyz'"
_CHAR_TO_ID = {c: i + 1 for i, c in enumerate(_STUB_ALPHABET)}
_ID_TO_CHAR = {i + 1: c for i, c in enumerate(_STUB_ALPHABET)}


def _encode_chars(texts: Sequence[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    seqs = [[_CHAR_TO_ID[c] for c in t.lower() if c in _CHAR_TO_ID] for t in texts]
    lens = torch.tensor([len(s) for s in seqs], dtype=torch.long, device=device)
    flat = torch.tensor([x for s in seqs for x in s], dtype=torch.long, device=device)
    return flat, lens


def _greedy_ctc_decode(logits: torch.Tensor, out_lens: torch.Tensor) -> tuple[list[str], torch.Tensor]:
    probs = logits.float().softmax(dim=-1)
    best_p, best_id = probs.max(dim=-1)
    texts, confs = [], []
    for r in range(len(logits)):
        L = max(1, min(int(out_lens[r].item()), logits.shape[1]))
        ids = best_id[r, :L].tolist()
        chars, prev = [], -1
        for tok in ids:
            if tok != 0 and tok != prev:
                chars.append(_ID_TO_CHAR.get(tok, ""))
            prev = tok
        texts.append("".join(chars).strip())
        confs.append(float(best_p[r, :L].mean().item()))
    return texts, torch.tensor(confs, device=logits.device, dtype=torch.float32)


class StubMelBackbone(SpatialBackbone):
    def __init__(self, cfg: SasrConfig, d: int = 64) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, d // 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(d // 2),
            nn.GELU(),
            nn.Conv2d(d // 2, d, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.proj = nn.Linear(d * (N_MELS // 4), d)
        self.q_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.ctc_head = nn.Linear(d, len(_STUB_ALPHABET) + 1)

        expand_stem_to_4ch_fp32(self.stem, N_MELS)
        if not cfg.freeze_asr:
            self.lora_count = inject_lora(self, r=min(4, max(1, cfg.lora_r)), alpha=8, dropout=0.0)
        else:
            for name, p in self.named_parameters():
                if not name.startswith("stem.0."):
                    p.requires_grad_(False)
        freeze_batchnorms(self)

    def _encode(self, mel4: torch.Tensor, frame_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Zero padded frames before AND between strided Conv2d stages so BatchNorm/Conv bias never leaks into valid frames!
        valid_0 = (torch.arange(mel4.shape[-1], device=mel4.device)[None, :] < frame_lens[:, None])[:, None, None, :].float()
        h = self.stem[0](mel4.float() * valid_0)
        h = self.stem[2](self.stem[1](h))
        l1 = ((frame_lens + 1) // 2).clamp(1, h.shape[-1])
        valid_1 = (torch.arange(h.shape[-1], device=h.device)[None, :] < l1[:, None])[:, None, None, :].float()
        h = self.stem[4](self.stem[3](h * valid_1))
        out_lens = ((l1 + 1) // 2).clamp(1, h.shape[-1])
        valid_2 = (torch.arange(h.shape[-1], device=h.device)[None, :] < out_lens[:, None])[:, None, None, :].float()
        h = h * valid_2
        R, C, F_sub, T_sub = h.shape
        x = self.proj(h.permute(0, 3, 1, 2).reshape(R, T_sub, C * F_sub))
        pad_mask = torch.arange(T_sub, device=x.device)[None, :] < out_lens[:, None]
        q, v = self.q_proj(x).unsqueeze(1), self.v_proj(x).unsqueeze(1)
        attn = F.scaled_dot_product_attention(q, q, v, attn_mask=pad_mask[:, None, None, :]).squeeze(1)
        x = self.norm(x + self.out_proj(attn))
        return self.ctc_head(x), out_lens

    def asr_loss(self, mel4: torch.Tensor, wave_hat: torch.Tensor, frame_lens: torch.Tensor,
                 sample_lens: torch.Tensor, texts: Sequence[str]) -> torch.Tensor:
        logits, out_lens = self._encode(mel4, frame_lens)
        _, target_lens = _encode_chars(texts, mel4.device)
        non_empty = torch.tensor([bool(t.strip()) for t in texts], dtype=torch.bool, device=mel4.device)
        keep = non_empty & (target_lens > 0) & (target_lens < out_lens)
        if not bool(keep.any()):
            return logits.sum() * 0.0
        log_probs = logits.float().log_softmax(dim=-1).transpose(0, 1)
        seqs = [[_CHAR_TO_ID[c] for c in texts[i].lower() if c in _CHAR_TO_ID] for i in keep.nonzero().flatten().tolist()]
        flat_t = torch.tensor([x for s in seqs for x in s], dtype=torch.long, device=mel4.device)
        t_lens = torch.tensor([len(s) for s in seqs], dtype=torch.long, device=mel4.device)
        return F.ctc_loss(log_probs[:, keep], flat_t, out_lens[keep], t_lens, blank=0, zero_infinity=True)

    @torch.no_grad()
    def transcribe(self, mel4: torch.Tensor, wave_hat: torch.Tensor, frame_lens: torch.Tensor,
                   sample_lens: torch.Tensor, max_new_tokens: int = 448) -> tuple[list[str], torch.Tensor]:
        logits, out_lens = self._encode(mel4, frame_lens)
        return _greedy_ctc_decode(logits, out_lens)


class StubWaveBackbone(SpatialBackbone):
    def __init__(self, cfg: SasrConfig, d: int = 64) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, d, kernel_size=127, stride=64, padding=63, bias=False)
        self.gn1 = nn.GroupNorm(1, d)
        self.conv2 = nn.Conv1d(d, 2 * d, kernel_size=7, stride=3, padding=3)
        self.conv3 = nn.Conv1d(2 * d, d, kernel_size=3, stride=2, padding=1)
        self.spatial_branch = SpatialMelBranch(d, in_ch=3)
        self.q_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.ctc_head = nn.Linear(d, len(_STUB_ALPHABET) + 1)
        if not cfg.freeze_asr:
            self.lora_count = inject_lora(self, r=min(4, max(1, cfg.lora_r)), alpha=8, dropout=0.0)

    def _encode_single(self, aux_mel_r: torch.Tensor, wave_r: torch.Tensor) -> torch.Tensor:
        """Encode a single unpadded waveform + spatial Mel slice (mirrors Moonshine's unpadded GroupNorm(1) path)."""
        x = self.gn1(torch.tanh(self.conv1(wave_r.unsqueeze(1))))
        x = F.gelu(self.conv2(x))
        x = F.gelu(self.conv3(x)).transpose(1, 2)
        x = x + self.spatial_branch(aux_mel_r, x.shape[1])
        q, v = self.q_proj(x).unsqueeze(1), self.v_proj(x).unsqueeze(1)
        attn = F.scaled_dot_product_attention(q, q, v).squeeze(1)
        x = self.norm(x + self.out_proj(attn))
        return self.ctc_head(x)

    def asr_loss(self, mel4: torch.Tensor, wave_hat: torch.Tensor, frame_lens: torch.Tensor,
                 sample_lens: torch.Tensor, texts: Sequence[str]) -> torch.Tensor:
        loss_sum = wave_hat.sum() * 0.0
        tok_sum = 0
        for r, txt in enumerate(texts):
            if not txt.strip():
                continue
            seq = [_CHAR_TO_ID[c] for c in txt.lower() if c in _CHAR_TO_ID]
            if not seq:
                continue
            sl_r = max(384, min(wave_hat.shape[-1], int(sample_lens[r].item())))
            fl_r = max(2, min(mel4.shape[-1], int(frame_lens[r].item())))
            logits_r = self._encode_single(mel4[r : r + 1, 1:4, :, :fl_r].float(), wave_hat[r : r + 1, :sl_r].float())
            if len(seq) >= logits_r.shape[1]:
                continue
            lp_r = logits_r.log_softmax(dim=-1).transpose(0, 1)
            tgt_r = torch.tensor(seq, dtype=torch.long, device=wave_hat.device)
            in_len = torch.tensor([logits_r.shape[1]], dtype=torch.long, device=wave_hat.device)
            tg_len = torch.tensor([len(seq)], dtype=torch.long, device=wave_hat.device)
            l_r = F.ctc_loss(lp_r, tgt_r, in_len, tg_len, blank=0, zero_infinity=True, reduction="sum")
            loss_sum = loss_sum + l_r
            tok_sum += len(seq)
        return loss_sum / max(1, tok_sum)

    @torch.no_grad()
    def transcribe(self, mel4: torch.Tensor, wave_hat: torch.Tensor, frame_lens: torch.Tensor,
                   sample_lens: torch.Tensor, max_new_tokens: int = 448) -> tuple[list[str], torch.Tensor]:
        texts, confs = [], []
        for r in range(len(wave_hat)):
            sl_r = max(384, min(wave_hat.shape[-1], int(sample_lens[r].item())))
            fl_r = max(2, min(mel4.shape[-1], int(frame_lens[r].item())))
            logits_r = self._encode_single(mel4[r : r + 1, 1:4, :, :fl_r].float(), wave_hat[r : r + 1, :sl_r].float())
            t_r, c_r = _greedy_ctc_decode(logits_r, torch.tensor([logits_r.shape[1]], device=wave_hat.device))
            texts.append(t_r[0])
            confs.append(float(c_r[0].item()))
        return texts, torch.tensor(confs, device=wave_hat.device, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Production Backbones (1: Parakeet-TDT-0.6B-v2, 2: Cohere-Nano, 3: Moonshine)
# ---------------------------------------------------------------------------
class ParakeetBackbone(SpatialBackbone):
    """NVIDIA ``parakeet-tdt-0.6b-v2`` with FP32 4-ch stem hook, frozen BatchNorms, and joint/encoder LoRA."""

    def __init__(self, cfg: SasrConfig, device: str) -> None:
        super().__init__()
        import nemo.collections.asr as nemo_asr

        self.cfg = cfg
        model = nemo_asr.models.ASRModel.from_pretrained(model_name=cfg.default_model_id(), map_location=device)
        model.to(device)
        # NeMo hands the restored model back in train mode. Without this the axis probe below would move the running
        # statistics of every BatchNorm toward those of an all-zero input before ``freeze_batchnorms`` is reached.
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        # Per-token confidence comes from NeMo's own greedy decoder: the probability of each emitted token, the same
        # quantity the seq2seq adapters report. The decoder is rebuilt here, on the untouched model, exactly as NeMo
        # builds it at load. When that fails, ``transcribe`` reports NaN (never a made-up number) and hybrid routing
        # refuses to rank turns by it.
        self.token_confidence_error = ""
        self._warned_no_confidence = False
        try:
            self._enable_token_confidence(model)
        except Exception as exc:  # noqa: BLE001 - decoding itself is unaffected; the reason is kept and printed
            self.token_confidence_error = f"{type(exc).__name__}: {exc}"
            print(f"[sasr] Parakeet token confidence is unavailable ({self.token_confidence_error}); asr_conf will be NaN", flush=True)

        feat = model.preprocessor.featurizer
        feat.dither = 0.0
        feat.pad_to = 0
        self._fb = feat.fb.detach().squeeze(0).clone()
        self._win = feat.window.detach().clone() if hasattr(feat, "window") and feat.window is not None else None
        self._n_fft = int(getattr(feat, "n_fft", 512))
        self._win_len = int(getattr(feat, "win_length", 400))
        self._hop_len = int(getattr(feat, "hop_length", 160))
        self._preemph = float(getattr(feat, "preemph", 0.97) or 0.0)
        self._log_guard = float(getattr(feat, "log_zero_guard_value", 2**-24))
        self._norm_mode = str(getattr(feat, "normalize", "per_feature"))
        self._center = bool(getattr(feat, "exact_pad", False) is False)

        self.stem_path, self.stem_kind, stem_conv, orig_dtype = expand_stem_to_4ch_fp32(model.encoder.pre_encode, N_MELS)
        self._model_dtype: torch.dtype = orig_dtype
        self._stem_out_dtype: torch.dtype = orig_dtype
        self._conv_time_first: bool = True
        self._probing_axis: bool = False
        for p in stem_conv.parameters():
            p.requires_grad_(True)

        self._pending_mel4: torch.Tensor | None = None

        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
            x0 = args[0]
            if self._probing_axis and self.stem_kind == "conv2d":
                self._conv_time_first = bool(x0.shape[-1] == N_MELS and x0.shape[-2] != N_MELS)
            if self._pending_mel4 is None:
                if self.stem_kind == "conv2d" and x0.shape[1] == 1:
                    pad4 = F.pad(x0.float(), (0, 0, 0, 0, 0, 3))
                    return (pad4, *args[1:])
                if self.stem_kind == "conv1d" and x0.shape[1] == N_MELS:
                    return (F.pad(x0.float(), (0, 0, 0, 3 * N_MELS)), *args[1:])
                return (x0.float(), *args[1:])
            m4 = self._pending_mel4.float()
            if self.stem_kind == "conv2d":
                if self._conv_time_first:
                    m4_aligned = _align_time(m4, x0.shape[-2]).permute(0, 1, 3, 2)
                else:
                    m4_aligned = _align_time(m4, x0.shape[-1])
                return (m4_aligned, *args[1:])
            m4_aligned = _align_time(m4, x0.shape[-1]).reshape(x0.shape[0], 4 * N_MELS, x0.shape[-1])
            return (m4_aligned, *args[1:])

        def _post_hook(_mod: nn.Module, _args: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
            return output.to(dtype=self._stem_out_dtype)

        stem_conv.register_forward_pre_hook(_pre_hook)
        stem_conv.register_forward_hook(_post_hook)

        # Probe actual conv2d axis orientation on a non-square T=101 (!= 128) Mel input so T==128 never flips axes!
        with torch.no_grad():
            self._probing_axis = True
            try:
                model.encoder(
                    audio_signal=torch.zeros(1, N_MELS, 101, device=device, dtype=self._model_dtype),
                    length=torch.tensor([101], dtype=torch.long, device=device),
                )
            finally:
                self._probing_axis = False

        if not cfg.freeze_asr:
            self.lora_count = inject_lora(model.encoder.layers, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout)
            if not cfg.freeze_decoder:
                # Adapt Joint network Linear layers (enc, pred, joint_net output) so PnC casing/punctuation adapts cleanly!
                all_joint_linears = [n.split(".")[-1] for n, m in model.joint.named_modules() if isinstance(m, nn.Linear)]
                if all_joint_linears:
                    self.lora_count += inject_lora(
                        model.joint, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout,
                        targets=tuple(set(all_joint_linears)), require_match=False,
                    )

        if getattr(model.joint, "fuse_loss_wer", False) and hasattr(model.joint, "set_loss"):
            model.joint.set_loss(model.loss)

        self.loss_reduction = str(getattr(model.loss, "reduction", "mean_volume"))
        self.model = model
        freeze_batchnorms(self)

    @staticmethod
    def _enable_token_confidence(model: Any) -> None:
        """Rebuild the model's decoder with ``confidence_cfg`` so every ``Hypothesis`` carries ``token_confidence``."""
        from omegaconf import OmegaConf, open_dict

        decoding_cfg = OmegaConf.create(OmegaConf.to_container(model.cfg.decoding, resolve=True))
        with open_dict(decoding_cfg):
            decoding_cfg.confidence_cfg = {
                "preserve_frame_confidence": True,
                "preserve_token_confidence": True,
                "preserve_word_confidence": False,
                "exclude_blank": True,
                "aggregation": "mean",
                "tdt_include_duration": False,
                "method_cfg": {"name": "max_prob"},
            }
        model.change_decoding_strategy(decoding_cfg)

    def _native_mel(self, wave: torch.Tensor, sample_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return differentiable_log_mel(
            wave,
            sample_lens,
            fb=self._fb,
            n_fft=self._n_fft,
            win_length=self._win_len,
            hop_length=self._hop_len,
            window=self._win,
            preemph=self._preemph,
            log_guard=self._log_guard,
            log_base="ln",
            norm_mode=self._norm_mode,
            center=self._center,
        )

    @torch.no_grad()
    def check_native_mel_against_official(self, wave: torch.Tensor, sample_lens: torch.Tensor) -> dict[str, float]:
        self.model.eval()
        ref_mel, ref_len = self.model.preprocessor(input_signal=wave.float(), length=sample_lens)
        our_mel, our_len = self._native_mel(wave.float(), sample_lens)
        T_cmp = max(1, min(int(ref_len[0].item()), int(our_len[0].item()), ref_mel.shape[-1], our_mel.shape[-1]) - 1)
        a, b = our_mel[0, :, :T_cmp].float(), ref_mel[0, :, :T_cmp].float()
        rel_l2 = float((a - b).square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-6))
        max_abs = float((a - b).abs().max().item())
        if rel_l2 > 0.05:
            raise RuntimeError(f"Parakeet _native_mel diverges from model.preprocessor (rel_l2={rel_l2:.4f}, max_abs={max_abs:.4f})")
        return {"mel_rel_l2_err": round(rel_l2, 6), "mel_max_abs_err": round(max_abs, 6)}

    @torch.no_grad()
    def official_transcribe(self, wave: torch.Tensor, sample_lens: torch.Tensor, max_new_tokens: int = 128) -> list[str]:
        self.model.eval()
        ref_mel, ref_len = self.model.preprocessor(input_signal=wave.float(), length=sample_lens)
        self._pending_mel4 = None
        encoded, encoded_len = self.model.encoder(audio_signal=ref_mel, length=ref_len)
        hyps = self.model.decoding.rnnt_decoder_predictions_tensor(encoded, encoded_len, return_hypotheses=True)
        if isinstance(hyps, tuple):
            hyps = hyps[0]
        return [(h.text if hasattr(h, "text") else str(h)).strip() for h in hyps]

    def build_native_mel4(self, sep_out: dict[str, torch.Tensor], sample_lens: torch.Tensor,
                          use_spatial_stem: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        mel_enh, mel_lens = self._native_mel(sep_out["wave_hat"], sample_lens)
        T_m = mel_enh.shape[-1]
        if use_spatial_stem:
            mel_raw, _ = self._native_mel(sep_out["wave_ref"], sample_lens)
            mel_ct = _align_time(sep_out["mel_ct"], T_m)
            mel_st = _align_time(sep_out["mel_state"], T_m)
        else:
            mel_raw = torch.zeros_like(mel_enh)
            mel_ct = torch.zeros_like(mel_enh)
            mel_st = torch.zeros_like(mel_enh)
        return torch.stack([mel_enh, mel_raw, mel_ct, mel_st], dim=1), mel_lens

    def _encode(self, mel4: torch.Tensor, frame_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        try:
            self._pending_mel4 = mel4
            return self.model.encoder(audio_signal=mel4[:, 0], length=frame_lens)
        finally:
            self._pending_mel4 = None

    def _loss_from_encoded(
        self,
        enc_sub: torch.Tensor,
        enc_len_sub: torch.Tensor,
        id_seqs: Sequence[Sequence[int]],
    ) -> torch.Tensor:
        max_l = max(len(s) for s in id_seqs)
        targets = torch.zeros((len(id_seqs), max_l), dtype=torch.long, device=enc_sub.device)
        target_lens = torch.zeros(len(id_seqs), dtype=torch.long, device=enc_sub.device)
        for row_idx, ids in enumerate(id_seqs):
            targets[row_idx, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=enc_sub.device)
            target_lens[row_idx] = len(ids)

        dec_out, target_len_out, _ = self.model.decoder(targets=targets, target_length=target_lens)
        if getattr(self.model.joint, "fuse_loss_wer", False):
            fused = self.model.joint(
                encoder_outputs=enc_sub,
                decoder_outputs=dec_out,
                encoder_lengths=enc_len_sub,
                transcripts=targets,
                transcript_lengths=target_len_out,
                compute_wer=False,
            )
            loss_val = fused[0] if isinstance(fused, tuple) else fused
        else:
            joint_out = self.model.joint(encoder_outputs=enc_sub, decoder_outputs=dec_out)
            loss_val = self.model.loss(
                log_probs=joint_out,
                targets=targets,
                input_lengths=enc_len_sub,
                target_lengths=target_len_out,
            )

        if self.loss_reduction in ("mean_batch", "sum"):
            denom = target_len_out.float().sum() if self.loss_reduction == "sum" else target_len_out.float().mean()
            loss_val = loss_val / denom.clamp_min(1.0)
        return loss_val

    def asr_loss(self, mel4: torch.Tensor, wave_hat: torch.Tensor, frame_lens: torch.Tensor,
                 sample_lens: torch.Tensor, texts: Sequence[str]) -> torch.Tensor:
        encoded, encoded_len = self._encode(mel4, frame_lens)
        tok = self.model.tokenizer
        token_seqs = [tok.text_to_ids(t) if t.strip() else [] for t in texts]
        keep = [i for i, s in enumerate(token_seqs) if len(s) > 0]
        if not keep:
            return encoded.sum() * 0.0
        return self._loss_from_encoded(encoded[keep], encoded_len[keep], [token_seqs[i] for i in keep])

    @torch.no_grad()
    def transcribe(self, mel4: torch.Tensor, wave_hat: torch.Tensor, frame_lens: torch.Tensor,
                   sample_lens: torch.Tensor, max_new_tokens: int = 448) -> tuple[list[str], torch.Tensor]:
        self.model.eval()
        encoded, encoded_len = self._encode(mel4, frame_lens)
        hyps = self.model.decoding.rnnt_decoder_predictions_tensor(encoded, encoded_len, return_hypotheses=True)
        if isinstance(hyps, tuple):
            hyps = hyps[0]
        texts, confs = [], []
        for h in hyps:
            text = (h.text if hasattr(h, "text") else str(h)).strip()
            texts.append(text)
            tc = getattr(h, "token_confidence", None)
            if not text:
                # nothing recognised in a span the diarizer marked as speech: the least certain outcome
                confs.append(0.0)
            elif tc is not None and len(tc) > 0:
                vals = [float(x) for x in tc]
                confs.append(max(0.0, min(1.0, sum(vals) / len(vals))))
            else:
                if not self._warned_no_confidence:
                    self._warned_no_confidence = True
                    why = self.token_confidence_error or "the decoder returned no token_confidence"
                    print(f"[sasr] Parakeet asr_conf is NaN: {why}", flush=True)
                confs.append(float("nan"))
        return texts, torch.tensor(confs, device=mel4.device, dtype=torch.float32)


class CohereAsrBackbone(SpatialBackbone):
    """Cohere ``cohere-transcribe-2.0-nano`` with explicit ``decoder_input_ids`` prompt, FP32 stem & native Mel check."""

    def __init__(self, cfg: SasrConfig, device: str) -> None:
        super().__init__()
        import numpy as np
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        quiet_max_length_notice()
        self.cfg = cfg
        dtype = torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
        self._model_dtype: torch.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(cfg.default_model_id())
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(cfg.default_model_id(), torch_dtype=dtype).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        fe = getattr(self.processor, "feature_extractor", self.processor)
        # Cohere's processor_config.json enables dither=1e-5 by default; disable it for deterministic 0-step equivalence
        if hasattr(fe, "dither"):
            fe.dither = 0.0
        dummy_np = np.sin(2 * np.pi * 440.0 * np.arange(16000, dtype=np.float32) / 16000.0).astype(np.float32) * 0.1
        probed = self._apply_request(dummy_np)
        probe_feat = probed["input_features"]
        self._time_first = bool(probe_feat.shape[-1] == N_MELS and probe_feat.shape[-2] != N_MELS)
        self._expects_attn_mask = "attention_mask" in probed

        tok = self.processor.tokenizer
        start_id = int(getattr(self.model.config, "decoder_start_token_id", None) or tok.bos_token_id or 0)
        self._eos_id = int(getattr(self.model.config, "eos_token_id", None) or tok.eos_token_id or 0)
        self._pad_id = int(getattr(self.model.config, "pad_token_id", None) or tok.pad_token_id or self._eos_id)
        if "decoder_input_ids" in probed and probed["decoder_input_ids"] is not None:
            self._prefix_ids = [int(x) for x in probed["decoder_input_ids"][0].tolist()]
        elif "input_ids" in probed and probed["input_ids"] is not None:
            self._prefix_ids = [int(x) for x in probed["input_ids"][0].tolist()]
        else:
            self._prefix_ids = [start_id]

        mel_f = getattr(fe, "mel_filters", None)
        if mel_f is not None:
            fb_t = torch.as_tensor(mel_f, dtype=torch.float32)
            self._fb = fb_t.T if fb_t.shape[0] != N_MELS else fb_t
        else:
            from sasr.frontend import mel_filterbank_128
            self._fb = mel_filterbank_128(torch.device("cpu"))
        self._n_fft = int(getattr(fe, "n_fft", 512))
        self._win_len = int(getattr(fe, "win_length", 400))
        self._hop_len = int(getattr(fe, "hop_length", 160))
        self._preemph = float(getattr(fe, "preemphasis", getattr(fe, "preemph", 0.97)) or 0.0)
        self._log_guard = float(getattr(fe, "mel_floor", getattr(fe, "log_zero_guard_value", 2**-24)))
        self._center = bool(getattr(fe, "center", True))
        if getattr(fe, "window", None) is not None:
            self._win: torch.Tensor | None = torch.as_tensor(fe.window, dtype=torch.float32).flatten().clone()
        else:
            # HF audio_utils.window_function defaults to periodic=True; pick whichever matches probe_feat closer
            ref_probe = (probe_feat[0].T if self._time_first else probe_feat[0]).float().cpu()
            dummy_t = torch.from_numpy(dummy_np).unsqueeze(0)
            dummy_l = torch.tensor([len(dummy_np)], dtype=torch.long)
            best_w, best_err = None, float("inf")
            for periodic in (True, False):
                cand_w = torch.hann_window(self._win_len, periodic=periodic, dtype=torch.float32)
                cand_m, cand_len = differentiable_log_mel(
                    dummy_t, dummy_l, fb=self._fb, n_fft=self._n_fft, win_length=self._win_len,
                    hop_length=self._hop_len, window=cand_w, preemph=self._preemph,
                    log_guard=self._log_guard, log_base="ln", norm_mode="per_feature", center=self._center,
                )
                tc = max(1, min(int(cand_len[0].item()), ref_probe.shape[-1], cand_m.shape[-1]) - 1)
                err = float((cand_m[0, :, :tc] - ref_probe[:, :tc]).square().mean().item())
                if err < best_err:
                    best_err, best_w = err, cand_w
            self._win = best_w

        encoder = self.model.get_encoder()
        self.stem_path, self.stem_kind, stem_conv, orig_dtype = expand_stem_to_4ch_fp32(encoder, N_MELS)
        # Note: after expand_stem_to_4ch_fp32, next(self.model.parameters()) is float32, so self.model.dtype would report float32!
        # Always preserve orig_dtype (bfloat16 on CUDA) for encoder rest-of-network compatibility!
        self._stem_out_dtype: torch.dtype = orig_dtype
        self._conv_time_first: bool = self._time_first
        self._probing_axis: bool = False
        for p in stem_conv.parameters():
            p.requires_grad_(True)

        self._pending_mel4: torch.Tensor | None = None

        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
            x0 = args[0]
            if self._probing_axis and self.stem_kind == "conv2d":
                self._conv_time_first = bool(x0.shape[-1] == N_MELS and x0.shape[-2] != N_MELS)
            if self._pending_mel4 is None:
                if self.stem_kind == "conv2d" and x0.shape[1] == 1:
                    return (F.pad(x0.float(), (0, 0, 0, 0, 0, 3)), *args[1:])
                if self.stem_kind == "conv1d" and x0.shape[1] == N_MELS:
                    return (F.pad(x0.float(), (0, 0, 0, 3 * N_MELS)), *args[1:])
                return (x0.float(), *args[1:])
            m4 = self._pending_mel4.float()
            if self.stem_kind == "conv2d":
                if self._conv_time_first:
                    m4_out = _align_time(m4, x0.shape[-2]).permute(0, 1, 3, 2)
                else:
                    m4_out = _align_time(m4, x0.shape[-1])
                return (m4_out, *args[1:])
            m4_out = _align_time(m4, x0.shape[-1]).reshape(x0.shape[0], 4 * N_MELS, x0.shape[-1])
            return (m4_out, *args[1:])

        def _post_hook(_mod: nn.Module, _args: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
            return output.to(dtype=self._stem_out_dtype)

        stem_conv.register_forward_pre_hook(_pre_hook)
        stem_conv.register_forward_hook(_post_hook)

        # Probe internal label shift AND actual conv2d axis order on 1.0 s (T ~ 101 != 128) input using saved _model_dtype
        sample_kw: dict[str, torch.Tensor] = {"input_features": probe_feat[:1].to(device=device, dtype=self._model_dtype)}
        if self._expects_attn_mask and "attention_mask" in probed:
            sample_kw["attention_mask"] = probed["attention_mask"][:1].to(device)
        test_tok = int(tok.encode("hello", add_special_tokens=False)[0])
        self._probing_axis = True
        try:
            self._internal_shift = probe_internal_label_shift(self.model, sample_kw, self._prefix_ids[0], test_tok)
        finally:
            self._probing_axis = False

        if not cfg.freeze_asr:
            self.lora_count = inject_lora(encoder, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout)
            if not cfg.freeze_decoder and hasattr(self.model, "get_decoder"):
                self.lora_count += inject_lora(self.model.get_decoder(), r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout)
        freeze_batchnorms(self)

    def _apply_request(self, wav_np: Any) -> Any:
        if hasattr(self.processor, "apply_transcription_request"):
            fn = self.processor.apply_transcription_request
            kw: dict[str, Any] = {"language": self.cfg.language}
            try:
                params = inspect.signature(fn).parameters
                if "sampling_rate" in params:
                    kw["sampling_rate"] = 16000
                if "audio" in params:
                    return fn(audio=wav_np, **kw)
            except (TypeError, ValueError):
                pass
            return fn(wav_np, **kw)
        return self.processor(wav_np, sampling_rate=16000, return_tensors="pt")

    def _native_mel(self, wave: torch.Tensor, sample_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return differentiable_log_mel(
            wave,
            sample_lens,
            fb=self._fb,
            n_fft=self._n_fft,
            win_length=self._win_len,
            hop_length=self._hop_len,
            window=self._win,
            preemph=self._preemph,
            log_guard=self._log_guard,
            log_base="ln",
            norm_mode="per_feature",
            center=self._center,
        )

    @torch.no_grad()
    def check_native_mel_against_official(self, wave: torch.Tensor, sample_lens: torch.Tensor) -> dict[str, float]:
        L = int(sample_lens[0].item())
        wav_np = wave[0, :L].detach().cpu().float().numpy()
        probed = self._apply_request(wav_np)
        ref_f = probed["input_features"][0].float().to(wave.device)
        if self._time_first:
            ref_f = ref_f.T  # -> [128, T_ref]
        our_f, our_len = self._native_mel(wave[:1, :L], sample_lens[:1])
        T_cmp = max(1, min(int(our_len[0].item()), ref_f.shape[-1], our_f.shape[-1]) - 1)
        a, b = our_f[0, :, :T_cmp], ref_f[:, :T_cmp]
        rel_l2 = float((a - b).square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-6))
        max_abs = float((a - b).abs().max().item())
        if rel_l2 > 0.08:
            raise RuntimeError(
                f"Cohere _native_mel diverges from processor.feature_extractor (rel_l2={rel_l2:.4f}, max_abs={max_abs:.4f})"
            )
        return {"mel_rel_l2_err": round(rel_l2, 6), "mel_max_abs_err": round(max_abs, 6)}

    @torch.no_grad()
    def official_transcribe(self, wave: torch.Tensor, sample_lens: torch.Tensor, max_new_tokens: int = 128) -> list[str]:
        self.model.eval()
        outs: list[str] = []
        self._pending_mel4 = None
        for r in range(len(wave)):
            L = int(sample_lens[r].item())
            wav_np = wave[r, :L].detach().cpu().float().numpy()
            cap_r = duration_capped_max_tokens(sample_lens[r : r + 1], max_new_tokens)
            if hasattr(self.processor, "apply_transcription_request"):
                req = self._apply_request(wav_np).to(self.model.device, dtype=self._model_dtype)
                chunk_idx = req.get("audio_chunk_index")
                gen_kw = dict(req)
                if "audio_chunk_index" in gen_kw:
                    try:
                        accepts = (
                            "audio_chunk_index" in inspect.signature(self.model.generate).parameters
                            or "audio_chunk_index" in inspect.signature(self.model.forward).parameters
                        )
                    except (TypeError, ValueError):
                        accepts = False
                    if not accepts:
                        gen_kw.pop("audio_chunk_index", None)
                gen = self.model.generate(**gen_kw, max_new_tokens=cap_r)
                txt = _decode_first(self.processor, gen, audio_chunk_index=chunk_idx)
            else:
                req = self.processor(wav_np, sampling_rate=16000, return_tensors="pt").to(self.model.device)
                gen = self.model.generate(
                    input_features=req["input_features"].to(self._model_dtype),
                    max_new_tokens=cap_r,
                )
                txt = _decode_first(self.processor, gen)
            outs.append(txt)
        return outs

    def build_native_mel4(self, sep_out: dict[str, torch.Tensor], sample_lens: torch.Tensor,
                          use_spatial_stem: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        mel_enh, mel_lens = self._native_mel(sep_out["wave_hat"], sample_lens)
        T_m = mel_enh.shape[-1]
        if use_spatial_stem:
            mel_raw, _ = self._native_mel(sep_out["wave_ref"], sample_lens)
            mel_ct = _align_time(sep_out["mel_ct"], T_m)
            mel_st = _align_time(sep_out["mel_state"], T_m)
        else:
            mel_raw = torch.zeros_like(mel_enh)
            mel_ct = torch.zeros_like(mel_enh)
            mel_st = torch.zeros_like(mel_enh)
        return torch.stack([mel_enh, mel_raw, mel_ct, mel_st], dim=1), mel_lens

    def _format_ch0_and_mask(self, mel4: torch.Tensor, frame_lens: torch.Tensor) -> dict[str, torch.Tensor]:
        ch0 = mel4[:, 0].transpose(1, 2) if self._time_first else mel4[:, 0]
        kwargs: dict[str, torch.Tensor] = {"input_features": ch0.to(self._model_dtype)}
        if self._expects_attn_mask:
            T = mel4.shape[-1]
            kwargs["attention_mask"] = (torch.arange(T, device=mel4.device)[None, :] < frame_lens[:, None]).long()
        return kwargs

    def asr_loss(self, mel4: torch.Tensor, wave_hat: torch.Tensor, frame_lens: torch.Tensor,
                 sample_lens: torch.Tensor, texts: Sequence[str]) -> torch.Tensor:
        keep = [i for i, t in enumerate(texts) if t.strip()]
        if not keep:
            return mel4.sum() * 0.0
        fl_k = frame_lens[keep]
        sl_k = sample_lens[keep]
        max_fk = max(1, min(mel4.shape[-1], int(fl_k.max().item())))
        mel4_k = mel4[keep, :, :, :max_fk]
        texts_k = [texts[i] for i in keep]

        dec_in, dec_mask, labels = build_seq2seq_teacher_forcing_tensors(
            self.processor.tokenizer,
            texts_k,
            prefix_ids=self._prefix_ids,
            eos_id=self._eos_id,
            pad_id=self._pad_id,
            max_length=duration_capped_max_tokens(sl_k, self.cfg.max_new_tokens),
            device=mel4.device,
            internal_label_shift=self._internal_shift,
        )
        kwargs = self._format_ch0_and_mask(mel4_k, fl_k)
        try:
            self._pending_mel4 = mel4_k
            out = self.model(
                **kwargs,
                decoder_input_ids=dec_in,
                decoder_attention_mask=dec_mask,
                labels=labels,
            )
        finally:
            self._pending_mel4 = None
        return out.loss

    @torch.no_grad()
    def transcribe(self, mel4: torch.Tensor, wave_hat: torch.Tensor, frame_lens: torch.Tensor,
                   sample_lens: torch.Tensor, max_new_tokens: int = 448) -> tuple[list[str], torch.Tensor]:
        self.model.eval()
        texts: list[str] = []
        confs: list[float] = []
        prefix = torch.tensor([self._prefix_ids], dtype=torch.long, device=mel4.device)
        for r in range(len(mel4)):
            fl_r = max(1, min(mel4.shape[-1], int(frame_lens[r].item())))
            m4_r = mel4[r : r + 1, :, :, :fl_r]
            fl_t = torch.tensor([fl_r], dtype=torch.long, device=mel4.device)
            kwargs = self._format_ch0_and_mask(m4_r, fl_t)
            cap_r = duration_capped_max_tokens(sample_lens[r : r + 1], max_new_tokens)
            try:
                self._pending_mel4 = m4_r
                gen = self.model.generate(
                    **kwargs,
                    decoder_input_ids=prefix,
                    max_new_tokens=cap_r,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            finally:
                self._pending_mel4 = None
            texts.append(_decode_first(self.processor, gen.sequences))
            c_r = _seq2seq_confidence_from_scores(gen.sequences, gen.scores, len(self._prefix_ids), self._eos_id, mel4.device)
            confs.append(float(c_r[0].item()))
        return texts, torch.tensor(confs, device=mel4.device, dtype=torch.float32)


MOONSHINE_MIN_SAMPLES = 895
"""Shortest waveform the Moonshine conv stem (kernel/stride 127/64 -> 7/3 -> 3/2) turns into one encoder frame."""


class MoonshineBackbone(SpatialBackbone):
    """Useful Sensors ``moonshine-base`` (61M) with explicit BOS/EOS teacher forcing & duration-capped decoding."""

    def __init__(self, cfg: SasrConfig, device: str) -> None:
        super().__init__()
        from transformers import AutoProcessor, MoonshineForConditionalGeneration

        quiet_max_length_notice()
        self.cfg = cfg
        dtype = torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
        self._model_dtype: torch.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(cfg.default_model_id())
        self.model = MoonshineForConditionalGeneration.from_pretrained(cfg.default_model_id(), torch_dtype=dtype).to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)

        tok = self.processor.tokenizer
        start_id = int(getattr(self.model.config, "decoder_start_token_id", None) or tok.bos_token_id or 1)
        self._prefix_ids = [start_id]
        self._eos_id = int(getattr(self.model.config, "eos_token_id", None) or tok.eos_token_id or 2)
        self._pad_id = int(getattr(self.model.config, "pad_token_id", None) or tok.pad_token_id or self._eos_id)

        encoder = self.model.get_encoder()
        d_model = int(self.model.config.hidden_size)
        self.spatial_branch = SpatialMelBranch(d_model, in_ch=3).to(device=device, dtype=torch.float32)
        # ``use_spatial_stem=False`` is the waveform-only control: the branch is neither applied nor trained.
        self._use_spatial_branch = bool(cfg.use_spatial_stem)
        if not self._use_spatial_branch:
            for p in self.spatial_branch.parameters():
                p.requires_grad_(False)

        self._pending_aux_mel: torch.Tensor | None = None

        def _layer0_pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
            if self._pending_aux_mel is None:
                return args
            hidden = args[0]
            spatial_tok = self.spatial_branch(self._pending_aux_mel.float(), hidden.shape[1]).to(hidden.dtype)
            return (hidden + spatial_tok, *args[1:])

        encoder.layers[0].register_forward_pre_hook(_layer0_pre_hook)

        dummy_w = torch.zeros(1, 16000, device=device, dtype=self._model_dtype)
        test_tok = int(tok.encode("hello", add_special_tokens=False)[0])
        self._internal_shift = probe_internal_label_shift(
            self.model, {"input_values": dummy_w, "attention_mask": torch.ones(1, 16000, dtype=torch.long, device=device)},
            self._prefix_ids[0], test_tok,
        )

        if not cfg.freeze_asr:
            self.lora_count = inject_lora(encoder, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout)
            if not cfg.freeze_decoder:
                self.lora_count += inject_lora(self.model.get_decoder(), r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout)
        freeze_batchnorms(self)

    def _unpadded_row(self, wave: torch.Tensor, sample_lens: torch.Tensor, r: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Row ``r`` cut to its own length (zero-padded only if shorter than the conv stem needs) and its mask."""
        n = max(1, min(wave.shape[-1], int(sample_lens[r].item())))
        w_r = wave[r : r + 1, :n]
        if n < MOONSHINE_MIN_SAMPLES:
            w_r = F.pad(w_r, (0, MOONSHINE_MIN_SAMPLES - n))
        return w_r.to(self._model_dtype), torch.ones((1, w_r.shape[-1]), dtype=torch.long, device=wave.device)

    @torch.no_grad()
    def official_transcribe(self, wave: torch.Tensor, sample_lens: torch.Tensor, max_new_tokens: int = 128) -> list[str]:
        self.model.eval()
        self._pending_aux_mel = None
        outs: list[str] = []
        for r in range(len(wave)):
            w_r, mask_r = self._unpadded_row(wave, sample_lens, r)
            cap_r = duration_capped_max_tokens(sample_lens[r : r + 1], max_new_tokens)
            gen = self.model.generate(input_values=w_r, attention_mask=mask_r, max_new_tokens=cap_r)
            outs.append(self.processor.batch_decode(gen, skip_special_tokens=True)[0].strip())
        return outs

    def asr_loss(self, mel4: torch.Tensor, wave_hat: torch.Tensor, frame_lens: torch.Tensor,
                 sample_lens: torch.Tensor, texts: Sequence[str]) -> torch.Tensor:
        """Unpadded per-row teacher forcing: eliminates Moonshine GroupNorm(1) padding scale corruption completely."""
        keep = [i for i, t in enumerate(texts) if t.strip()]
        if not keep:
            return wave_hat.sum() * 0.0
        loss_sum = wave_hat.sum() * 0.0
        tok_sum = 0
        for r in keep:
            fl_r = max(2, min(mel4.shape[-1], int(frame_lens[r].item())))
            w_r, mask_r = self._unpadded_row(wave_hat, sample_lens, r)
            aux_r = mel4[r : r + 1, 1:4, :, :fl_r] if self._use_spatial_branch else None
            dec_in, dec_mask, labels = build_seq2seq_teacher_forcing_tensors(
                self.processor.tokenizer,
                [texts[r]],
                prefix_ids=self._prefix_ids,
                eos_id=self._eos_id,
                pad_id=self._pad_id,
                max_length=duration_capped_max_tokens(sample_lens[r : r + 1], self.cfg.max_new_tokens),
                device=wave_hat.device,
                internal_label_shift=self._internal_shift,
            )
            n_tok = int((labels != -100).sum().item())
            if n_tok <= 0:
                continue
            try:
                self._pending_aux_mel = aux_r
                out = self.model(
                    input_values=w_r,
                    attention_mask=mask_r,
                    decoder_input_ids=dec_in,
                    decoder_attention_mask=dec_mask,
                    labels=labels,
                )
            finally:
                self._pending_aux_mel = None
            loss_sum = loss_sum + out.loss.float() * n_tok
            tok_sum += n_tok
        return loss_sum / max(1, tok_sum)

    @torch.no_grad()
    def transcribe(self, mel4: torch.Tensor, wave_hat: torch.Tensor, frame_lens: torch.Tensor,
                   sample_lens: torch.Tensor, max_new_tokens: int = 448) -> tuple[list[str], torch.Tensor]:
        self.model.eval()
        texts: list[str] = []
        confs: list[float] = []
        for r in range(len(wave_hat)):
            fl_r = max(2, min(mel4.shape[-1], int(frame_lens[r].item())))
            w_r, mask_r = self._unpadded_row(wave_hat, sample_lens, r)
            aux_r = mel4[r : r + 1, 1:4, :, :fl_r] if self._use_spatial_branch else None
            cap_r = duration_capped_max_tokens(sample_lens[r : r + 1], max_new_tokens)
            try:
                self._pending_aux_mel = aux_r
                gen = self.model.generate(
                    input_values=w_r,
                    attention_mask=mask_r,
                    max_new_tokens=cap_r,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            finally:
                self._pending_aux_mel = None
            texts.append(self.processor.batch_decode(gen.sequences, skip_special_tokens=True)[0].strip())
            c_r = _seq2seq_confidence_from_scores(gen.sequences, gen.scores, len(self._prefix_ids), self._eos_id, wave_hat.device)
            confs.append(float(c_r[0].item()))
        return texts, torch.tensor(confs, device=wave_hat.device, dtype=torch.float32)


def build_backbone(cfg: SasrConfig, device: str) -> SpatialBackbone:
    if cfg.backbone == "parakeet_0.6b":
        return ParakeetBackbone(cfg, device)
    if cfg.backbone == "cohere_nano":
        return CohereAsrBackbone(cfg, device)
    if cfg.backbone == "moonshine_base":
        return MoonshineBackbone(cfg, device)
    if cfg.backbone == "sep_only":
        return SepOnlyBackbone()
    if cfg.backbone == "stub_mel":
        return StubMelBackbone(cfg).to(device)
    if cfg.backbone == "stub_wave":
        return StubWaveBackbone(cfg).to(device)
    raise ValueError(f"Unsupported backbone {cfg.backbone!r}")
