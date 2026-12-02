"""Track C2/C3: Qwen3-ASR that writes one talker's words, one stream per talker of the meeting.

Runs in the Qwen venv (``qwen-asr==0.0.6``, ``peft``; :mod:`setup_asr_env` profile ``trackc``).

* Every talker is a row of the batch.  All rows of a meeting read the same microphone; what differs is the talker's
  *state* at every audio token (silence, only this talker, only others, both), which scales and shifts the last
  encoder layers' inputs and the audio tokens (frame-level diarization-dependent transformation, after DiCoW).
  The first encoder layers run once per meeting.
* C3: after a few of those last encoder layers, the rows of one meeting attend to each other, token by token, where
  all rows stand at the same instant, so that overlapped sound can be shared out.  The encoder hears the whole
  recording in both directions (the decoder only the past).  Zero at the start: C3 begins as C2.
* LoRA on those last encoder layers (attention) and on the text decoder, whose target is the words that talker says.  A small head tells the true states from the
  decoder's last hidden state, so wrong ones can be noticed.
* C4: before some of those layers each row also reads (a) the microphone pairs at that instant, beside the pattern its
  talker would make alone (:mod:`trackc2.space`), and (b) the encoder's shared tokens wherever its talker speaks, marked
  alone or not (self-enrollment, after SE-DiCoW).  Both add nothing at the start; the pairs add nothing with one
  microphone, so there only the enrollment differs from C2.
* States come from the reference plus a diarizer's mistakes in training, and from a ``meeting`` run at inference; so
  this can be trained before that run has finished.

The decoder reads the whole recording before writing: ``full_audio``.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from meeting.asr import SR, TOKENS_PER_SEC, AudioTower, whisper_log_mel
from trackc2.config import StreamConfig

N_STATES = 4
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PROMPT = "language English<asr_text>"
EOS = (151645, 151643)
NEW_PARTS = ("mix.", "space.", "enroll.")


class StateTransform(nn.Module):
    """Scale and shift per state, the identity at the start."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.scale, self.shift = nn.Parameter(torch.ones(N_STATES, d)), nn.Parameter(torch.zeros(N_STATES, d))

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return x * self.scale[state].to(x.dtype) + self.shift[state].to(x.dtype)


class LoRALinear(nn.Module):
    """A frozen linear layer plus a low-rank change, zero at the start."""

    def __init__(self, base: nn.Linear, r: int) -> None:
        super().__init__()
        self.base = base
        self.lora_a = nn.Parameter(torch.randn(r, base.in_features) / base.in_features**0.5)  # x keeps its size, so steps stay small
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x.float(), self.lora_a), self.lora_b).to(x.dtype)


class StreamMix(nn.Module):
    """Rows of one meeting attend to each other at each audio token; adds nothing at the start."""

    def __init__(self, width: int, d: int, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.norm, self.down = nn.LayerNorm(width), nn.Linear(width, d)
        self.q, self.kv, self.up = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, width)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor, owner: torch.Tensor) -> torch.Tensor:
        """``x [rows, T, width]``; ``owner [rows]`` is the meeting of each row."""
        h = self.down(self.norm(x.float()))
        R, T, d = h.shape
        split = lambda t: t.reshape(R, T, self.heads, -1).permute(1, 2, 0, 3)  # noqa: E731  [T, heads, R, d]
        q = split(self.q(h))
        k, v = (split(t) for t in self.kv(h).chunk(2, dim=-1))
        same = owner[:, None] == owner[None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=same)
        return x + self.up(F.gelu(y.permute(2, 0, 1, 3).reshape(R, T, d))).to(x.dtype)


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, keep: torch.Tensor, heads: int) -> torch.Tensor:
    """``q [N, Lq, d]``, ``k, v [N, Lk, d]``, ``keep [N, Lq or 1, Lk]`` -> ``[N, Lq, d]``; a query that may read nothing gets zero."""
    N, Lq, d = q.shape
    split = lambda t: t.reshape(t.shape[0], t.shape[1], heads, -1).transpose(1, 2)  # noqa: E731
    some = keep.any(-1, keepdim=True)
    y = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=(keep | ~some)[:, None])
    return y.transpose(1, 2).reshape(N, Lq, d) * some.to(y.dtype)


class SpaceMix(nn.Module):
    """Each row reads the microphone pairs at each audio token, beside its talker's own pair pattern; adds nothing at the
    start, and nothing at all without a pair of microphones."""

    def __init__(self, width: int, d_pair: int, d: int, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.norm, self.q = nn.LayerNorm(width), nn.Linear(width, d)
        self.kv = nn.Sequential(nn.Linear(3 * d_pair, d), nn.GELU(), nn.Linear(d, 2 * d))
        self.unsolved = nn.Parameter(torch.randn(d_pair) * 0.02)
        self.up = nn.Linear(d, width)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor, owner: torch.Tensor, space: dict[str, torch.Tensor]) -> torch.Tensor:
        """``x [rows, T, width]``; ``space`` from :func:`trackc2.space.spatial_inputs`."""
        R, T, _ = x.shape
        pairs = space["pairs"][owner].float()  # [R, T, 13, p]
        s = torch.where(space["solved"][:, None, None], space["signature"].float(), self.unsolved)[:, None].expand_as(pairs)
        k, v = self.kv(torch.cat([pairs, s, pairs * s], dim=-1)).chunk(2, dim=-1)
        q = self.q(self.norm(x.float()))
        P = pairs.shape[2]
        keep = space["keep"][owner][:, None, None, :].expand(R, T, 1, P).reshape(R * T, 1, P)
        y = _attend(q.reshape(R * T, 1, -1), k.reshape(R * T, P, -1), v.reshape(R * T, P, -1), keep, self.heads).reshape(R, T, -1)
        any_pair = space["keep"][owner, 1:].any(1).to(y.dtype)[:, None, None]  # the summary token alone says nothing
        return x + (self.up(F.gelu(y)) * any_pair).to(x.dtype)


class VoiceEnroll(nn.Module):
    """Each row reads the shared encoder tokens wherever its talker speaks, marked alone or overlapped; adds nothing at the start."""

    def __init__(self, width: int, d: int, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.norm_x, self.norm_m = nn.LayerNorm(width), nn.LayerNorm(width)
        self.tag = nn.Parameter(torch.randn(2, width) * 0.02)
        self.q, self.kv = nn.Linear(width, d), nn.Linear(width, 2 * d)
        self.up = nn.Linear(d, width)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor, shared: torch.Tensor, owner: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """``x [rows, T, width]``, ``shared [meetings, T, width]``, ``state [rows, T]`` (1 only this talker, 3 both)."""
        speaks = (state == 1) | (state == 3)
        memory = self.norm_m(shared.float())[owner] + self.tag[(state == 3).long()]
        k, v = self.kv(memory).chunk(2, dim=-1)
        y = _attend(self.q(self.norm_x(x.float())), k, v, speaks[:, None, :], self.heads)
        return x + self.up(F.gelu(y)).to(x.dtype)


class StreamASR(nn.Module):
    """Wraps a loaded ``Qwen3ASRForConditionalGeneration`` (``outer``) and its processor."""

    def __init__(self, outer: Any, processor: Any, cfg: StreamConfig, verify: bool = False) -> None:
        super().__init__()
        from peft import LoraConfig, get_peft_model

        self.cfg, self.processor, self.outer, self.thinker = cfg, processor, outer, outer.thinker
        a = self.thinker.config.audio_config
        tower = AudioTower(a.d_model, a.encoder_attention_heads, a.encoder_ffn_dim, a.encoder_layers, a.downsample_hidden_size, a.output_dim)
        tower.load_state_dict(self.thinker.audio_tower.state_dict())
        self.tower = tower.to(next(outer.parameters()).device, next(outer.parameters()).dtype).eval()
        if verify:
            check_encoder(self.tower, self.thinker.audio_tower)
        self.thinker.audio_tower = None
        for p in self.parameters():
            p.requires_grad_(False)
        self.thinker.model = get_peft_model(self.thinker.model, LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, target_modules=list(LORA_TARGETS)))
        width = self.thinker.config.text_config.hidden_size
        n = min(cfg.fddt_layers, a.encoder_layers)
        self.first_state_layer = a.encoder_layers - n
        self.encoder_states = nn.ModuleList([StateTransform(a.d_model) for _ in range(n)])
        self.token_states = StateTransform(a.output_dim)
        self.mix = nn.ModuleDict({str(k): StreamMix(a.d_model, cfg.d_mix) for k in cfg.mix_layers if k <= n})
        self.space = nn.ModuleDict({str(k): SpaceMix(a.d_model, cfg.d_pair, cfg.d_space) for k in cfg.space_layers if k <= n})
        self.enroll = nn.ModuleDict({str(k): VoiceEnroll(a.d_model, cfg.d_space) for k in cfg.enroll_layers if k <= n})
        self.pairs: Any = None  # trackc2.space.PairEncoder, frozen; attached by load() (not saved with the trainable state)
        self.without: set[str] = set()  # "space" or "enroll": switched off, to measure what they give
        for layer in self.tower.layers[self.first_state_layer :]:
            layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, cfg.encoder_lora_r)
            layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, cfg.encoder_lora_r)
        self.state_head = nn.Linear(width, N_STATES)
        self.audio_token_id = int(self.thinker.config.audio_token_id)
        self._audio: torch.Tensor | None = None
        self.thinker.get_audio_features = lambda *a, **k: self._audio
        self._learnable = {n for n, p in self.named_parameters() if p.requires_grad}  # saved and loaded, trained or not
        if cfg.freeze_base:
            for name, p in self.named_parameters():
                if not name.startswith(("space.", "enroll.")):
                    p.requires_grad_(False)

    def attach_pairs(self, pairs: nn.Module) -> None:
        """The frozen pair encoder of a ``meeting`` run; kept outside ``state_dict`` so checkpoints hold only what is trained."""
        if getattr(pairs, "d_pair", self.cfg.d_pair) != self.cfg.d_pair:
            raise ValueError(f"the pair encoder is {pairs.d_pair} wide, the settings say {self.cfg.d_pair}")
        object.__setattr__(self, "pairs", pairs)

    # -- state that training owns
    def trainable_state(self) -> dict[str, torch.Tensor]:
        """Everything learned on top of the published model (also what ``freeze_base`` keeps still)."""
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k in self._learnable}

    def load_trainable(self, state: dict[str, torch.Tensor], allow_new_mix: bool = False) -> None:
        """``allow_new_mix``: C3 or C4 continuing a C2 checkpoint keeps its fresh (zero) new layers.  Frozen parts must be there too."""
        missing = self._learnable - set(state)
        if allow_new_mix:
            missing = {m for m in missing if not m.startswith(NEW_PARTS)}
        if missing or set(state) - set(self.state_dict()):
            raise ValueError(f"checkpoint does not fit, e.g. {sorted(missing)[:3]}")
        self.load_state_dict(state, strict=False)

    # -- inputs
    def spatial(self, space: dict[str, Any] | None, n_tokens: int) -> dict[str, torch.Tensor] | None:
        """``space``: ``audio [meetings, 4, S]``, ``mic_xy``, ``mask`` and ``told`` (who speaks every 0.125 s, per meeting)."""
        if not self.space or space is None or "space" in self.without:
            return None
        if self.pairs is None:
            raise RuntimeError("C4 needs the pair encoder of a meeting run (pair_from)")
        from trackc2.space import spatial_inputs

        return spatial_inputs(self.pairs, space["audio"], space["mic_xy"], space["mask"], space["told"], n_tokens)

    def audio_tokens(self, wave: torch.Tensor, owner: torch.Tensor, state: torch.Tensor,
                     space: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        """``wave [meetings, S]`` (whole seconds), ``owner [rows]``, ``state [rows, tokens]`` -> ``[rows, tokens, width]``.

        ``space``: what :meth:`spatial` gives; without it, or with one microphone, the pairs add nothing.
        """
        dtype = self.tower.conv_out.weight.dtype
        with torch.no_grad():
            x = self.tower.embed(whisper_log_mel(wave).to(dtype))
            for layer in self.tower.layers[: self.first_state_layer]:
                x = layer(x)
        shared = x
        x = x[owner]
        for k, (t, layer) in enumerate(zip(self.encoder_states, self.tower.layers[self.first_state_layer :]), 1):
            mix = self.mix[str(k)] if str(k) in self.mix else None
            enroll = self.enroll[str(k)] if str(k) in self.enroll and "enroll" not in self.without else None
            where = self.space[str(k)] if str(k) in self.space and space is not None else None

            def step(x: torch.Tensor, t: nn.Module = t, layer: nn.Module = layer, mix: nn.Module | None = mix,
                     enroll: nn.Module | None = enroll, where: nn.Module | None = where) -> torch.Tensor:
                if enroll is not None:
                    x = enroll(x, shared, owner, state)
                if where is not None:
                    x = where(x, owner, space)
                x = layer(t(x, state))
                return x if mix is None else mix(x, owner)

            x = checkpoint(step, x, use_reentrant=False) if self.training and torch.is_grad_enabled() else step(x)
        return self.token_states(self.tower.project(x), state)

    def prompt(self, n_tokens: int) -> str:
        messages = [{"role": "system", "content": ""}, {"role": "user", "content": [{"type": "audio", "audio": ""}]}]
        text = self.processor.apply_chat_template([messages], add_generation_prompt=True, tokenize=False)[0]
        return text.replace(self.processor.audio_token, self.processor.audio_token * n_tokens) + PROMPT

    def encode(self, rows: int, n_tokens: int, words: Sequence[str] | None, device: torch.device | str) -> dict[str, torch.Tensor]:
        prefix = self.prompt(n_tokens)
        tok = self.processor.tokenizer
        texts = [prefix] * rows if words is None else [prefix + w + (tok.eos_token or "") for w in words]
        out = tok(texts, return_tensors="pt", padding=True, padding_side="right")  # audio at the same place in every row
        ids, keep = out["input_ids"].to(device), out["attention_mask"].to(device)
        labels = ids.masked_fill(keep == 0, -100)
        labels[:, : len(tok([prefix])["input_ids"][0])] = -100
        return {"input_ids": ids, "attention_mask": keep, "labels": labels}

    def _prepare(self, wave: torch.Tensor, owner: torch.Tensor, state: torch.Tensor, ids: torch.Tensor,
                 space: dict[str, Any] | None = None) -> torch.Tensor:
        positions = ids == self.audio_token_id
        count = state.shape[1]
        first = int(positions[0].float().argmax())
        if not bool(positions[:, first : first + count].all()) or int(positions.sum()) != count * len(ids):
            raise ValueError("every row needs its audio placeholders at the same place")
        return self.audio_tokens(wave, owner, state, self.spatial(space, count))

    # -- training
    def loss(self, wave: torch.Tensor, owner: torch.Tensor, state: torch.Tensor, true_state: torch.Tensor,
             words: Sequence[str], space: dict[str, Any] | None = None) -> tuple[torch.Tensor, dict[str, float]]:
        b = self.encode(len(owner), state.shape[1], words, wave.device)
        audio = self._prepare(wave, owner, state, b["input_ids"], space)
        embeds = self.thinker.get_input_embeddings()(b["input_ids"])
        place = b["input_ids"] == self.audio_token_id
        embeds = embeds.masked_scatter(place[..., None].expand_as(embeds), audio.to(embeds.dtype))
        position_ids, _ = self.thinker.get_rope_index(b["attention_mask"])
        hidden = self.thinker.model(inputs_embeds=embeds, attention_mask=b["attention_mask"], position_ids=position_ids.long(),
                                    use_cache=False)[0]
        want = b["labels"][:, 1:]
        logits = self.thinker.lm_head(hidden[:, :-1][want != -100])  # only where a word is asked for
        text = F.cross_entropy(logits.float(), want[want != -100])
        first, count = int(place[0].float().argmax()), state.shape[1]
        told = self.state_head(hidden[:, first : first + count].float())
        states = F.cross_entropy(told.reshape(-1, N_STATES), true_state.reshape(-1))
        return text + self.cfg.state_weight * states, {"text": float(text.detach()), "states": float(states.detach())}

    # -- inference
    @torch.no_grad()
    def transcribe(self, wave: torch.Tensor, owner: torch.Tensor, state: torch.Tensor, space: dict[str, Any] | None = None) -> list[str]:
        """The words of every row."""
        b = self.encode(len(owner), state.shape[1], None, wave.device)
        try:
            self._audio = self._prepare(wave, owner, state, b["input_ids"], space).reshape(-1, self.token_states.scale.shape[1])
            n_mel = wave.shape[-1] // 160
            out = self.thinker.generate(
                input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                input_features=torch.zeros(len(owner), 128, 1, device=wave.device),  # read by get_audio_features, which is ours
                feature_attention_mask=torch.ones(len(owner), n_mel, dtype=torch.long, device=wave.device),
                max_new_tokens=self.cfg.max_new_tokens, do_sample=False, eos_token_id=list(EOS))
        finally:
            self._audio = None
        new = out[:, b["input_ids"].shape[1] :]
        return [t.strip() for t in self.processor.batch_decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)]


@torch.no_grad()
def check_encoder(ours: AudioTower, library: nn.Module, seconds: Sequence[int] = (3, 12, 60)) -> None:
    """Refuse to start unless our encoder gives what the library's gives, also for long recordings."""
    weight = ours.conv_out.weight
    for s in seconds:
        mel = whisper_log_mel(torch.randn(1, s * SR, device=weight.device) * 0.1).to(weight.dtype)
        x = ours.embed(mel)
        for layer in ours.layers:
            x = layer(x)
        mine = ours.project(x)[0].float()
        theirs = library(mel[0], feature_lens=torch.tensor([mel.shape[-1]], device=weight.device)).last_hidden_state.float()
        gap = float((mine - theirs).square().mean().sqrt() / theirs.square().mean().sqrt())
        print(f"[trackc2] encoder against the library, {s} s: relative difference {gap:.5f}", flush=True)
        if gap > 0.05:
            raise RuntimeError(f"the encoder differs from the library's at {s} s ({gap:.3f})")


def whole_seconds(wave: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Padded to whole seconds, and the number of audio tokens."""
    seconds = -(-wave.shape[-1] // SR)
    return F.pad(wave, (0, seconds * SR - wave.shape[-1])), seconds * TOKENS_PER_SEC


def load(cfg: StreamConfig, device: str, verify: bool = True) -> StreamASR:
    """The pinned Qwen3-ASR-1.7B in bf16 with C2's trainable parts in float32."""
    from qwen_asr import Qwen3ASRModel

    from modern_asr import QWEN_MODEL, QWEN_REVISION, model_snapshot

    asr = Qwen3ASRModel.from_pretrained(model_snapshot(QWEN_MODEL, QWEN_REVISION), dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
                                        device_map=device, attn_implementation="sdpa")
    model = StreamASR(asr.model, asr.processor, cfg, verify=verify)
    for part in (model.encoder_states, model.token_states, model.mix, model.space, model.enroll, model.state_head):
        part.to(device=device, dtype=torch.float32)
    for layer in model.tower.layers[model.first_state_layer :]:
        for lora in (layer.self_attn.q_proj, layer.self_attn.v_proj):
            lora.lora_a.data, lora.lora_b.data = lora.lora_a.data.to(device), lora.lora_b.data.to(device)
    if cfg.space_layers:
        from trackc2.space import PairEncoder

        if not cfg.pair_from:
            raise SystemExit("C4 needs pair_from: the best.pt of the meeting run whose pair encoder it reads")
        model.attach_pairs(PairEncoder.from_checkpoint(cfg.pair_from, device))
    model.thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model
