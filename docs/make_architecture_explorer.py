"""Interactive figure of the meeting model (meeting_b): writes ``docs/architecture.html``.

    python3 docs/make_architecture_explorer.py

Tensor shapes come from one forward pass of ``MeetingModel`` built from ``configs/meeting/meeting_b.json``, parameter
counts from the same model, and every code excerpt and line number from the source files as they are now; only the
sentences are written here.  Run it again whenever the model changes: an anchor that no longer matches stops it.
The earlier proposed_carry figure (`arch_static/proposed_carry.html`) now lives in index.html section 2.1, drawn by tools_make_figures.py.
"""

from __future__ import annotations

import html
import json
import math
import re
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from meeting import loss as ml  # noqa: E402
from meeting import model as mm  # noqa: E402
from meeting.config import MeetingConfig  # noqa: E402

# ---------------------------------------------------------------- the model, run once

CFG = MeetingConfig.load(REPO / "configs" / "meeting" / "meeting_b.json")
torch.manual_seed(0)
MODEL = mm.MeetingModel(CFG).eval()
T_DEMO = 39  # tokens of the demonstration input: a number no width of the model shares, so it can be written "T"
WINDOWS = -(-T_DEMO * mm.SAMPLES_PER_TOKEN // int(mm.VOICE_HOP_SEC * mm.SR))

SHAPES: dict[str, tuple[int, ...]] = {}


def _hook(name: str):  # noqa: ANN202
    def keep(_m, _i, out):  # noqa: ANN001, ANN202
        SHAPES[name] = tuple(out.shape)
    return keep


for _name in ("pair_in", "pair_layers", "pair_out", "srp_in", "space_norm", "ecapa_in", "mel_in", "voice_in",
              "voice_norm", "energy_in", "fusion_norm", "frame_out", "query_norm", "query_out", "contrast", "token_azimuth"):
    _mod = MODEL.get_submodule(_name)
    (_mod[-1] if isinstance(_mod, torch.nn.ModuleList) else _mod).register_forward_hook(_hook(_name))

with torch.no_grad():
    _audio = torch.randn(1, 4, T_DEMO * mm.SAMPLES_PER_TOKEN) * 0.1
    _mask = torch.ones(1, 4, dtype=torch.bool)
    _xy = torch.tensor([[[0.0, 0.0], [0.05, 0.0], [0.05, 0.05], [0.0, 0.05]]])
    FEAT = mm.features(_audio, _mask, None)
    OUT = MODEL(FEAT["gcc"], _xy, _mask, FEAT["voice"], FEAT["mel"], FEAT["energy"], None, FEAT["raw"])
for k in ("gcc", "raw", "mel", "energy", "voice"):
    SHAPES[k] = tuple(FEAT[k].shape)
SHAPES["audio"] = tuple(_audio.shape)
_last = OUT["layers"][-1]
for k in ("activity", "exist", "azimuth", "distance"):
    SHAPES[k] = tuple(_last[k].shape)
SHAPES["frame_embedding"] = tuple(OUT["frame_embedding"].shape)
SHAPES["position_tokens"] = tuple(OUT["position_tokens"].shape)
SHAPES["srp"] = tuple(mm.direction_map(FEAT["gcc"], _xy, _mask, CFG.n_azimuth).shape)
SHAPES["queries"] = tuple(MODEL.queries.shape)


def S(key: str) -> str:
    """A captured shape without the batch, the token count written T and the voice windows T/4."""
    dims = list(SHAPES[key])
    if dims and dims[0] == 1:
        dims = dims[1:]
    names = {T_DEMO: "T", WINDOWS: "T/4"}
    return "×".join(names.get(d, str(d)) for d in dims)


def P(*names: str) -> int:
    return sum(p.numel() for n, p in MODEL.named_parameters() if n.split(".")[0] in names)


TOTAL = sum(p.numel() for p in MODEL.parameters())
GROUPS = {
    "space": ("pair_in", "raw_in", "raw_hidden", "srp_in", "pair_cls", "no_space", "pair_layers", "pair_out", "space_layers", "space_norm"),
    "voice": ("ecapa_in", "mel_in", "voice_in", "voice_hidden", "voice_layers", "voice_norm"),
    "fuse": ("energy_in", "fusion_layers", "fusion_norm", "frame_out"),
    "dec": ("queries", "decoder", "query_norm", "query_out", "activity_bias", "exist", "azimuth", "distance"),
    "train_heads": ("token_azimuth", "contrast", "mic_out"),
}
_tops = {n.split(".")[0] for n, _ in MODEL.named_parameters()}
_grouped = [n for g in GROUPS.values() for n in g]
assert sorted(_grouped) == sorted(_tops), f"parameters not shown: {_tops ^ set(_grouped)}"
assert sum(P(*g) for g in GROUPS.values()) == TOTAL


def block_params(block: torch.nn.Module, *parts: str) -> int:
    return sum(p.numel() for n, p in block.named_parameters() if n.split(".")[0] in parts)


BT, BP, BX = MODEL.space_layers[0], MODEL.pair_layers[0], MODEL.decoder[0]

# meeting_h's extra parameters, from the code (the ASR encoder itself is frozen and not part of the model)
CFG_H = MeetingConfig.load(REPO / "configs" / "meeting" / "meeting_h.json")
ASR_EXTRA = sum(p.numel() for p in mm.MeetingModel(CFG_H).parameters()) - TOTAL

# ---------------------------------------------------------------- code excerpts

SNIPS: dict[str, dict] = {}
_FILES: dict[str, list[str]] = {}


def _lines(rel: str) -> list[str]:
    if rel not in _FILES:
        _FILES[rel] = (REPO / rel).read_text(encoding="utf-8").split("\n")
    return _FILES[rel]


def _find(rel: str, text: str, lo: int = 0, hi: int | None = None) -> int:
    lines = _lines(rel)
    hits = [i for i in range(lo, len(lines) if hi is None else hi) if text in lines[i]]
    if len(hits) != 1:
        raise SystemExit(f"{rel}: {text!r} found {len(hits)} times (expected once); update the anchor")
    return hits[0]


def _block_end(rel: str, start: int) -> int:
    lines = _lines(rel)
    indent = len(lines[start]) - len(lines[start].lstrip())
    end = start + 1
    while end < len(lines):
        s = lines[end]
        if s.strip() and len(s) - len(s.lstrip()) <= indent and not s.lstrip().startswith(")"):
            break
        end += 1
    while end > start + 1 and not lines[end - 1].strip():
        end -= 1
    return end  # exclusive


def code(rel: str, *, block: str | None = None, at: str | None = None, n: int = 1, within: str | None = None,
         focus: tuple[str, ...] = ()) -> dict:
    """An excerpt: a whole ``def``/``class`` (``block``), or ``n`` lines from the line holding ``at``.

    ``within`` names the def/class the ``at`` line must lie in; ``focus`` are texts whose lines are highlighted."""
    lo, hi = 0, None
    for part in (within.split(".") if within else []):  # "MeetingModel.forward": the method of that class
        hits = [i for i in range(lo, len(_lines(rel)) if hi is None else hi)
                if re.match(rf"\s*(def|class) {re.escape(part)}\b", _lines(rel)[i])]
        if len(hits) != 1:
            raise SystemExit(f"{rel}: {within} is ambiguous or missing ({len(hits)} matches for {part})")
        lo, hi = hits[0], _block_end(rel, hits[0])
    if block:
        hits = [i for i in range(lo, len(_lines(rel)) if hi is None else hi)
                if re.match(rf"\s*(async )?(def|class) {re.escape(block)}\b", _lines(rel)[i])]
        if len(hits) != 1:
            raise SystemExit(f"{rel}: def/class {block} found {len(hits)} times")
        start = hits[0]
        while start > 0 and _lines(rel)[start - 1].lstrip().startswith("@"):
            start -= 1
        end = _block_end(rel, hits[0])
    else:
        start = _find(rel, at, lo, hi)
        end = start + n
    key = f"{rel}:{start + 1}-{end}"
    SNIPS.setdefault(key, {"file": rel, "start": start + 1, "lines": _lines(rel)[start:end]})
    marks = []
    for f in focus:
        got = [start + 1 + i for i, s in enumerate(_lines(rel)[start:end]) if f in s]
        if not got:
            raise SystemExit(f"{rel}: focus {f!r} not in {key}")
        marks += got
    return {"key": key, "focus": sorted(set(marks))}


MODEL_PY = "meeting/model.py"
LOSS_PY = "meeting/loss.py"
TRAIN_PY = "meeting/train.py"


def M(**kw) -> dict:  # noqa: ANN003
    return code(MODEL_PY, **kw)


# ---------------------------------------------------------------- scenes

def node(id: str, col: float, row: float, label: str, sub: str = "", *, kind: str = "plain", child: str | None = None,  # noqa: A002
         desc: str = "", shape: str = "", params: int | None = None, state: str = "", train: str = "",
         codes: list | None = None, mode: str = "", glyph: str = "", w: float = 1.0, op: bool = False) -> dict:
    return {k: v for k, v in dict(id=id, col=col, row=row, label=label, sub=sub, kind=kind, child=child, desc=desc,
                                    shape=shape, params=params, state=state, train=train, codes=codes or [], mode=mode,
                                    glyph=glyph, w=w, op=op).items() if v is not None and v is not False and v != "" and v != []}  # 0 is a column


def edge(a: str, b: str, label: str = "", *, style: str = "", mode: str = "") -> dict:
    return {k: v for k, v in dict(a=a, b=b, label=label, style=style, mode=mode).items() if v}


d, p_ = CFG.d_model, CFG.d_pair
TRAINED, FROZEN, FIXED = "학습", "동결 (학습 안 함)", "학습 없음 (계산식)"
lo_m, hi_m = ml.DISTANCE_EDGES

SCENES: dict[str, dict] = {}

SCENES["root"] = dict(title="전체", desc=(
    "마이크 1~4개로 녹음한 회의에서 누가 언제 말했는지 찾고 사람마다 받아쓴다. 위치(마이크끼리의 차이)와 목소리(기준 마이크 하나)를 "
    f"따로 토큰으로 만든 뒤 {mm.SAMPLES_PER_TOKEN / mm.SR:g}초마다 더하고, 화자 질의 {CFG.n_queries}개가 그중 필요한 것을 읽는다. "
    "녹음 전체를 한 번에 보는 모델이다(실시간 아님). 테두리가 굵은 상자는 눌러서 안으로 들어갈 수 있다. "
    f"모델 파라미터 {TOTAL:,}개(meeting_b)."), nodes=[
    node("mic", 0, 1, f"마이크 1~{mm.spec.N_CHANNELS_MAX}개", "16 kHz · 좌표", kind="io", shape=f"{S('audio')} (S = 샘플 수)",
         desc="마이크 소리와 각 마이크의 좌표. 어떤 마이크가 켜졌는지는 mask로 받는다. 기준 마이크는 켜진 것 중 번호가 가장 작은 것이다.",
         train="학습 장면마다 마이크 1~4개를 같은 비율(m_weights 1:1:1:1)로 무작위로 고른다. 좌표계도 장면마다 무작위 각도로 돌린다(소리는 그대로).",
         codes=[M(block="features", focus=("ref = mask",)), code("meeting/scenes.py", block="sample_mask"), code(TRAIN_PY, block="rotate")]),
    node("feat", 1, 1, "특징 계산", "STFT 한 번 · 학습 없음", child="feat", state=FIXED,
         desc=f"STFT로 위치용 특징(지연 무늬, 마이크 원래 값)과 목소리용 특징(log-mel, 음량)을 만든다. STFT 8프레임 = {mm.SAMPLES_PER_TOKEN / mm.SR:g}초가 토큰 하나다.",
         codes=[M(block="features")]),
    node("space", 2, 0, "위치 경로", "쌍 어텐션 → 시간 어텐션", kind="space", child="space", params=P(*GROUPS["space"]), state=TRAINED,
         shape=f"{S('gcc')} → {S('position_tokens')}",
         desc="켜진 마이크 쌍마다 소리가 닿는 시간 차를 읽어, 시각마다 '지금 소리가 어디서 오나'를 256차 토큰 하나로 만든다. 마이크가 몇 개든 쌍 어텐션이 하나로 모은다.",
         train=f"마이크 원래 값을 종류별로 세션 통째로 뺀다: 위상 차 {CFG.drop_phase:.0%}, 크기 차 {CFG.drop_difference:.0%}, 절대 크기 {CFG.drop_level:.0%}. 위치 토큰만으로 방위를 맞히는 손실이 따로 붙는다."),
    node("voice", 2, 1, "목소리 경로", "ECAPA(동결) + log-mel", kind="voice", child="voice", params=P(*GROUPS["voice"]), state=TRAINED,
         shape=f"{S('voice')} + {S('mel')} → {S('position_tokens')}",
         desc="기준 마이크 하나로 '지금 누구 목소리인가'를 256차 토큰으로 만든다. 사전학습한 ECAPA는 동결하고, 그 위의 작은 층만 학습한다.",
         train=f"마이크가 2개 이상이면 목소리 토큰을 가린다: 세션의 {CFG.voice_full_mask_prob:.0%}는 통째로, 나머지는 0.5~3초 구간을 전체의 {CFG.voice_span_mask:.0%}까지. 목소리를 막아야 위치를 배울 이유가 생긴다."),
    node("energy", 2, 2, "음량", "기준 마이크", shape=S("energy"), state=FIXED,
         desc="토큰마다 이 녹음에서 가장 큰 소리보다 몇 dB 작은지(−60 dB에서 자름). 지금 누가 말하고 있는지의 단서다.",
         train=f"학습 때는 턴마다 음량을 ±{CFG.turn_gain_jitter_db:g} dB 흔든다. 음량만으로 사람을 가르지 못하게 하려는 것이다.",
         codes=[M(block="token_energy")]),
    node("fuse", 3, 1, "합치기 + Fusion ×3", "시각별로 더함", child="fuse", params=P(*GROUPS["fuse"]), state=TRAINED,
         shape=f"3 × {S('position_tokens')} → {S('frame_out')}",
         desc="같은 시각의 위치·목소리·음량 토큰을 더한 뒤 시간 어텐션 3층을 지난다. 따로 된 토큰을 나란히 놓는 게 아니라 한 시각의 목소리와 자리를 한 벡터에 묶는다."),
    node("dec", 4, 1, f"화자 질의 {CFG.n_queries}개", f"디코더 ×{CFG.n_decoder_layers}", kind="out", child="dec", params=P(*GROUPS["dec"]), state=TRAINED,
         shape=f"{S('queries')} → {S('activity')}",
         desc=f"학습되는 질의 {CFG.n_queries}개가 시각 표현을 교차 어텐션으로 읽는다. 질의마다 '사람인가, 언제 말하나, 어느 방향·거리인가'를 답하고, 사람이라고 답한 질의 수가 인원 수다.",
         glyph="act"),
    node("post", 5, 1, "후처리", "0.25초 창 · 인원 수", state=FIXED,
         desc=("마지막 층의 답만 쓴다. 존재 로짓이 0보다 크면 사람 후보. 0.125초 토큰 둘을 묶은 0.25초 창마다 가장 확신하는 질의가 그 창의 화자다. "
               f"창 2개 이상에서 이긴 질의만 남기되, 늘 겹쳐 말해 한 번도 이기지 못한 사람도 다른 질의와 시간이 {mm.DUPLICATE_IOU:.0%} 넘게 겹치지 않으면 남긴다. "
               "방향은 36칸 확률을 원형으로 평균한 값이다."),
         codes=[M(block="decode"), M(block="circular_peak")]),
    node("asr", 6, 1, "받아쓰기", "동결 Qwen3-ASR · 별도 단계", kind="ext", state=FROZEN,
         desc=("모델 밖의 다음 단계다. 화자 구간을 기준 마이크에서 잘라(cut) 내거나 마이크 여럿으로 분리해(GSS, 2개 이상) 동결 Qwen3-ASR에 넣고 cpWER로 채점한다. "
               "모든 방식이 같은 전사기를 쓰므로 차이는 '누가 언제'와 넣어 준 소리에서만 난다."),
         codes=[code("meeting_asr.py", at='"""From "who spoke when" to words', n=13)]),
    node("scene", 0, 0, "장면 만들기", "매번 새로 합성", kind="train", mode="train",
         desc=(f"학습 장면은 LibriSpeech 목소리를 시뮬레이션한 방에 놓아 매번 새로 만든다. 쌍둥이 {CFG.twin_prob:.0%}(같은 사람 목소리를 다른 자리에 한 번 더, 마이크 2개 이상일 때만), "
               f"같은 성별만 {CFG.similar_prob:.0%}, 겹쳐 말하기 {CFG.overlap_prob:.0%}, 잡음 {CFG.noise_prob:.0%}(SNR {CFG.snr_db[0]:g}~{CFG.snr_db[1]:g} dB), 턴마다 자리 흔들기 {CFG.move_prob:.0%}. "
               f"마이크마다 음량과 스펙트럼 기울기도 ±{CFG.level_jitter_db:g} dB 흔든다(휴대폰 자동 음량 조절 흉내). 쌍둥이는 목소리로는 못 가르고 위치로만 가를 수 있다."),
         codes=[code("meeting/scenes.py", at="mask = sample_mask(rng, cfg.m_weights)", n=6), code(TRAIN_PY, block="jitter_levels")]),
    node("loss", 4, 2.2, "손실", "층마다 · 짝 맞춤 뒤", kind="loss", mode="train",
         desc=(f"질의와 실제 화자를 헝가리안 방식으로 짝지은 뒤 디코더 {CFG.n_decoder_layers}층 모두에서: 존재 BCE + 활동 2×BCE + Dice, 마이크 2개 이상이면 방위 0.3×CE와 거리 0.1×CE. "
               "여기에 위치 토큰만으로 방위 맞히기 0.3, 시각 임베딩 대조 0.3을 더한다. "
               f"세션의 {CFG.clean_prob:.0%}는 아무것도 가리지 않는다(실제 사용 조건)."),
         codes=[code(TRAIN_PY, block="loss_of")]),
], edges=[
    edge("mic", "feat"), edge("feat", "space"), edge("feat", "voice"), edge("feat", "energy"),
    edge("space", "fuse"), edge("voice", "fuse"), edge("energy", "fuse"), edge("fuse", "dec"), edge("dec", "post"),
    edge("post", "asr"),
    edge("scene", "mic", style="train", mode="train"),
    edge("loss", "dec", style="train", mode="train"), edge("loss", "fuse", style="train", mode="train"),
])

SCENES["feat"] = dict(title="특징 계산", parent="root", desc=(
    f"학습하는 부분이 없다. 창 {mm.N_FFT}점({mm.N_FFT / mm.SR * 1000:g} ms), 간격 {mm.HOP}점({mm.HOP / mm.SR * 1000:.1f} ms)의 STFT를 쓰고, "
    f"{mm.FRAMES_PER_TOKEN}프레임을 묶어 {mm.SAMPLES_PER_TOKEN / mm.SR:g}초 토큰 하나로 만든다. 위치 특징은 4채널의 순서쌍 12개를 늘 계산하고, 꺼진 마이크가 낀 쌍은 모델 안에서 뺀다."),
    nodes=[
    node("audio", 0, 1.5, "4채널 소리", "", kind="io", shape=S("audio"), desc="꺼진 마이크도 계산은 한다. 무엇을 쓸지는 mask가 정한다.",
         codes=[M(block="features")]),
    node("stft", 1, 1.5, "STFT", f"{mm.N_FFT}점 · hop {mm.HOP} · 8프레임=토큰", state=FIXED,
         desc=f"Hann 창 {mm.N_FFT}점, 간격 {mm.HOP}점. 토큰 하나 = {mm.FRAMES_PER_TOKEN}프레임 = {mm.SAMPLES_PER_TOKEN}샘플.",
         codes=[code("meeting/config.py", at="HOP = ", n=3), M(at="X = torch.stft(x.reshape(B * C, -1), N_FFT, HOP", within="pair_delays", n=2)]),
    node("gcc", 2, 0, "PHAT 지연 무늬", f"쌍 12개 × 지연 {mm.N_LAGS}칸", kind="space", shape=S("gcc"), state=FIXED,
         desc=(f"두 마이크의 교차 스펙트럼에서 크기를 지우고(PHAT) 위상만 남긴 뒤, ±{mm.MAX_LAG}샘플(±{mm.MAX_LAG / mm.SR * 1000:.3f} ms)을 {mm.LAG_STEP}샘플 간격 "
               f"{mm.N_LAGS}칸에서 읽는다. 소리 크기나 음색과 상관없이 '어느 마이크에 먼저 닿았나'만 남는다."),
         codes=[M(block="pair_delays")]),
    node("raw", 2, 1, "마이크 원래 값", "40 mel 대역 × 3종", kind="space", shape=S("raw"), state=FIXED,
         desc=(f"쌍마다 {mm.N_MELS}개 mel 대역의 위상 차(cos·sin, {mm.RAW_SIZE['phase']}), 크기 차(dB/10, {mm.RAW_SIZE['difference']}), "
               f"두 번째 마이크의 정규화한 절대 크기({mm.RAW_SIZE['level']}). 절대 크기는 마이크마다 따로 정규화해 꺼진 마이크의 값이 섞이지 않는다."),
         codes=[M(block="pair_raw")]),
    node("mel", 2, 2, "log-mel", f"기준 마이크 · {mm.N_MELS}대역 × 8프레임", kind="voice", shape=S("mel"), state=FIXED,
         desc="기준 마이크 하나의 log-mel. 녹음마다 평균 0, 분산 1로 맞춘다. 목소리 경로로 간다.",
         codes=[M(block="log_mel")]),
    node("en", 2, 3, "음량", "토큰마다 dB", shape=S("energy"), state=FIXED,
         desc="토큰마다 RMS를 녹음의 최댓값 대비 dB로 바꾸고 −60 dB에서 자른 뒤 크기를 맞춘다.", codes=[M(block="token_energy")]),
], edges=[edge("audio", "stft"), edge("stft", "gcc"), edge("stft", "raw"), edge("stft", "mel"), edge("audio", "en")])

SCENES["space"] = dict(title="위치 경로", parent="root", desc=(
    "마이크 쌍을 따로 본 뒤(쌍 어텐션) 시각마다 하나로 모으고(CLS), 앞뒤 시간을 본다(시간 어텐션). 꺼진 마이크가 낀 쌍은 어텐션에서 빠지므로 "
    "마이크 2~4개 어느 배치든 같은 모델로 된다. 마이크가 1개면 쌍이 없어서 학습된 벡터 하나(no_space)를 낸다."), nodes=[
    node("gin", 0, 0, "지연 무늬 + 좌표 차", "쌍마다", kind="io", shape=f"12×T×{mm.N_LAGS + 2}",
         desc="쌍마다 PHAT 지연 무늬(×10)에 두 마이크의 좌표 차(0.1 m 단위)를 붙인다. 좌표를 알아야 지연을 방향으로 읽을 수 있다.",
         codes=[M(block="pair_offsets"), M(at="x = self.pair_in(torch.cat([gcc * 10.0, offset]", within="position_tokens")]),
    node("rin", 0, 1, "마이크 원래 값", "3종", kind="io", shape=S("raw"),
         desc="위상 차 · 크기 차 · 절대 크기. 특징 계산 단계에서 왔다.", codes=[M(block="pair_raw")]),
    node("pin", 1, 0, "pair_in", f"MLP {mm.N_LAGS + 2}→{p_}", kind="space", params=P("pair_in"), shape=S("pair_in"), state=TRAINED,
         desc="쌍마다 같은 MLP(Linear → LayerNorm → GELU → Linear). 어느 쌍이든 가중치를 공유한다.",
         codes=[M(at="self.pair_in = nn.Sequential("), M(at="x = self.pair_in(", within="position_tokens")]),
    node("rinm", 1, 1, "raw_in ×3", f"종류별 MLP → {p_}", kind="space", params=P("raw_in", "raw_hidden"), state=TRAINED,
         desc="위상 차·크기 차·절대 크기마다 MLP가 따로 있고, 결과를 pair_in 출력에 더한다.",
         train=(f"종류마다 세션 통째로 뺀다(위상 {CFG.drop_phase:.0%}, 크기 차 {CFG.drop_difference:.0%}, 절대 크기 {CFG.drop_level:.0%}). 뺀 자리는 학습된 벡터(raw_hidden)로 채운다. "
                "절대 크기는 목소리를 담고 있어서 목소리를 가린 곳에서도 함께 가린다. 셋 중 하나만 있어도 되게 만들려는 것이다."),
         codes=[M(at="self.raw_in = nn.ModuleDict("), M(at="for kind, part in zip(RAW_KINDS, raw.split(", within="position_tokens", n=8), code(LOSS_PY, block="raw_hiding")]),
    node("cls", 2, 0, "CLS 붙이기", f"쌍 12 + CLS 1", kind="space", params=P("pair_cls"), shape=f"T×13×{p_}", state=TRAINED,
         desc="시각마다 쌍 토큰 12개 앞에 늘 켜져 있는 CLS 토큰을 하나 붙인다. 쌍 어텐션이 끝나면 이 자리에 모인 것만 읽는다.",
         codes=[M(at="x = torch.cat([self.pair_cls.expand(", within="position_tokens", n=3, focus=("pair_cls",))]),
    node("pattn", 3, 0, f"쌍 어텐션 ×{CFG.n_pair_layers}", "4헤드 · 꺼진 쌍 제외", kind="space", child="block_pair", params=P("pair_layers"),
         shape=f"T×13×{p_}", state=TRAINED,
         desc="한 시각의 쌍 13개(CLS 포함)끼리 어텐션한다. 시간은 섞지 않는다. 꺼진 마이크가 낀 쌍은 keep 마스크로 가려서 아무도 읽지 않는다.",
         codes=[M(at="keep = torch.cat([active.new_ones(B, 1), active]", within="position_tokens", n=3)]),
    node("pout", 4, 0, "13 → 1", f"CLS만 읽음 · {p_}→{d}", kind="space", params=P("pair_out"), shape=f"T×13×{p_} → {S('pair_out')}", state=TRAINED,
         glyph="pairs",
         desc="CLS 자리만 꺼내 LayerNorm → Linear로 256차로 올린다. 마이크 쌍 축이 여기서 사라진다. 마이크가 2개든 4개든 시각마다 벡터 하나다.",
         codes=[M(at="self.pair_out = nn.Sequential("), M(at="x = self.pair_out(x[:, 0])", within="position_tokens")]),
    node("srp", 3, 1, "SRP 방향 지도", f"{CFG.n_azimuth}방위 · 계산식", kind="space", shape=S("srp"), state=FIXED,
         desc=("방위마다 '먼 소리가 거기서 왔다면 쌍마다 지연이 얼마일까'를 좌표로 계산해 그 자리의 지연 무늬 값을 읽고, 켜진 쌍끼리 평균한다. "
               "마이크 2개면 거울상 두 방향이 똑같이 나온다(그대로 둔다)."),
         codes=[M(block="direction_map")]),
    node("srpin", 4, 1, "srp_in", f"MLP {CFG.n_azimuth}→{d}", kind="space", params=P("srp_in"), shape=S("srp_in"), state=TRAINED,
         desc="방향 지도를 256차로 올려 쌍 어텐션 결과에 더한다. 켜진 쌍이 없으면 더하지 않는다.",
         codes=[M(at="if self.cfg.use_srp:", within="position_tokens", n=4)]),
    node("plus", 5, 0, "⊕", "", op=True, desc="쌍 어텐션 결과 + 방향 지도.", codes=[M(at="x = x + self.srp_in(srp", within="position_tokens")]),
    node("stime", 6, 0, f"Space 층 ×{CFG.n_space_layers}", "시간 어텐션 · RoPE", kind="space", child="block_time", params=P("space_layers"),
         shape=S("position_tokens"), state=TRAINED,
         desc="이제 시각마다 토큰 하나. 녹음 전체의 앞뒤 시각을 보며 위치 정보를 다듬는다.",
         codes=[M(at="for layer in self.space_layers:", within="position_tokens", n=2)]),
    node("sout", 7, 0, "위치 토큰", "space_norm · M=1이면 no_space", kind="io", params=P("space_norm", "no_space"), shape=S("position_tokens"), state=TRAINED,
         desc="LayerNorm을 거쳐 내보낸다. 켜진 쌍이 하나도 없으면(마이크 1개) 층의 출력 대신 학습된 벡터 no_space 하나를 낸다.",
         codes=[M(at="x = self.space_norm(x)", within="position_tokens", n=3)]),
    node("tokaz", 7, 1.3, "토큰 방위 손실", "위치 토큰만으로", kind="loss", mode="train", params=P("token_azimuth"), shape=S("token_azimuth"),
         desc="한 사람만 말하는 순간(마이크 2개 이상)에 위치 토큰만 보고 그 사람의 방위를 36칸 중에서 맞힌다(정답은 약 10° 폭의 부드러운 분포). 손실 가중치 0.3. 추론 때는 쓰지 않는다.",
         codes=[code(LOSS_PY, block="token_azimuth_loss"), code(LOSS_PY, block="azimuth_targets")]),
], edges=[
    edge("gin", "pin"), edge("rin", "rinm"), edge("pin", "cls"), edge("rinm", "cls", "더함"), edge("cls", "pattn"), edge("pattn", "pout"),
    edge("gin", "srp", "지연 무늬"), edge("srp", "srpin"), edge("pout", "plus"), edge("srpin", "plus"), edge("plus", "stime"), edge("stime", "sout"),
    edge("sout", "tokaz", style="train", mode="train"),
])

SCENES["voice"] = dict(title="목소리 경로", parent="root", desc=(
    "기준 마이크 하나만 쓴다. 사전학습한 ECAPA(동결)의 192차 목소리 벡터와 log-mel을 각각 256차로 올려 더하고, 시간 어텐션 1층을 지난다."), nodes=[
    node("wave", 0, 0, "기준 마이크 소리", "", kind="io", desc="켜진 마이크 중 번호가 가장 작은 것.", codes=[M(at="ref = mask.float().argmax(1)", within="features", n=2)]),
    node("ecapa", 1, 0, "ECAPA", f"{mm.VOICE_WINDOW_SEC:g}초 창 · {mm.VOICE_HOP_SEC:g}초마다", kind="voice", shape=S("voice"), state=FROZEN,
         desc=(f"VoxCeleb으로 사전학습한 화자 인식 모델(speechbrain spkrec-ecapa-voxceleb). {mm.VOICE_WINDOW_SEC:g}초를 {mm.VOICE_HOP_SEC:g}초마다 넣어 "
               f"{mm.VOICE_DIM}차 단위 벡터를 얻는다. nn.Module이 아니어서 학습되지도 체크포인트에 저장되지도 않는다."),
         codes=[M(block="VoiceEncoder")]),
    node("interp", 2, 0, "토큰 시각으로 보간", f"{mm.VOICE_HOP_SEC:g}초 → {mm.SAMPLES_PER_TOKEN / mm.SR:g}초", kind="voice", shape=f"T×{mm.VOICE_DIM}", state=FIXED,
         desc="0.5초 간격의 창 중심 시각을 기준으로 토큰 시각에 선형 보간한다. 양 끝은 마지막 값을 유지한다.", codes=[M(block="voice_at_tokens")]),
    node("ein", 3, 0, "ecapa_in", f"{mm.VOICE_DIM}→{d} + LN", kind="voice", params=P("ecapa_in"), shape=S("ecapa_in"), state=TRAINED,
         desc="ECAPA 벡터를 모델 폭으로 올린다.", codes=[M(at="self.ecapa_in = nn.Sequential(")]),
    node("melv", 0, 1, "log-mel", "기준 마이크", kind="io", shape=S("mel"), desc="특징 계산 단계에서 왔다.", codes=[M(block="log_mel")]),
    node("melin", 3, 1, "mel_in", f"{mm.FRAMES_PER_TOKEN * mm.N_MELS}→{d} + LN", kind="voice", params=P("mel_in"), shape=S("mel_in"), state=TRAINED,
         desc="토큰 하나의 log-mel(40대역 × 8프레임)을 펴서 모델 폭으로 올린다. ECAPA가 못 담는 짧은 음색 변화를 보탠다.",
         codes=[M(at="self.mel_in = nn.Sequential(")]),
    node("vin", 4, 0, "더하고 voice_in", "GELU · Linear", kind="voice", params=P("voice_in", "voice_hidden"), shape=S("voice_in"), state=TRAINED,
         desc="두 입력을 더한 뒤 GELU → Linear.",
         train=(f"가린 토큰은 학습된 벡터 하나(voice_hidden)로 바꾼다. 마이크 2개 이상이고 가리는 세션이면, {CFG.voice_full_mask_prob:.0%}는 통째로, 나머지는 0.5~3초 구간을 "
                f"전체의 {CFG.voice_span_mask:.0%}까지 가린다. 마이크 1개일 때는 목소리밖에 없으므로 가리지 않는다."),
         codes=[M(block="voice_tokens", focus=("voice_hidden",)), code(LOSS_PY, block="voice_hiding")]),
    node("vl", 5, 0, f"Voice 층 ×{CFG.n_voice_layers}", "시간 어텐션 · RoPE", kind="voice", child="block_time", params=P("voice_layers"), state=TRAINED,
         shape=S("voice_norm"), desc="녹음 전체의 앞뒤를 보며 목소리 표현을 다듬는다.",
         codes=[M(at="for layer in self.voice_layers:", within="voice_tokens", n=2)]),
    node("vout", 6, 0, "목소리 토큰", "voice_norm", kind="io", params=P("voice_norm"), shape=S("voice_norm"), state=TRAINED,
         desc="LayerNorm을 거쳐 합치기 단계로 간다.", codes=[M(at="return self.voice_norm(x)", within="voice_tokens")]),
], edges=[edge("wave", "ecapa"), edge("ecapa", "interp"), edge("interp", "ein"), edge("melv", "melin"), edge("ein", "vin"),
          edge("melin", "vin", "더함"), edge("vin", "vl"), edge("vl", "vout")])

SCENES["fuse"] = dict(title="합치기 + Fusion", parent="root", desc=(
    "같은 시각의 위치·목소리·음량 토큰을 더해 한 벡터로 만든 뒤 시간 어텐션 3층을 지난다. 한 시각의 목소리와 자리가 같은 벡터 안에 있으므로, "
    "뒤의 질의가 '이 목소리가 이 자리에서'를 함께 읽는다."), nodes=[
    node("s", 0, 0, "위치 토큰", "", kind="space", shape=S("position_tokens"), desc="위치 경로의 출력."),
    node("v", 0, 1, "목소리 토큰", "", kind="voice", shape=S("voice_norm"), desc="목소리 경로의 출력."),
    node("e", 0, 2, "음량 → energy_in", f"Linear 1→{d}", params=P("energy_in"), shape=S("energy_in"), state=TRAINED,
         desc="토큰 음량을 모델 폭으로 올린다.", codes=[M(at="self.energy_in = nn.Linear(")]),
    node("asrh", 0, 3, "ASR 은닉", "meeting_h만", kind="ext", params=ASR_EXTRA, state="동결 인코더 + 학습되는 섞기",
         desc=("meeting_h에서만 쓴다. 동결 Qwen3-ASR-1.7B 인코더의 2·4·8·12·18·24층 은닉을 학습 가중치로 섞고 LayerNorm → Linear 1024→256으로 더한다. "
               "Linear를 0으로 초기화해 처음에는 없는 것과 같다. 목소리를 가린 곳에서는 함께 가린다(은닉에 목소리가 담겨 있으므로). 파라미터 수는 meeting_h에서 늘어나는 양이다."),
         codes=[M(at="if cfg.asr:", within="MeetingModel.__init__", n=7), M(at="if self.cfg.asr and asr is not None:", within="MeetingModel.forward", n=4)]),
    node("add", 1, 1, "⊕", "", op=True, desc="시각마다 위치 + 목소리 + 음량(+ ASR 은닉).", codes=[M(at="frames = s + v + self.energy_in(", within="MeetingModel.forward")]),
    node("fl", 2, 1, f"Fusion 층 ×{CFG.n_fusion_layers}", "시간 어텐션 · RoPE", child="block_time", params=P("fusion_layers"), shape=S("fusion_norm"), state=TRAINED,
         desc="합친 토큰으로 녹음 전체의 앞뒤를 본다.", codes=[M(at="for layer in self.fusion_layers:", within="MeetingModel.forward", n=2)]),
    node("fo", 3, 1, "시각 표현", "fusion_norm → frame_out", kind="io", params=P("fusion_norm", "frame_out"), shape=S("frame_out"), state=TRAINED,
         desc="LayerNorm 뒤 Linear 하나. 질의가 '언제 말하나'를 답할 때 시각마다 내적하는 상대다. 디코더의 교차 어텐션은 frame_out 앞의 값(정규화된 frames)을 읽는다.",
         codes=[M(at="frames = self.fusion_norm(frames)", within="MeetingModel.forward", n=2)]),
    node("con", 3, 2.3, "대조 임베딩", f"contrast {d}→128", kind="loss", mode="train", params=P("contrast"), shape=S("frame_embedding"),
         desc="한 사람만 말하는 시각의 임베딩이 같은 녹음의 그 사람 평균과 가깝고 다른 사람 평균과 멀어지게 한다(온도 10). 손실 가중치 0.3. 추론 때는 쓰지 않는다.",
         codes=[code(LOSS_PY, block="contrast_loss"), M(at='"frame_embedding": F.normalize(self.contrast(', within="MeetingModel.forward")]),
], edges=[edge("s", "add"), edge("v", "add"), edge("e", "add"), edge("asrh", "add", style="dash"), edge("add", "fl"), edge("fl", "fo"),
          edge("fl", "con", style="train", mode="train")])

SCENES["dec"] = dict(title="화자 질의 디코더", parent="root", desc=(
    f"질의 {CFG.n_queries}개는 학습되는 벡터다. 층마다 시각 표현을 교차 어텐션으로 읽고 질의끼리 자기 어텐션을 한다. "
    f"{CFG.n_decoder_layers}층 모두가 답을 내고, 학습 때는 모든 층의 답에 손실을 준다. 사람이 {CFG.n_queries}명보다 적으면 남는 질의는 '사람 아님'을 답한다."), nodes=[
    node("q", 0, 0, f"질의 {CFG.n_queries}개", "학습되는 벡터", kind="io", params=P("queries"), shape=S("queries"), state=TRAINED,
         desc="녹음마다 같은 질의에서 시작한다. 어느 질의가 어느 사람을 맡을지는 정해져 있지 않다.", codes=[M(at="self.queries = nn.Parameter(")]),
    node("fr", 0, 1, "시각 표현", "Fusion 출력", kind="io", shape=S("fusion_norm"), desc="교차 어텐션이 읽는 기억(memory)."),
    node("dl", 1, 0, f"디코더 층 ×{CFG.n_decoder_layers}", "교차 → 자기 어텐션", kind="out", child="block_cross", params=P("decoder"), shape=S("queries"), state=TRAINED,
         desc="한 층: 교차 어텐션(질의가 시각 표현을 읽음) → 자기 어텐션(질의끼리) → FFN. 위치 부호는 없다.",
         codes=[M(at="self.decoder = nn.ModuleList("), M(at="for layer in self.decoder:", within="MeetingModel.forward", n=3)]),
    node("act", 3, 0, "활동", "질의 · 시각 내적", kind="out", glyph="act", params=P("query_out", "activity_bias", "query_norm"), shape=S("activity"), state=TRAINED,
         desc=f"query_norm → query_out(MLP)으로 바꾼 질의와 시각 표현(frame_out)을 시각마다 내적해 √{d}로 나누고 편향(−1에서 시작)을 더한다. 질의마다 '언제 말하나'가 된다.",
         codes=[M(at="n = self.query_norm(q)", within="MeetingModel.forward", n=4, focus=("einsum",))]),
    node("ex", 3, 1, "존재", "Linear 256→1", kind="out", params=P("exist"), shape=S("exist"), state=TRAINED,
         desc="이 질의가 실제 사람인가. 사람이라고 답한 질의 수가 인원 수다.", codes=[M(at="self.exist = nn.Linear(")]),
    node("az", 3, 2, "방위", f"{CFG.n_azimuth}칸 (10°)", kind="out", params=P("azimuth"), shape=S("azimuth"), state=TRAINED,
         desc="이 사람이 어느 방향에 있나. 학습은 마이크 2개 이상일 때만.", codes=[M(at="self.azimuth, self.distance = nn.Linear(")]),
    node("dist", 3, 3, "거리", f"{CFG.n_distance}칸 · {lo_m:g}~{hi_m:g} m 로그", kind="out", params=P("distance"), shape=S("distance"), state=TRAINED,
         desc=f"배열에서 얼마나 먼가. {lo_m:g}~{hi_m:g} m를 로그 간격 {CFG.n_distance}칸으로 나눈다. 학습은 마이크 2개 이상일 때만.",
         codes=[code(LOSS_PY, block="distance_targets")]),
    node("dloss", 4.4, 1.5, "층마다 손실", "헝가리안 짝 맞춤", kind="loss", mode="train",
         desc=("층마다 질의와 실제 화자를 짝짓는다(비용: 활동 BCE·Dice − 존재 확률). 짝이 된 질의는 존재 1, 나머지는 0(가중치 낮춤). "
               "활동은 2×BCE + Dice, 마이크 2개 이상이면 방위 0.3×CE + 거리 0.1×CE. 네 층의 평균."),
         codes=[code(LOSS_PY, block="match"), code(LOSS_PY, block="talker_loss")]),
], edges=[edge("q", "dl"), edge("fr", "dl", "기억"), edge("dl", "act"), edge("dl", "ex"), edge("dl", "az"), edge("dl", "dist"),
          edge("fr", "act", "frame_out"),
          edge("dloss", "act", style="train", mode="train"), edge("dloss", "ex", style="train", mode="train"),
          edge("dloss", "az", style="train", mode="train"), edge("dloss", "dist", style="train", mode="train")])


def block_scene(key: str, title: str, parent_hint: str, blk: torch.nn.Module, width: int, heads: int, rope: bool, cross: bool,
                where: str, keep: bool) -> dict:
    att_desc = (f"{heads}헤드 어텐션. q·kv·out 세 Linear. " + ("RoPE로 상대 시간만 보므로 녹음 길이가 달라도 된다. " if rope else "위치 부호가 없다(순서가 상관없는 집합). ")
                + ("꺼진 마이크가 낀 쌍은 keep 마스크로 가린다(CLS는 늘 켜짐). " if keep else ""))
    att_codes = [M(block="Attention", focus=("rotary(",) if rope else ("scaled_dot_product_attention",))] + ([M(block="rotary")] if rope else [])
    nodes, edges = [], []
    c = 0
    nodes.append(node("x", c, 0, "입력", f"{'질의' if cross else '토큰'} ×{width}", kind="io", desc=where))
    prev = "x"
    if cross:
        c += 1
        nodes.append(node("nx", c, 0, "LayerNorm", "", params=block_params(blk, "nx"), state=TRAINED, desc="교차 어텐션 앞 정규화.",
                          codes=[M(at="x = x + self.drop(self.cross(self.nx(x), memory))", within="Block")]))
        edges.append(edge(prev, "nx"))
        c += 1
        nodes.append(node("xatt", c, 0, "교차 어텐션", f"{heads}헤드 · 시각 표현을 읽음", kind="out", params=block_params(blk, "cross"), state=TRAINED,
                          desc="질의가 q, 시각 표현이 k·v. 질의마다 녹음 전체에서 자기 사람의 시각을 찾는다. 위치 부호 없음.",
                          codes=[M(block="Attention"), M(at="x = x + self.drop(self.cross(self.nx(x), memory))", within="Block")]))
        nodes.append(node("mem", c, 1, "시각 표현", "Fusion 출력", kind="io", desc="교차 어텐션의 k·v."))
        edges += [edge("nx", "xatt"), edge("mem", "xatt", "k, v")]
        c += 0.62
        nodes.append(node("a0", c, 0, "⊕", "", op=True, desc="잔차 더하기.", codes=[M(at="x = x + self.drop(self.cross(", within="Block")]))
        edges += [edge("xatt", "a0"), edge("x", "a0", style="res")]
        prev = "a0"
    c += 0.62 if cross else 1
    nodes.append(node("n1", c, 0, "LayerNorm", "", params=block_params(blk, "n1"), state=TRAINED, desc="어텐션 앞 정규화(pre-norm).",
                      codes=[M(at="x = x + self.drop(self.att(self.n1(x), keep=keep))", within="Block")]))
    edges.append(edge(prev, "n1"))
    c += 1
    nodes.append(node("att", c, 0, "자기 어텐션", f"{heads}헤드" + (" · RoPE" if rope else "") + (" · keep" if keep else ""), kind="space" if keep else "plain",
                      params=block_params(blk, "att"), state=TRAINED, desc=att_desc + ("질의끼리 서로 본다." if cross else ""),
                      codes=att_codes))
    edges.append(edge("n1", "att"))
    c += 0.62
    nodes.append(node("a1", c, 0, "⊕", "", op=True, desc="잔차 더하기.", codes=[M(at="x = x + self.drop(self.att(", within="Block")]))
    edges += [edge("att", "a1"), edge(prev, "a1", style="res")]
    c += 0.62
    nodes.append(node("n2", c, 0, "LayerNorm", "", params=block_params(blk, "n2"), state=TRAINED, desc="FFN 앞 정규화.",
                      codes=[M(at="return x + self.drop(self.ff(self.n2(x)))", within="Block")]))
    edges.append(edge("a1", "n2"))
    c += 1
    nodes.append(node("ff", c, 0, "FFN", f"{width}→{4 * width}→{width} · GELU", params=block_params(blk, "ff"), state=TRAINED,
                      desc="토큰마다 따로 적용하는 2층 MLP(Dropout 포함).", codes=[M(at="self.ff = nn.Sequential(", within="Block")]))
    edges.append(edge("n2", "ff"))
    c += 0.62
    nodes.append(node("a2", c, 0, "⊕", "", op=True, desc="잔차 더하기.", codes=[M(at="return x + self.drop(self.ff(", within="Block")]))
    edges += [edge("ff", "a2"), edge("a1", "a2", style="res")]
    c += 0.62
    nodes.append(node("y", c, 0, "출력", f"×{width}", kind="io", desc="다음 층으로.", codes=[M(block="Block")]))
    edges.append(edge("a2", "y"))
    total = sum(p.numel() for p in blk.parameters())
    return dict(title=title, parent=parent_hint, desc=(
        f"{where} 한 층의 파라미터 {total:,}개. 앞 정규화(pre-norm) 트랜스포머 층: 어텐션과 FFN 앞에 LayerNorm, 뒤에 잔차 연결. "
        "녹음 전체를 한 번에 보며 미래 시각도 본다."), nodes=nodes, edges=edges)


SCENES["block_time"] = block_scene("block_time", "시간 어텐션 층", "root", BT, d, CFG.n_heads, True, False,
                                   "Space ×3 · Voice ×1 · Fusion ×3이 같은 구조를 쓴다(가중치는 따로).", False)
SCENES["block_pair"] = block_scene("block_pair", "쌍 어텐션 층", "space", BP, p_, 4, False, False,
                                   f"위치 경로의 쌍 어텐션 ×{CFG.n_pair_layers}. 한 시각의 쌍 13개(CLS 포함)끼리만 본다.", True)
SCENES["block_cross"] = block_scene("block_cross", "디코더 층", "dec", BX, d, CFG.n_heads, False, True,
                                    f"화자 질의 디코더 ×{CFG.n_decoder_layers}.", False)

# every child must exist; a block scene reached from several places goes back to where it came from (kept by the page)
for sid, sc in SCENES.items():
    for nd in sc["nodes"]:
        if nd.get("child") and nd["child"] not in SCENES:
            raise SystemExit(f"{sid}.{nd['id']}: no scene {nd['child']}")
    ids = {nd["id"] for nd in sc["nodes"]}
    for e in sc["edges"]:
        assert e["a"] in ids and e["b"] in ids, (sid, e)

# ---------------------------------------------------------------- the figure's parts
# The scenes above are only the text: the page shows one figure, Fig. 1 of the submission (make_architecture.overview),
# and each part of it (its data-id) is explained by one of these items.

import make_architecture as fig  # noqa: E402

FIELDS = ("title", "sub", "desc", "shape", "params", "state", "train", "codes", "mode")


def item(scene: str, nid: str, **over) -> dict:
    nd = next(n for n in SCENES[scene]["nodes"] if n["id"] == nid)
    out = {k: nd[k] for k in FIELDS if k in nd}
    out["title"] = "더하기 (⊕)" if nd["label"] == "⊕" else nd["label"]
    if nd.get("sub"):
        out["sub"] = nd["sub"]
    out.update({k: v for k, v in over.items() if v is not None})
    return out


def custom(title: str, desc: str, **kw) -> dict:
    return {"title": title, "desc": desc, **{k: v for k, v in kw.items() if v is not None}}


def code_of(scene: str, nid: str, k: int = 0) -> dict:
    return next(n for n in SCENES[scene]["nodes"] if n["id"] == nid)["codes"][k]


ITEMS: dict[str, dict] = {
    # position tower
    "col.pos": item("root", "space", title="위치 경로"),
    "pos.audio": item("root", "mic", title="마이크 4개 오디오"),
    "pos.gcc": item("feat", "gcc"),
    "pos.raw": item("feat", "raw"),
    "pos.srp": item("space", "srp"),
    "pos.pair_in": item("space", "pin"),
    "pos.raw_in": item("space", "rinm"),
    "pos.srp_in": item("space", "srpin"),
    "pos.add": custom("pair_in + raw_in", "쌍마다 지연 무늬 MLP의 출력에 원래 값 MLP 세 개의 출력을 더한다.", codes=[code_of("space", "rinm", 1)]),
    "pos.cls": item("space", "cls"),
    "pos.pair": item("space", "pattn", title=f"Pair Block ×{CFG.n_pair_layers}"),
    "pos.pair_out": item("space", "pout"),
    "pos.add2": item("space", "plus", title="쌍 결과 + 방향 지도"),
    "pos.space": item("space", "stime", title=f"Space Block ×{CFG.n_space_layers}"),
    "pos.norm": item("space", "sout", title="space_norm · no_space"),
    "pos.out": custom("위치 토큰 s", "위치 경로의 출력. 합치기 단계에서 같은 시각의 목소리 토큰, 음량과 더한다(concat 아님).",
                      shape=S("position_tokens"), codes=[M(at="frames = s + v + self.energy_in(", within="MeetingModel.forward")]),
    "pos.tokaz": item("space", "tokaz"),
    # voice tower
    "col.voi": item("root", "voice", title="목소리 경로"),
    "voi.audio": item("voice", "wave", title="기준 마이크 1개"),
    "voi.ecapa": item("voice", "ecapa", codes=[code_of("voice", "ecapa"), code_of("voice", "interp")],
                      desc=SCENES["voice"]["nodes"][1]["desc"] + " " + SCENES["voice"]["nodes"][2]["desc"]),
    "voi.mel": item("feat", "mel"),
    "voi.ecapa_in": item("voice", "ein"),
    "voi.mel_in": item("voice", "melin"),
    "voi.add": custom("ecapa_in + mel_in", "두 입력을 시각마다 더해 voice_in으로 보낸다.", codes=[code_of("voice", "vin")]),
    "voi.voice_in": item("voice", "vin", train=""),
    "voi.mask": item("voice", "vin", title="목소리 가리기 (voice_hidden)", mode="train", params=P("voice_hidden"),
                     desc="가린 토큰을 학습된 벡터 하나로 바꾼다. 목소리를 막아야 모델이 위치를 배울 이유가 생긴다. 추론 때는 가리지 않는다."),
    "voi.block": item("voice", "vl", title=f"Voice Block ×{CFG.n_voice_layers}"),
    "voi.norm": item("voice", "vout", title="voice_norm"),
    "voi.out": custom("목소리 토큰 v", "목소리 경로의 출력. 같은 시각의 위치 토큰과 더한다.", shape=S("voice_norm"),
                      codes=[M(at="frames = s + v + self.energy_in(", within="MeetingModel.forward")]),
    # fusion
    "col.fus": item("root", "fuse", title="합치기 + Fusion"),
    "fus.audio": custom("기준 마이크", "음량은 목소리와 같은 기준 마이크에서 잰다.", codes=[M(at="ref = mask.float().argmax(1)", within="features", n=2)]),
    "fus.energy": item("root", "energy", title="토큰 음량"),
    "fus.energy_in": item("fuse", "e", title="energy_in"),
    "fus.add": item("fuse", "add", title="s + v + e"),
    "fus.block": item("fuse", "fl", title=f"Fusion Block ×{CFG.n_fusion_layers}"),
    "fus.norm": item("fuse", "fo", title="fusion_norm"),
    "fus.H": item("fuse", "fo", title="H (시각 표현)"),
    "fus.kv": item("dec", "fr", title="K, V = H", desc="디코더의 교차 어텐션은 H(정규화한 시각 표현)를 키·값으로 읽는다. 질의마다 녹음 전체에서 자기 사람의 시각을 찾는다."),
    "fus.contrast": item("fuse", "con"),
    "fus.asr": item("fuse", "asrh"),
    # decoder
    "col.dec": item("root", "dec", title="화자 질의 디코더"),
    "dec.queries": item("dec", "q"),
    "dec.block": item("dec", "dl", title=f"Decoder Block ×{CFG.n_decoder_layers}"),
    "dec.norm": custom("query_norm", "디코더 출력 질의를 정규화한다. 네 출력 머리가 모두 이것을 읽는다. 학습 때는 네 층의 출력 모두에 같은 머리를 붙인다.",
                       params=P("query_norm"), state=TRAINED, codes=[M(at="n = self.query_norm(q)", within="MeetingModel.forward", n=4)]),
    "dec.q": custom("q (층마다의 질의)", "층을 지날 때마다 질의 8개가 나온다. 추론 때는 마지막 층의 것만 쓴다.", shape=S("queries"),
                    codes=[M(at="for layer in self.decoder:", within="MeetingModel.forward", n=3)]),
    "head.act": item("dec", "act"),
    "head.exist": item("dec", "ex"),
    "head.az": item("dec", "az"),
    "head.dist": item("dec", "dist"),
    "head.frame_out": item("fuse", "fo", title="frame_out", params=P("frame_out"),
                           desc="H를 Linear 하나로 바꿔 활동 머리에 준다. 질의(query_out)와 시각마다 내적하는 상대다."),
}
LOSS = item("dec", "dloss")
for k, t, d in (("loss.act", "활동 손실 2·BCE + dice", "짝이 된 질의의 활동을 실제 말한 시각과 맞춘다. BCE에 2를 곱하고 Dice를 더한다."),
                ("loss.exist", "존재 손실 BCE", "짝이 된 질의는 1, 나머지는 0(가중치 낮춤)."),
                ("loss.az", "방위 손실 0.3·CE", "마이크 2개 이상일 때만. 36칸 중 정답 방위."),
                ("loss.dist", "거리 손실 0.1·CE", f"마이크 2개 이상일 때만. {lo_m:g}~{hi_m:g} m 로그 {CFG.n_distance}칸."),
                ("loss.match", "헝가리안 짝짓기", LOSS["desc"])):
    ITEMS[k] = {**LOSS, "title": t, "desc": d if k != "loss.match" else d}
    if k != "loss.match":
        ITEMS[k]["desc"] += " " + LOSS["desc"]

# the layers inside each block: (data-id prefix, block scene, title, sublayer node ids per row of the figure)
TIME = [("n1", "att", "a1"), ("n2", "ff", "a2")]
for key, sc, name, rows in (("pos.pair", "block_pair", "Pair Block", TIME), ("pos.space", "block_time", "Space Block", TIME),
                            ("voi.block", "block_time", "Voice Block", TIME), ("fus.block", "block_time", "Fusion Block", TIME),
                            ("dec.block", "block_cross", "Decoder Block", [("nx", "xatt", "a0")] + TIME)):
    for i, (ln, sub, add) in enumerate(rows):
        for suf, nid in ((f".ln{i}", ln), (f".{i}", sub), (f".add{i}", add)):
            it = item(sc, nid)
            it["title"] = f"{name} · {'LayerNorm' if suf.startswith('.ln') else ('잔차 더하기' if suf.startswith('.add') else it['title'])}"
            if "params" in it:
                it["sub"] = "한 층의 값 (층마다 가중치는 따로)"
            ITEMS[key + suf] = it


# ---------------------------------------------------------------- small pictures for the folded towers (as in figure 1.1 of the page)

SPK = ("#3b7dd8", "#e07b39", "#3aa66a")
INK, MUTED, LINE = "#333", "#777", "#aaa"


def wave(x0: float, x1: float, y: float, amp: float, shift: float = 0.0, color: str = INK, seed: int = 0) -> str:
    """One channel: the same two bursts of speech, moved by ``shift`` pixels (a mic further away hears it later)."""
    pts = []
    for i in range(int(x1 - x0) + 1):
        u = (i - shift) / (x1 - x0)
        env = sum(math.exp(-((u - c) / 0.09) ** 2) for c in (0.3, 0.68))
        v = env * (math.sin(u * 95) * 0.7 + math.sin(u * 41 + 1) * 0.3) + 0.04 * math.sin(i * 2.3 + seed)
        pts.append(f"{x0 + i:.0f},{y - amp * v:.1f}")
    return f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="1.2"/>'


def t(x: float, y: float, s: str, size: float = 12, anchor: str = "middle", color: str = INK, weight: int = 400) -> str:
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{html.escape(s)}</text>'


def pill(x: float, y: float, w: float, h: float, a: str, b: str, fill: str = "#fff", dash: bool = False) -> str:
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" style="fill:{fill};stroke:{MUTED};stroke-width:1.2'
            + (';stroke-dasharray:4 3' if dash else '') + '"/>' + t(x + w / 2, y + h / 2 - 2, a, 13, weight=600) + t(x + w / 2, y + h / 2 + 13, b, 11, color=MUTED))


def arrowhead(x: float, y: float) -> str:
    return f'<path d="M{x - 6} {y - 4} L{x} {y} L{x - 6} {y + 4}" fill="none" stroke="{MUTED}" stroke-width="1.3"/>'


def art_pos() -> str:
    """A talker speaks; the wave reaches the four mics one after another (the rows on the left fill in that order),
    and the order gives the direction. Animated by ART_JS: ids fa-*."""
    cx, cy, R = 196, 80, 26
    mics = [(-7, -7), (7, -7), (7, 7), (-7, 7)]
    az = math.radians(40)
    tx, ty = cx + 46 * math.cos(az), cy - 46 * math.sin(az)
    d = [math.hypot(tx - (cx + mx), ty - (cy + my)) for mx, my in mics]
    out = []
    for k, y in enumerate((50, 68, 86, 104)):
        shift = (d[k] - min(d)) * 2.2
        out.append(t(20, y + 4, f"m{k}", 11, "end", MUTED))
        out.append(f'<g id="fa-w{k}" opacity=".25">{wave(26, 132, y, 6, shift, INK, k)}</g>')
        out.append(f'<line id="fa-tick{k}" x1="{51 + shift:.1f}" y1="{y - 8}" x2="{51 + shift:.1f}" y2="{y + 8}" stroke="#d35400" stroke-width="1.8" opacity="0"/>')
    out.append(t(79, 124, "마이크마다 닿는 시각이 다름", 11, color=MUTED) + t(79, 138, "(PHAT 시간차)", 11, color=MUTED))
    out.append(f'<path d="M138 80 H150" stroke="{LINE}" stroke-width="1.1"/>' + arrowhead(156, 80))
    a0, a1 = az - 0.45, az + 0.45
    out.append(f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="#fff" stroke="{MUTED}" stroke-width="1.1"/>')
    out.append(f'<path id="fa-wedge" opacity="0" d="M{cx} {cy} L{cx + R * math.cos(a0):.1f} {cy - R * math.sin(a0):.1f} A{R} {R} 0 0 0 {cx + R * math.cos(a1):.1f} {cy - R * math.sin(a1):.1f} Z" fill="#3aa66a" fill-opacity=".55" stroke="none"/>')
    out.append(f'<clipPath id="fa-clip"><rect x="160" y="40" width="88" height="72"/></clipPath>'
               f'<circle id="fa-ring" clip-path="url(#fa-clip)" cx="{tx:.1f}" cy="{ty:.1f}" r="0" fill="none" stroke="#3b7dd8" stroke-width="1.6" opacity="0"/>')
    for k, (mx, my) in enumerate(mics):
        out.append(f'<circle id="fa-halo{k}" cx="{cx + mx}" cy="{cy + my}" r="4" fill="none" stroke="#d35400" stroke-width="1.6" opacity="0"/>')
        out.append(f'<circle cx="{cx + mx}" cy="{cy + my}" r="2.4" fill="{INK}"/>')
    out.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="5" fill="#3b7dd8"/>')
    out.append(t(cx, 124, "소리가 온 방향", 11, color=MUTED) + t(cx, 138, "(SRP 방향 지도)", 11, color=MUTED))
    out.append(f'<path d="M248 80 H256" stroke="{LINE}" stroke-width="1.1"/>' + arrowhead(262, 80))
    out.append(pill(264, 59, 106, 42, "쌍·시간 어텐션", "0.125초마다 → s"))
    out.append(f'<g id="fa-pos" data-d="{",".join(f"{v:.1f}" for v in d)}"></g>')
    return "".join(out)


def art_voi() -> str:
    """A 1.5 s window slides along one microphone; each step stamps one voice print. Animated by ART_JS."""
    out = [wave(20, 132, 74, 12, 0, INK)]
    out.append(f'<rect id="fa-win" x="20" y="55" width="48" height="38" rx="3" style="fill:#c2185b;fill-opacity:.12;stroke:#c2185b;stroke-width:1.2"/>')
    out.append(t(76, 112, "기준 마이크 1개를", 11, color=MUTED) + t(76, 126, "1.5초씩 0.5초 간격으로", 11, color=MUTED))
    out.append(f'<path d="M138 74 H148" stroke="{LINE}" stroke-width="1.1"/>' + arrowhead(154, 74))
    out.append(pill(156, 55, 82, 40, "ECAPA ❄", "+ log-mel"))
    out.append(f'<path d="M242 74 H250" stroke="{LINE}" stroke-width="1.1"/>' + arrowhead(256, 74))
    base = [0.9, 0.3, 0.7, 0.2, 0.8, 0.5, 0.4]  # one speaker: the pieces get nearly the same print
    for row in range(4):
        y = 52 + row * 11
        cells = "".join(f'<rect x="{254 + c * 8}" y="{y}" width="7" height="9" style="fill:#c2185b;fill-opacity:{min(1, max(0.1, v + 0.12 * math.sin(row * 3 + c * 1.7))):.2f};stroke:none"/>'
                        for c, v in enumerate(base))
        out.append(f'<g id="fa-print{row}" opacity="0">{cells}</g>')
    out.append(t(282, 112, "구간별 목소리 특징", 11, color=MUTED) + t(282, 126, "같은 사람이면 비슷", 11, color=MUTED))
    return "".join(out)


def art_fus() -> str:
    out = []
    # three token strips, added per instant; s and v sit where their wires come in (box top + 60 and + 110)
    # the middle strip is the level of the reference mic per 0.125 s (meeting/model.py token_energy): loud = someone is talking
    for lab, col, y in (("위치 s", "#7fbf8e", 54), ("음량 e", "#999", 79), ("목소리 v", "#e79ab6", 104)):
        out.append(t(48, y + 10, lab, 11.5, "end", INK, 600))
        if lab == "음량 e":
            out.append("".join(f'<rect x="{52 + i * 7}" y="{y + 12 - h}" width="6" height="{h}" rx="1" style="fill:{col};stroke:none"/>'
                               for i, h in enumerate((3, 11, 12, 2))))
        else:
            out.append("".join(f'<rect x="{52 + i * 7}" y="{y}" width="6" height="12" rx="1" style="fill:{col};stroke:none"/>' for i in range(4)))
    out.append(t(54, 136, "e = 그 순간 소리 크기", 10.5, color=MUTED))
    out.append(f'<circle cx="89" cy="85" r="7" fill="#fff" stroke="{INK}" stroke-width="1.2"/>' + t(89, 89.5, "+", 12))
    out.append(f'<path d="M97 85 H102" stroke="{LINE}" stroke-width="1.1"/>' + arrowhead(108, 85))
    n, cs, x0, y0 = 10, 9, 112, 44  # attention between instants: a concept sketch, not trained weights
    talk = [0, 0, 0, 1, 1, -1, 2, 2, 0, 0]
    for r in range(n):
        for c in range(n):
            near = math.exp(-abs(r - c) / 2)
            v = (0.4 + 0.5 * near) if talk[r] == talk[c] and talk[r] >= 0 else (0.06 + 0.45 * near if talk[r] >= 0 and talk[c] >= 0 else 0.04 + 0.3 * near)
            out.append(f'<rect x="{x0 + c * cs}" y="{y0 + r * cs}" width="{cs - 1}" height="{cs - 1}" style="fill:#d35400;fill-opacity:{v:.2f};stroke:none"/>')
    out.append(f'<rect id="fa-row" x="{x0 - 1}" y="{y0 - 1}" width="{n * cs + 1}" height="{cs + 1}" style="fill:none;stroke:#1f5fa8;stroke-width:1.6" data-step="{cs}" data-n="{n}"/>')
    out.append(t(x0 + n * cs / 2, y0 + n * cs + 14, "시간 어텐션 (개념도)", 11, color=MUTED))
    return "".join(out)


def art_dec() -> str:
    out = []
    rows = [(SPK[0], [(0.05, 0.35), (0.7, 0.95)]), (SPK[1], [(0.3, 0.6)]), (SPK[2], [(0.55, 0.8)])]
    for q in range(8):  # eight learned queries; the ones in use become talkers
        y = 50 + q * 11
        used = q < 3
        out.append(f'<circle cx="34" cy="{y}" r="4" fill="{SPK[q] if used else "#fff"}" stroke="{SPK[q] if used else LINE}" stroke-width="1.2"/>')
        if used:
            out.append(f'<path d="M40 {y} C70 {y} 70 {58 + q * 24} 96 {58 + q * 24}" fill="none" stroke="{SPK[q]}" stroke-width="1.1" stroke-dasharray="3 2"/>')
    out.append(t(34, 146, "질의 8개", 11, color=MUTED))
    for k, (col, segs) in enumerate(rows):
        y = 58 + k * 24
        out.append(t(104, y + 4, "ABC"[k], 12, "middle", col, 700))
        out.append(f'<line x1="114" y1="{y}" x2="226" y2="{y}" stroke="#ddd" stroke-width="6" stroke-linecap="round"/>')
        out.extend(f'<line class="fa-seg" data-a="{114 + 112 * a:.0f}" data-b="{114 + 112 * b:.0f}" x1="{114 + 112 * a:.0f}" y1="{y}" x2="{114 + 112 * b:.0f}" y2="{y}" stroke="{col}" stroke-width="6" stroke-linecap="round"/>' for a, b in segs)
    out.append(f'<line id="fa-cur" x1="114" y1="48" x2="114" y2="114" stroke="{MUTED}" stroke-width="1" stroke-dasharray="2 2" opacity="0"/>')
    out.append(t(170, 146, "누가 언제 · 어디서", 11, color=MUTED))
    return "".join(out)

LIVE_FIG = fig.overview(live=True, summaries={
    "pos": ("위치 경로", [f"→ 위치 토큰 s {S('position_tokens')} · 파라미터 {P(*GROUPS['space']):,}개"], "pos", art_pos()),
    "voi": ("목소리 경로", [f"→ 목소리 토큰 v · 파라미터 {P(*GROUPS['voice']):,}개"], "voi", art_voi()),
    "fus": ("합치기 + Fusion", [f"s + v + e → H · {P(*GROUPS['fuse']):,}개"], "fus", art_fus()),
    "dec": ("화자 질의 디코더", [f"질의 → 화자 · {P(*GROUPS['dec']):,}개"], "dec", art_dec()),
})
LIVE = LIVE_FIG.svg()

# every part of the figure is explained, and nothing explained is missing from the figure
used = set(re.findall(r'data-id="([^"]+)"', LIVE))
missing = sorted(used - set(ITEMS))
if missing:
    raise SystemExit(f"figure parts without an explanation: {missing}")
for k in sorted(set(ITEMS) - used - {"fus.asr"}):
    print(f"  note: explained but not in the figure: {k}")
ITEMS["fus.add"]["desc"] += f" (meeting_h는 여기에 동결 ASR 인코더의 은닉도 더한다: 파라미터 +{ASR_EXTRA:,}개.)"


ART_JS = """<script>
(function () {  // the folded boxes play the same kind of short loops as the figures of the main page
  var $ = function (id) { return document.getElementById(id); };
  if (!$('fa-pos')) return;
  var still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var D = $('fa-pos').getAttribute('data-d').split(',').map(Number), dMin = Math.min.apply(null, D);
  var ring = $('fa-ring'), wedge = $('fa-wedge'), win = $('fa-win'), row = $('fa-row'), cur = $('fa-cur');
  var segs = Array.prototype.slice.call(document.querySelectorAll('.fa-seg'));
  var LOOP = 4.5, EMIT = 0.3, SPEED = 30, FLASH = 0.45;
  function frame(t) {
    // position: one ring from the talker, mics flash as it passes, their rows fill in, then the direction lights up
    var r = (t - EMIT) * SPEED, last = 0;
    ring.setAttribute('r', Math.max(0, r)); ring.setAttribute('opacity', r > 0 && r < Math.max.apply(null, D) + 10 ? 0.8 : 0);
    D.forEach(function (d, k) {
      var hit = t - (EMIT + d / SPEED); last = Math.max(last, EMIT + d / SPEED);
      $('fa-halo' + k).setAttribute('opacity', hit >= 0 && hit < FLASH ? 1 - hit / FLASH : 0);
      $('fa-halo' + k).setAttribute('r', 4 + 6 * Math.min(1, Math.max(0, hit / FLASH)));
      $('fa-tick' + k).setAttribute('opacity', hit >= 0 ? 1 : 0);
      $('fa-w' + k).setAttribute('opacity', hit >= 0 ? 1 : 0.25);
    });
    wedge.setAttribute('opacity', Math.max(0, Math.min(1, (t - last - 0.2) / 0.4)));
    // voice: the window steps along the wave, each step adds one print
    var step = Math.min(3, Math.floor(t / 0.9));
    win.setAttribute('x', 20 + step * 21);
    for (var k = 0; k < 4; k++) $('fa-print' + k).setAttribute('opacity', k <= step && t > 0.45 + k * 0.9 ? 1 : 0);
    // fusion: one instant at a time looks at all the others
    var n = +row.getAttribute('data-n'), cs = +row.getAttribute('data-step');
    row.setAttribute('transform', 'translate(0 ' + (Math.floor(t / LOOP * n * 2) % n) * cs + ')');
    // decoder: the answers are written left to right
    var p = Math.min(1, t / (LOOP - 0.8)), x = 114 + 112 * p;
    cur.setAttribute('x1', x); cur.setAttribute('x2', x); cur.setAttribute('opacity', p < 1 ? 0.8 : 0);
    segs.forEach(function (s) {
      var a = +s.getAttribute('data-a'), b = +s.getAttribute('data-b');
      s.setAttribute('x2', Math.min(b, x)); s.setAttribute('opacity', x > a ? 1 : 0);
    });
  }
  if (still) { frame(LOOP - 0.01); return; }
  var t0 = performance.now(), last = t0;
  function tick(now) {
    if (document.hidden) t0 += now - last;  // the clock stands still while the page is hidden
    last = now;
    frame(((now - t0) / 1000) % LOOP);
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})();
</script>"""

# ---------------------------------------------------------------- page

DATA = {"layout": LIVE_FIG.layout, "items": ITEMS, "snips": SNIPS, "total": TOTAL, "config": "configs/meeting/meeting_b.json"}

PAGE = (HERE / "arch_static" / "explorer_template.html").read_text(encoding="utf-8")
PAGE = (PAGE.replace("/*DATA*/null", json.dumps(DATA, ensure_ascii=False).replace("</", "<\\/"))
            .replace("<!--FIG-->", LIVE)
            .replace("<!--TOTAL-->", f"{TOTAL:,}"))
PAGE = PAGE.replace("</body>", ART_JS + "\n</body>")
(HERE / "architecture.html").write_text(PAGE, encoding="utf-8")
print(f"docs/architecture.html: one figure, {len(used)} parts explained, {len(SNIPS)} code excerpts, {TOTAL:,} parameters")

# ---------------------------------------------------------------- the same explorer inside index.html (chapter 11)
# make_architecture.py writes the static Fig. 1 and the folded Fig. 2-7 (what a reader without scripts sees). This adds the
# explorer between the ARCH:explorer markers; its script moves it over the static Fig. 1, gathers Fig. 2-7 under it, and
# opens the one that shows the inside of the part clicked.

def scope_css(css: str, root: str = ".arch-x") -> str:
    """Prefix every selector with the explorer's root; drop page-level and dark-theme rules (figures stay on paper)."""
    out, i = [], 0
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    while i < len(css):
        j = css.find("{", i)
        if j < 0:
            break
        sel = css[i:j].strip()
        if sel.startswith("@media"):
            depth, k = 1, j + 1
            while depth:
                depth += {"{": 1, "}": -1}.get(css[k], 0); k += 1
            inner = css[j + 1:k - 1]
            if "max-width" in sel:
                out.append(sel + "{" + scope_css(inner, root) + "}")
            i = k
            continue
        k = css.index("}", j)
        body = css[j + 1:k]
        i = k + 1
        parts = []
        for s in sel.split(","):
            s = s.strip()
            if s.startswith(":root"):
                if s == ":root":
                    parts.append(root)
                continue
            if s in ("*", "body", "main", "main>*", "header", "h1") or s.startswith("h1"):
                continue
            s = s.replace("body:not(.train)", f"{root}:not(.train)").replace("body.train", f"{root}.train")
            parts.append(s if s.startswith(root) else f"{root} {s}")
        if parts:
            out.append(",".join(parts) + "{" + body + "}")
    return "\n".join(out)


TPL = (HERE / "arch_static" / "explorer_template.html").read_text(encoding="utf-8")
EMBED_CSS = scope_css(TPL[TPL.index("<style>") + 7:TPL.index("</style>")]) + """
.arch-x[hidden]{display:none}
.arch-x>*,.arch-x .explorer>*{min-width:0}
.arch-x{display:grid;gap:12px;color:var(--fg);font-family:var(--display);line-height:1.6;margin-block-end:12px}
.arch-x .panel{top:5rem;max-height:calc(100vh - 6rem)}
.arch-x .panel h2{margin:0}
.arch-x .ax-go{font:600 13px var(--display);background:var(--surface);color:var(--tc);border:1px solid var(--line);border-radius:5px;padding:4px 10px;cursor:pointer;justify-self:start}
.arch-x .ax-detail{display:grid;gap:8px}
.arch-x .ax-links{display:flex;flex-wrap:wrap;gap:6px;align-items:center}.arch-x .ax-links .hint{flex-basis:100%}
.arch-x .ax-detail>h4{margin:6px 0 0;font-size:15px}
.arch-x .ax-dhead{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;justify-content:space-between}
.arch-x .ax-dhead h4{margin:0;font-size:15px}
.arch-x .ax-tabs{display:flex;flex-wrap:wrap;gap:6px}
.arch-x .ax-tabs button{font:600 13px var(--display);background:var(--surface);color:var(--fg);border:1px solid var(--line);border-radius:5px;padding:5px 10px;cursor:pointer}
.arch-x .ax-tabs button[aria-pressed="true"]{background:var(--fg);color:var(--bg);border-color:var(--fg)}
.arch-x .ax-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
@media (max-width:900px){.arch-x .ax-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
.arch-x .ax-card{display:grid;gap:6px;align-content:start;text-align:left;font:inherit;font-size:13px;color:var(--fg);background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:8px;cursor:pointer}
.arch-x .ax-card:hover{border-color:var(--tc)}
.arch-x .ax-card[aria-pressed="true"],.arch-x .ax-tbl tr[aria-selected="true"]{outline:2px solid #d35400;outline-offset:-1px}
.arch-x .ax-card .thumb{display:block;block-size:120px;border-radius:4px;overflow:hidden;padding:4px}
.arch-x .ax-card .thumb svg{inline-size:100%;block-size:100%;min-inline-size:0!important}
.arch-x .ax-parts{color:var(--muted);font-size:12px}
.arch-x .ax-tbl{border-collapse:collapse;font-size:13.5px;inline-size:100%}
.arch-x .ax-tbl th,.arch-x .ax-tbl td{border-bottom:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}
.arch-x .ax-tbl tbody tr{cursor:pointer}.arch-x .ax-tbl tbody tr:hover{background:var(--codebg)}
.arch-x .ax-stage figure{margin:0}"""

JS = TPL[TPL.index("<script>") + 8:TPL.index("</script>")]
JS = JS.replace("(function(){", "(function(){\nconst ROOT=document.getElementById('arch-x');if(!ROOT)return;", 1)
for a, b in (("getElementById('canvas')", "getElementById('ax-canvas')"), ("getElementById('panel')", "getElementById('ax-panel')"),
             ("getElementById('tip')", "getElementById('ax-tip')"), ("document.querySelectorAll('.fold-all button')", "ROOT.querySelectorAll('.fold-all button')"),
             ("document.querySelectorAll('.mode button')", "ROOT.querySelectorAll('.mode button')"),
             ("document.body.classList.toggle('train'", "ROOT.classList.toggle('train'"),
             ("panel.innerHTML=h;", "panel.innerHTML=h+detHint(id);"),
             ("  layout();show(pinned);\n}", "  layout();show(pinned);pickDetail(pinned);\n}"),
             ("(it.codes||[]).forEach(c=>h+=codeHTML(c));", "h+=colLinks(id);(it.codes||[]).forEach(c=>h+=codeHTML(c));")):
    assert a in JS, a
    JS = JS.replace(a, b)
tail = "layout();show(null);\n})();"
assert JS.rstrip().endswith(tail)
JS = JS.rstrip()[:-len(tail)] + r"""
// which figure shows the inside of a part (Fig. 2-7 of index.html)
const DET=[[/^(pos\.(audio|gcc|raw|srp)|voi\.(audio|mel)|fus\.(energy|audio))$/,2],[/^pos\.(pair|cls|raw_in$|add$)/,3],[/^voi\.ecapa/,6],
  [/^(loss\.|voi\.mask|pos\.tokaz|fus\.contrast)/,7],[/^(dec\.(q|queries)$|head\.|fus\.kv)/,5],[/^(pos\.space|voi\.block|fus\.block|dec\.block|[a-z]+\.norm$)/,4]];
function detOf(id){if(!id)return 0;for(const [r,n] of DET)if(r.test(id))return n;return 0}
const slot=ROOT.querySelector('.ax-detail');
function detEl(n){return document.getElementById('arch-fig-'+n)}
function detTitle(n){const d=detEl(n);return d?d.querySelector('summary').textContent.replace(/^Fig\.\s*\d+/,'').trim():''}
function detHint(id){const n=detOf(id);if(!n||!detEl(n))return '';
  return `<p class="hint">안쪽 그림: Fig. ${n} ${esc(detTitle(n))}. 누르면 아래 그림 보기에 나온다.</p>`+(pinned===id?`<button type="button" class="ax-go" data-go="${n}">Fig. ${n}로 내려가기 ↓</button>`:'')}
// the inside figures: one viewer (default), a thumbnail grid or a table; the folded list stays for readers without scripts
const FIGS=[];
for(let n=2;n<=7;n++){const d=detEl(n);if(!d)continue;const f=d.querySelector('figure');const cap=f.querySelector('figcaption');
  const parts=[];Object.keys(IT).forEach(k=>{if(detOf(k)===n&&IT[k].title&&!parts.includes(IT[k].title))parts.push(IT[k].title)});
  FIGS.push({n,d,f,title:detTitle(n),cap:cap?cap.textContent:'',parts});d.hidden=true}
let cur=FIGS.length?FIGS[0].n:0, view='viewer';
try{view=localStorage.getItem('ax-view')||'viewer'}catch(e){}
const stage=slot.querySelector('.ax-stage'), views=slot.querySelector('.ax-views');
function thumb(F){const s=F.f.querySelector('svg').cloneNode(true);s.removeAttribute('style');s.querySelectorAll('[id]').forEach(e=>e.removeAttribute('id'));s.setAttribute('aria-hidden','true');return s}
function parts(F,k){return F.parts.slice(0,k).map(esc).join(' · ')+(F.parts.length>k?` 외 ${F.parts.length-k}개`:'')}
function render(){
  slot.querySelectorAll('.ax-viewsel button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.view===view));
  let h='';
  if(view==='viewer')h='<div class="ax-tabs">'+FIGS.map(F=>`<button type="button" data-n="${F.n}" aria-pressed="${F.n===cur}">Fig. ${F.n} ${esc(F.title)}</button>`).join('')+'</div>';
  else if(view==='grid')h='<div class="ax-grid">'+FIGS.map(F=>`<button type="button" class="ax-card" data-n="${F.n}" aria-pressed="${F.n===cur}"><span class="thumb arch" data-thumb="${F.n}"></span><b>Fig. ${F.n} ${esc(F.title)}</b><span class="ax-parts">${parts(F,4)}</span></button>`).join('')+'</div>';
  else h='<div class="table-wrap"><table class="ax-tbl"><thead><tr><th scope="col">그림</th><th scope="col">무엇을 보여 주나</th><th scope="col">구조도의 어느 상자</th></tr></thead><tbody>'+
    FIGS.map(F=>`<tr data-n="${F.n}" tabindex="0" aria-selected="${F.n===cur}"><th scope="row">Fig. ${F.n}<br>${esc(F.title)}</th><td>${esc(F.cap)}</td><td>${parts(F,8)}</td></tr>`).join('')+'</tbody></table></div>';
  views.innerHTML=h;
  views.querySelectorAll('[data-thumb]').forEach(t=>t.appendChild(thumb(FIGS.find(F=>F.n===+t.dataset.thumb))));
  const F=FIGS.find(F=>F.n===cur);stage.replaceChildren();if(F){F.f.hidden=false;stage.appendChild(F.f)}
}
function select(n,scroll){if(!FIGS.some(F=>F.n===n))return;cur=n;render();if(scroll)slot.scrollIntoView({behavior:'smooth',block:'start'})}
slot.querySelector('.ax-viewsel').addEventListener('click',ev=>{const b=ev.target.closest('[data-view]');if(!b)return;view=b.dataset.view;try{localStorage.setItem('ax-view',view)}catch(e){}render()});
views.addEventListener('click',ev=>{const b=ev.target.closest('[data-n]');if(b)select(+b.dataset.n)});
views.addEventListener('keydown',ev=>{const b=ev.target.closest('tr[data-n]');if(b&&(ev.key==='Enter'||ev.key===' ')){ev.preventDefault();select(+b.dataset.n)}});
function pickDetail(id){const n=detOf(id);if(n)select(n);show(pinned)}
// a tower lists the inside figures of its parts
function colLinks(id){if(!id||!id.startsWith('col.'))return '';const c=id.slice(4),ns=new Set();
  canvas.querySelectorAll(`g.col[data-col="${c}"] [data-id]`).forEach(g=>{const n=detOf(g.dataset.id);if(n&&detEl(n))ns.add(n)});
  if(!ns.size)return '';
  return '<div class="ax-links"><span class="hint">이 탑의 안쪽 그림</span>'+[...ns].sort((a,b)=>a-b).map(n=>`<button type="button" class="ax-go" data-go="${n}">Fig. ${n} ${esc(detTitle(n))}</button>`).join('')+'</div>'}
panel.addEventListener('click',ev=>{const b=ev.target.closest('[data-go]');if(b)select(+b.dataset.go,true)});
// take the place of the static Fig. 1 and gather Fig. 2-7 under the explorer
const h=document.getElementById('arch-fig-1'), blk=h&&h.closest('.subtopic-block');
if(blk){const f=blk.querySelector('figure');blk.insertBefore(ROOT,f);f.hidden=true}
for(let n=2;n<=7;n++){const d=detEl(n);if(d)slot.appendChild(d)}
render();
ROOT.hidden=false;
// the chapter may sit in a hidden tab: lay out once it has a size
let laid=false;
function ready(){if(!laid&&canvas.getBoundingClientRect().width>0){laid=true;layout();show(null)}}
if(window.ResizeObserver)new ResizeObserver(ready).observe(canvas);ready();
})();"""

body = TPL[TPL.index('<section>'):TPL.index('</section>') + len('</section>')]
body = (body.replace('id="canvas"', 'id="ax-canvas"').replace('id="panel"', 'id="ax-panel"')
            .replace("<!--FIG-->", LIVE).replace("<!--TOTAL-->", f"{TOTAL:,}").replace("<section>", "").replace("</section>", ""))
bar = TPL[TPL.index('<div class="seg mode"'):TPL.index('</div>', TPL.index('<div class="seg mode"')) + 6]
EMBED = (f'<div class="arch-x" id="arch-x" hidden><style>{EMBED_CSS}</style><div class="bar">{bar}</div>{body}'
         '<div class="ax-detail"><div class="ax-dhead"><h4>부분별 안쪽 그림 · 구조도에서 상자를 누르면 바뀐다</h4>'
         '<div class="seg ax-viewsel" role="group" aria-label="보기"><button type="button" data-view="viewer">보기 창</button><button type="button" data-view="grid">격자</button><button type="button" data-view="table">표</button></div></div>'
         '<div class="ax-views"></div><div class="ax-stage"></div></div>'
         '<div class="tip" id="ax-tip" hidden></div>'
         f'<script>{JS.replace("/*DATA*/null", json.dumps(DATA, ensure_ascii=False).replace("</", "<" + chr(92) + "/"))}</script>{ART_JS}</div>')

INDEX = HERE / "index.html"
text = INDEX.read_text(encoding="utf-8")
A, B = "<!-- ARCH:explorer -->", "<!-- /ARCH:explorer -->"
if A not in text:
    k = text.index("<!-- /ARCH:meeting -->") + len("<!-- /ARCH:meeting -->")
    text = text[:k] + f"\n{A}\n{B}" + text[k:]
text = text[:text.index(A) + len(A)] + "\n" + EMBED + "\n" + text[text.index(B):]
INDEX.write_text(text, encoding="utf-8")
print(f"docs/index.html: explorer embedded ({len(EMBED):,} bytes)")
