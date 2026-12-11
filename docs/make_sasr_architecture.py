"""Draw the folding architecture figure of SASR with its three light backbones (Parakeet, Cohere nano, Moonshine).

    python3 docs/make_sasr_architecture.py

Writes ``docs/sasr-architecture.html`` only (a draft page for review; ``docs/index.html`` is not touched).  The figure
follows the tower figures of ``make_architecture.py`` (``c_towers``): towers side by side that read bottom-up, each
folding into one box that holds a small picture of what the tower does; ``g.layout`` has the same keys, so the
``towers()`` embed of ``make_architecture_explorer.py`` can take it later.  A backbone button swaps the last tower.

Shapes, weights and rules are read from ``sasr/model.py``, ``sasr/frontend.py``, ``sasr/physics.py``,
``sasr/backbones.py``, ``sasr/loss.py`` and ``sasr/config.py``; the separator's parameter count is counted from the
module.
"""
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from make_architecture import E, G, css  # noqa: E402  (drawing helpers and the figures' CSS of the other models)

SEP_PARAMS = 538_906  # sum(p.numel()) of sasr.frontend.SpatialVoiceSeparator(SasrConfig(...)), d_sep=96, 2 blocks

# Example activity of one talker in a 60 s meeting (seconds).  The rows below are what the code returns for it:
#   sasr.scenes.activity_spans(...) -> TURN_ROWS   (merge gap 0.6 s, pad 0.35 s, max 20 s)
#   sasr.scenes.full_windows(...)   -> FULL_ROWS   (max 30 s, cut where the talker is silent)
MEETING_SEC = 60.0
TALK = [(3, 9), (9.4, 12), (20, 27), (41, 52), (52.3, 58)]
OTHERS = [(7, 15), (25, 33), (48, 50)]
TURN_ROWS = [(2.65, 12.35), (19.65, 27.35), (40.65, 58.35)]
FULL_ROWS = [(0.0, 19.5), (19.5, 40.0), (40.0, 60.0)]

ORANGE, PURPLE = '#d35400', '#7b5ec9'
BASE = 1206
ITEMS = {}  # data-id -> (title, description) shown in the panel
# why the front end exists at all; shown wherever the reader may wonder who tells the talkers apart
NO_SPK = ('전사 백본(Parakeet, Cohere, Moonshine)은 들리는 말을 적을 뿐이고 "이 화자의 말만 적어라"를 받는 입력이 없다. 모델 크기와는 상관없는 성질이다. '
          '그래서 화자를 가르는 일은 앞단에서 직접 한다: 화자마다 방향과 목소리 서명을 구하고, 그것으로 분리기가 그 화자의 소리만 남긴다.')


def hb(g, key, cx, y, w, h, lines, c, title, desc, fs=12.5):
    """A box the panel can explain."""
    ITEMS[key] = (title, desc)
    g.on('hit', key); g.box(cx, y, w, h, lines, c, fs); g.off()


def lora(g, cx, y, w, h, t='LoRA r=16'):
    """Orange outline and tag: a frozen block that carries LoRA adapters."""
    g.raw(f'<rect x="{cx-w/2-4}" y="{y-4}" width="{w+8}" height="{h+8}" rx="8" style="fill:none;stroke:{ORANGE};stroke-width:2.5;pointer-events:none"/>')
    tw = 8 * len(t) + 16
    g.raw(f'<rect x="{cx+w/2-tw+6}" y="{y-13}" width="{tw}" height="22" rx="11" style="fill:#fff;stroke:{ORANGE};stroke-width:1.4"/>')
    g.txt(cx + w / 2 - tw / 2 + 6, y + 2, t, 11.5, 'middle', 'b')


def cut_picture(g, x0, x1, y):
    """The one step where turn and full differ, drawn on one talker's timeline."""
    sx = lambda s: x0 + (x1 - x0) * s / MEETING_SEC  # noqa: E731
    for s in (0, 15, 30, 45, 60):
        g.raw(f'<path d="M{sx(s)} {y-6} L{sx(s)} {y+128}" style="stroke:#bbb;stroke-width:1;stroke-dasharray:2 4;fill:none"/>')
        g.txt(sx(s), y - 12, f'{s} s', 11, 'middle', 'mono')
    g.txt(x0 - 14, y + 13, '화자 k가 말한 때', 12.5, 'end', 'b')
    g.txt(x0 - 14, y + 33, '다른 화자', 12, 'end')
    for a, b in TALK:
        g.raw(f'<rect x="{sx(a):.1f}" y="{y}" width="{sx(b)-sx(a):.1f}" height="16" rx="3" style="fill:{PURPLE};stroke:none"/>')
    for a, b in OTHERS:
        g.raw(f'<rect x="{sx(a):.1f}" y="{y+22}" width="{sx(b)-sx(a):.1f}" height="12" rx="3" style="fill:#c9c9c9;stroke:none"/>')
    for lane, rows, name in ((y + 54, TURN_ROWS, 'turn'), (y + 98, FULL_ROWS, 'full')):
        g.txt(x0 - 14, lane + 19, f'{name} 설정의 행', 12.5, 'end', 'b')
        for i, (a, b) in enumerate(rows, 1):
            g.raw(f'<rect x="{sx(a)+1:.1f}" y="{lane}" width="{sx(b)-sx(a)-2:.1f}" height="28" rx="5" style="fill:#ded3f2;stroke:#555;stroke-width:1.2"/>')
            g.txt((sx(a) + sx(b)) / 2, lane + 19, f'행 {i} · {b-a:.1f} s', 11.5, 'middle', 'mono')


# ---------------------------------------------------------------- pictures of the folded boxes (330 x 200, art in y 44..150)
def cap(a, b):
    return (f'<text x="165" y="132" font-size="11" text-anchor="middle" fill="#777">{E(a)}</text>'
            f'<text x="165" y="146" font-size="11" text-anchor="middle" fill="#777">{E(b)}</text>')


def wave(x0, x1, y, amp, seed, color, width=1.8):
    pts = ' '.join(f'{x0+i*(x1-x0)/40:.1f},{y+amp*math.sin(i*0.9+seed)*math.sin(i*0.23+seed*2):.1f}' for i in range(41))
    return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}"/>'


def cue_art():
    o = ['<path d="M70 86 L262 52 L262 78 Z" style="fill:#ded3f2;stroke:none"/>',
         '<path d="M70 90 L258 116" style="stroke:#aaa;stroke-width:1.2;stroke-dasharray:4 3;fill:none"/>']
    for y in (70, 88, 106):
        o.append(f'<circle cx="60" cy="{y}" r="6" style="fill:#fff;stroke:#555;stroke-width:1.4"/>')
    o.append(f'<circle cx="272" cy="64" r="11" style="fill:{PURPLE};stroke:#555"/><text x="272" y="68" font-size="11" text-anchor="middle" style="fill:#fff" font-weight="700">k</text>')
    o.append('<circle cx="270" cy="118" r="10" style="fill:#c9c9c9;stroke:#555"/>')
    o.append('<text x="60" y="56" font-size="10.5" text-anchor="middle" fill="#777">마이크</text>')
    return ''.join(o) + cap('마이크 사이의 차이로 화자마다 방향을 잡고', '혼자 말한 구간에서 목소리 서명을 뽑는다')


def cut_art():
    sx = lambda s: 62 + 250 * s / MEETING_SEC  # noqa: E731
    o = ['<text x="56" y="58" font-size="10.5" text-anchor="end" font-weight="700">말</text>',
         '<text x="56" y="80" font-size="10.5" text-anchor="end" font-weight="700">turn</text>',
         '<text x="56" y="104" font-size="10.5" text-anchor="end" font-weight="700">full</text>']
    for a, b in TALK:
        o.append(f'<rect x="{sx(a):.1f}" y="49" width="{sx(b)-sx(a):.1f}" height="11" rx="2" style="fill:{PURPLE};stroke:none"/>')
    for y, rows in ((68, TURN_ROWS), (92, FULL_ROWS)):
        for a, b in rows:
            o.append(f'<rect x="{sx(a)+1:.1f}" y="{y}" width="{sx(b)-sx(a)-2:.1f}" height="17" rx="3" style="fill:#ded3f2;stroke:#555;stroke-width:1"/>')
    return ''.join(o) + cap('turn: 말한 차례마다 · full: 회의 전체', 'turn과 full이 다른 곳은 이 단계뿐')


def sep_art():
    return (wave(40, 150, 82, 16, 0.4, '#b5b5b5') + wave(40, 150, 82, 20, 2.1, PURPLE)
            + '<path d="M162 82 H184" stroke="#777" stroke-width="1.4"/><path d="M184 77 L192 82 L184 87" fill="none" stroke="#777" stroke-width="1.4"/>'
            + wave(204, 304, 82, 20, 2.1, PURPLE, 2.2)
            + cap('겹친 소리에서 화자 k의 소리만 남긴다', 'MVDR 출력을 고쳐 쓰는 작은 신경망'))


def asr_art(kind, a, b):
    o = []
    slabs = (('#ded3f2', '①'), ('#e6e6e6', '②'), ('#cfe3f5', '③'), ('#cfe3f5', '④'))
    if kind == 'wave':
        o.append(wave(34, 112, 60, 9, 2.1, PURPLE))
        slabs = slabs[1:]
        o.append('<text x="73" y="122" font-size="10" text-anchor="middle" fill="#777">파형 + mel 3장</text>')
    else:
        o.append('<text x="73" y="122" font-size="10" text-anchor="middle" fill="#777">mel 4장</text>')
    y0 = 74 if kind == 'wave' else 54
    for i, (c, n) in enumerate(slabs):
        o.append(f'<rect x="38" y="{y0+i*13}" width="70" height="10" rx="2" style="fill:{c};stroke:#777;stroke-width:.9"/>'
                 f'<text x="28" y="{y0+i*13+9}" font-size="9.5" text-anchor="middle" fill="#555">{n}</text>')
    o.append('<path d="M118 84 H138" stroke="#777" stroke-width="1.4"/><path d="M138 79 L146 84 L138 89" fill="none" stroke="#777" stroke-width="1.4"/>')
    o.append(f'<rect x="152" y="62" width="84" height="44" rx="6" style="fill:#dfeaf7;stroke:{ORANGE};stroke-width:2"/>'
             '<text x="194" y="81" font-size="11" text-anchor="middle" font-weight="700">ASR ❄</text><text x="194" y="97" font-size="10.5" text-anchor="middle">+ LoRA</text>')
    o.append('<path d="M244 84 H262" stroke="#777" stroke-width="1.4"/><path d="M262 79 L270 84 L262 89" fill="none" stroke="#777" stroke-width="1.4"/>')
    for i, w in enumerate((34, 26, 30)):
        o.append(f'<rect x="276" y="{70+i*11}" width="{w}" height="6" rx="3" style="fill:#888;stroke:none"/>')
    return ''.join(o) + cap(a, b)


AMBER = '#a86a00'


def act_arrow(g, pts, head='r'):
    """The activity table (who spoke when) coming in: an amber line, kept apart from the microphone lines."""
    (x, y) = pts[-1]
    tip = {'r': f'M{x-10} {y-5.5} L{x} {y} L{x-10} {y+5.5} Z', 'u': f'M{x-5.5} {y+10} L{x} {y} L{x+5.5} {y+10} Z'}[head]
    end = (x - 9, y) if head == 'r' else (x, y + 9)
    d = ' L'.join(f'{a} {b}' for a, b in [*pts[:-1], end])
    g.raw(f'<g class="actl"><path d="M{d}" style="fill:none;stroke:{AMBER};stroke-width:2.4"/><path d="{tip}" style="fill:{AMBER};stroke:none"/></g>')


def pill(xr, text, ours):
    """Who made this part: green for what this project designed, blue for a public model brought in."""
    w = 11.5 * len(text) * 0.86 + 18
    fill, edge = ('#e7f4e4', '#3d8b3d') if ours else ('#e3ecfb', '#3b6fb6')
    return (f'<rect x="{xr-w:.0f}" y="-11" width="{w:.0f}" height="22" rx="11" style="fill:{fill};stroke:{edge};stroke-width:1.4"/>'
            f'<text x="{xr-w/2:.0f}" y="4.5" font-size="11.5" text-anchor="middle" font-weight="700" style="fill:{edge}">{E(text)}</text>')


# ---------------------------------------------------------------- the microphones under the towers
TEAL, GREY = '#0c8f8f', '#666'
STRIP_Y, STRIP_H = BASE + 56, 106
LANE = {4: BASE + 70, 3: BASE + 88, 2: BASE + 106, 1: BASE + 124}   # one horizontal line per microphone; 1 is the reference
LANE_X0 = 104


def feed(g, x, y1, mic, label=None, off=0, stub=False):
    """Microphone `mic`'s own line, up from its lane into a tower.  The reference line (1) runs on under every
    tower and only branches here; the other lines are drawn whole, because they end at the first tower."""
    ly, color = (BASE + 62 if stub else LANE[mic]) + off, TEAL if mic == 1 else GREY
    start = f'M{x} {ly}' if mic == 1 else f'M{LANE_X0} {ly} L{x} {ly}'
    g.raw(f'<g class="mk mk{mic}"><path d="{start} L{x} {y1+9}" style="fill:none;stroke:{color};stroke-width:2.6"/>'
          f'<path d="M{x-5.5} {y1+10} L{x} {y1} L{x+5.5} {y1+10} Z" style="fill:{color};stroke:none"/>'
          + (f'<circle cx="{x}" cy="{ly}" r="4" style="fill:{color};stroke:none"/>' if mic == 1 and not stub else '') + '</g>')
    if label:
        g.raw(f'<text x="{x+12}" y="{BASE+off+50}" font-size="12.5" font-weight="700" style="fill:{color}">{E(label)}</text>')


def feed_all(g, cx, y1, off=0, label=None):
    """All four lines into one box: the reference rightmost, so no line crosses another."""
    for i, mic in enumerate((4, 3, 2, 1)):
        feed(g, cx - 27 + 18 * i, y1, mic, label if mic == 1 else None, off)


# ---------------------------------------------------------------- the towers
g = G(3090, 1300, 'SASR 구조'); g.live = True
L = {'full': {}}

# ---- cue: once per meeting, no learning
g.on('col', 'cue')
ITEMS['cue.in'] = ('입력', '실시간이 아니다: 녹음이 끝난 회의 전체를 받는다. 마이크 1~4개의 소리와, 누가 언제 말했는지(활동)를 받는다. 활동은 0.125 s 칸이고, 학습 때는 일부러 흔든 정답, 추론 때는 회의 모델의 출력이나 정답을 쓴다.')
g.on('hit', 'cue.in'); feed_all(g, 150, 1182, label='켜진 마이크 전부'); feed(g, 450, 1182, 1, '기준 마이크만'); g.off()
hb(g, 'cue.stft', 150, 1130, 270, 50, ['STFT · 10 ms 간격 · 512점', 'X [M, 257, T] 복소 · 기준 마이크 것이 X_ref'], 'fix', 'STFT', '켜진 마이크마다 10 ms 간격으로 주파수 분석을 한다. 기준 마이크의 것이 X_ref이고, 이것은 가공하지 않은 원본 소리다. X_ref는 단서들과 함께 분리기와 전사 백본까지 그대로 간다. (sasr/physics.py stft_10ms)')
g.raw('<g class="spl">'); g.line((150, 1130), (150, 1108)); g.line((150, 1040), (150, 1018)); g.line((150, 950), (150, 902)); g.raw('</g>')
g.raw('<g class="sp">')
hb(g, 'cue.cov', 150, 1040, 270, 66, ['화자별 공간 공분산', '활동으로 가중 최소제곱', '+ 혼자 말한 구간 · 방해+잡음'], 'fix', '화자별 공간 공분산',
   '활동을 설계 행렬로 써서 화자마다 마이크 사이 공분산을 푼다. 혼자 말한 프레임은 3배, 무음은 2배로 센다. 혼자 말한 구간이 충분하면 그 구간에서 직접 잰 값을 0.75 비중으로 섞는다. 방해+잡음 공분산은 그 화자가 조용한 구간(앞뒤 150 ms 제외)에서 잰다.')
hb(g, 'cue.mvdr', 150, 950, 270, 66, ['MVDR 빔 Y_mvdr', '방향 일치도 C_target · C_interf (0~1)', '[K, 257, T]'], 'fix', 'MVDR와 방향 일치도',
   'Y_mvdr는 화자 k 방향을 살리고 나머지를 누른 빔 출력이다. C_target, C_interf는 매 시각·주파수의 소리가 화자 k의 방향, 방해 방향과 얼마나 맞는지를 0~1로 잰 값이다. 마이크가 1개거나 풀 수 없으면 Y_mvdr = X_ref, 일치도는 0이고 has_space가 꺼진다.')
g.raw('</g>')
ITEMS['cue.ecapa'] = ('ECAPA-TDNN (오픈소스 · 동결)', 'SpeechBrain이 공개한 화자 인식 모델 spkrec-ecapa-voxceleb을 그대로 가져와 동결했다. 기준 마이크 소리를 1.5 s 창으로 훑어 창마다 192차원 목소리 벡터를 낸다. '
                      '이 모델은 창 안에 몇 명이 말하는지 모른다: 두 사람이 겹친 창에서는 두 목소리가 섞인 벡터가 나온다. 그래서 어느 창을 믿을지는 위의 v_q 단계가 활동을 보고 정한다. 누르면 공개된 내부 구조가 옆에 펼쳐진다.')
g.raw('<g class="hit vtoggle" data-id="cue.ecapa" role="button" tabindex="0" aria-label="ECAPA 내부 구조 펼치기" style="cursor:pointer">')
g.box(450, 1130, 250, 50, ['ECAPA-TDNN ❄ · 오픈소스 (SpeechBrain)', '기준 마이크 · 1.5 s 창마다 192차원 · ▸ 내부'], 'frz', 12)
g.raw('</g>')
g.line((450, 1130), (450, 1108))
hb(g, 'cue.vq', 450, 1040, 250, 66, ['목소리 서명 v_q [K, 192]', '창 가중 = (혼자 비율)² × (1 − 남만 비율)', '활동으로 계산 · 공간 정보는 쓰지 않음'], 'fix', '목소리 서명 v_q (우리 설계)',
   'ECAPA가 낸 창별 벡터를 화자마다 가중 평균한다. 가중은 활동(누가 언제 말했는지)만으로 정한다: 그 1.5 s 창에서 화자 k가 혼자 말한 비율의 제곱에, (1 − 남만 말한 비율)을 곱한다. 혼자 길게 말한 창은 크게, 남의 말이 낀 창은 작게 들어간다. '
   '혼자 말한 창이 거의 없는 화자만 겹친 창을 0.15배로 더한다. 평균한 뒤 길이를 1로 맞춘다. 공간 정보(방향)는 여기에 쓰지 않으므로 마이크가 1개여도 똑같이 동작한다. (sasr/frontend.py extract_voice_signatures)')
g.line((450, 1040), (450, 902))
ITEMS['cue.voice'] = ('목소리 서명 추출기 (이 프로젝트의 설계)', '화자를 미리 등록받지 않고, 그 회의의 녹음에서 화자마다 목소리 서명 v_q를 만드는 부분이다. 신경망은 공개된 사전 학습 화자 인식 모델(SpeechBrain의 spkrec-ecapa-voxceleb)을 동결해 가져왔고, '
                      '활동을 보고 어느 창을 얼마나 믿을지 정해 평균하는 방식(혼자 말한 창에 큰 가중, 남이 끼어든 창은 깎음, 혼자 말한 적이 없을 때만 겹친 창)이 이 프로젝트의 설계다. ' + NO_SPK)
g.on('hit', 'cue.voice')
g.raw('<rect x="314" y="1012" width="272" height="178" rx="10" style="fill:none;stroke:#7a5bc0;stroke-width:1.6;stroke-dasharray:7 4"/>')
g.txt(322, 1029, '목소리 서명 추출기', 12.5, c='b'); g.txt(578, 1029, '우리 설계', 11.5, 'end')
g.off()
g.raw('<g class="m1hi">'); g.txt(300, 934, '마이크 1개 · 풀 수 없음 → Y_mvdr = X_ref, C = 0', 11.5, 'middle'); g.raw('</g>')
hb(g, 'cue.out', 300, 850, 540, 50, ['기준 마이크 원본 X_ref  +  덧붙이는 단서 (회의 전체 길이)', '단서: Y_mvdr · C_target · C_interf [K, 257, T]  ·  v_q [K, 192]'], 'fix', '원본과 단서',
   '모델은 단서만 보고 추론하지 않는다: 기준 마이크의 원본 소리 X_ref가 그대로 함께 가고, 단서는 거기에 덧붙이는 정보다. 다만 원본 그대로 들어가는 것은 기준 마이크 하나뿐이고, 나머지 마이크는 MVDR와 방향 일치도를 거쳐서만 들어간다. 실시간이 아니다: 녹음이 끝난 회의 전체를 놓고 계산한다. 화자의 방향과 목소리는 회의 내내 같다고 보고, 그 화자가 혼자 말한 구간을 회의 전체에서 모아 쓴다(짧은 차례 하나로는 부족하다). 화자 K명 각각에 대해 회의 전체 길이의 지도가 나오고, 다음 탑의 행들이 여기서 자기 구간만 잘라 쓴다. 학습되는 가중치가 없어 기울기도 흐르지 않는다.')
g.on('hit', 'act.src'); act_arrow(g, [(-40, 1118), (300, 1118), (300, 1073), (325, 1073)]); act_arrow(g, [(60, 1118), (60, 1106)], 'u'); g.txt(-34, 1110, '활동 표', 12, c='b'); g.off()
ITEMS['cue.ecapa.in'] = ('ECAPA-TDNN 내부 구조 (공개 모델)', '공개 설정 파일(speechbrain/spkrec-ecapa-voxceleb의 hyperparams.yaml)에 적힌 구조다: 80차원 log-mel → 1차원 합성곱(k=5, 1024채널) → SE-Res2Block 3개(k=3, 팽창 2·3·4) → '
                         '세 블록의 출력을 이어 붙여 합성곱(k=1, 3072채널) → 주의 통계 풀링(주의 채널 128) → 192차원. VoxCeleb으로 화자 구별을 학습한 가중치를 그대로 쓰고 학습하지 않는다. 이 프로젝트가 바꾼 것은 없다.')
g.raw('<g class="vfull">'); g.on('hit', 'cue.ecapa.in')
g.raw('<rect x="604" y="884" width="290" height="306" rx="10" style="fill:#f4f8ff;stroke:#3b6fb6;stroke-width:1.5;stroke-dasharray:7 4"/>')
g.raw('<path d="M575 1155 L604 1155" style="fill:none;stroke:#3b6fb6;stroke-width:1.5;stroke-dasharray:4 3"/>')
g.txt(749, 903, 'ECAPA-TDNN 내부 · 공개 모델 그대로', 12.5, 'middle', 'b'); g.txt(884, 1186, '아래 → 위', 10.5, 'end')
for i, ln in enumerate((['log-mel 80 · 문장별 평균 정규화'], ['Conv1D k=5 · 1024채널'], ['SE-Res2Block ×3 · k=3 · 팽창 2, 3, 4'], ['세 출력 이어 붙임 → Conv1D k=1 · 3072채널'], ['주의 통계 풀링 (주의 채널 128)'], ['FC → 192차원 벡터'])):
    y = 1146 - i * 45
    g.box(749, y, 270, 32, ln, 'frz', 11.5)
    if i: g.line((749, y + 45), (749, y + 32), arrow=False)
g.off(); g.raw('</g>')
L['voice'] = (600, 904)
g.off(); L['full']['cue'] = (0, 850, 600, BASE)

# ---- cut: rows.  The tower shows the steps; the timeline picture of turn vs full is shown in the panel.
C = 1020
gp = G(860, 172, '행 자르기 예시'); G.n -= 1; gp.key = 'sasrcutp'
cut_picture(gp, 150, 840, 30)
CUT_PIC = (f'<div class="pic">{gp.svg()}</div><p class="hint">예시 회의는 개념도이고, 행은 실제 함수(activity_spans, full_windows)에 그 예시를 넣은 결과다. '
           'turn과 full 설정이 다른 곳은 이 탑뿐이다.</p>')
CUT_TEXT = ('turn은 화자가 말한 차례마다 한 행을 만든다: 0.6 s 이하 틈은 잇고 앞뒤 0.35 s를 붙이며 최대 20 s다. full은 회의 전체를 덮는다: 30 s를 넘으면 그 화자가 조용한 곳에서 잘라 '
            '30 s 이하 창으로 나눈다. 정답 글은 그 행 안의 단어다.')


def cb(key, y, lines, c, title, desc):
    hb(g, key, C, y, 460, 62, lines, c, title, desc)
    ITEMS[key] = (*ITEMS[key], CUT_PIC)


g.on('col', 'cut')
g.on('hit', 'act.src'); act_arrow(g, [(740, 1155), (C - 160, 1155)]); g.txt(746, 1147, '활동 표', 12, c='b'); g.off()
g.txt(C, 1200, '마이크 소리는 쓰지 않는다', 11.5, 'middle')
hb(g, 'cut.state', C, 1130, 320, 50, ['화자 k가 보는 상태 [K, T]', '0 무음 · 1 나만 · 2 남만 · 3 겹침'], 'fix', '화자 k가 보는 상태',
   '같은 순간도 화자마다 다르게 읽는다. 분리기 입력과 4번째 mel 채널에 들어간다. 분리 손실은 흔들지 않은 정답 상태로 계산한다.')
g.line((C, 1130), (C, 1104)); g.line((C, 1040), (C, 1014)); g.line((C, 950), (C, 924)); g.line((C, 860), (C, 824))
g.raw('<g class="md on" data-md="turn">')
g.txt(1250, 1122, 'turn 설정', 13, 'end', 'b')
cb('cut.t1', 1040, ['말한 차례 찾기 (activity_spans)', '활동 칸을 이어 붙임 · 0.6 s 이하 틈은 한 차례로', '앞뒤 0.35 s 덧붙임 · 20 s 넘으면 20 s씩 나눔'], 'fix', 'turn: 말한 차례 찾기',
   '화자 k의 활동 칸(0.125 s)을 이어 붙여 차례를 만든다. 0.6 s 이하로 끊긴 곳은 같은 차례로 잇고, 앞뒤로 0.35 s씩 넓힌다. 20 s를 넘는 차례는 20 s씩 나눈다. ' + CUT_TEXT)
cb('cut.t2', 950, ['차례마다 한 행', '회의 단서에서 그 구간만 잘라 낸다', '0.35 s보다 짧은 조각은 버린다'], 'fix', 'turn: 차례마다 한 행',
   '회의 전체에서 계산해 둔 X_ref, Y_mvdr, 일치도, 상태에서 그 차례의 프레임만 잘라 한 행으로 만든다. 0.35 s보다 짧은 조각은 버린다. 전사 백본은 화자가 말한 구간만 듣게 된다.')
cb('cut.t3', 860, ['정답 글 붙이기 (학습)', '단어는 가장 많이 겹치는 행으로 간다', '단어의 절반 이상이 그 행에 들어 있을 때만'], 'fix', 'turn: 정답 글',
   '그 화자의 단어마다 시간 구간이 있다(강제 정렬). 단어는 가장 많이 겹치는 행에 붙고, 절반 이상이 들어 있지 않으면 어느 행에도 붙지 않는다. 경계가 흔들려 잘린 행에 들리지 않는 단어를 요구하지 않기 위해서다.')
g.raw('</g><g class="md" data-md="full">')
g.txt(1250, 1122, 'full 설정', 13, 'end', 'b')
cb('cut.f1', 1040, ['화자마다 회의 전체를 한 행으로', '30 s 이하면 통째로 한 행', '화자가 말하지 않는 구간도 함께 듣는다'], 'fix', 'full: 회의 전체를 한 행으로',
   '화자 k의 행이 회의 전체를 덮는다. 전사 백본은 그 화자가 조용한 구간까지 포함한 분리된 소리 전체를 듣는다. ' + CUT_TEXT)
cb('cut.f2', 950, ['30 s를 넘으면 창으로 나눈다 (full_windows)', 'ceil(길이 ÷ 25 s)개 · 화자가 앞뒤 0.5 s 조용한 곳에서 자름', '화자가 말하지 않는 창은 버린다'], 'fix', 'full: 30 s 이하 창으로 나누기',
   '전사 백본들이 30 s쯤의 소리로 학습됐기 때문에 30 s를 넘는 회의는 나눈다. 고르게 나눈 위치에서 출발해, 그 화자가 앞뒤로 0.5 s 조용한 가장 가까운 곳으로 옮겨 자르고, 어느 창도 30 s를 넘지 않게 한다. 화자가 한 번도 말하지 않는 창은 버린다.')
cb('cut.f3', 860, ['정답 글 붙이기 (학습)', '통째면 그 화자의 전체 글', '나눴으면 창에 절반 이상 들어 있는 단어'], 'fix', 'full: 정답 글',
   '회의를 통째로 한 행으로 쓰면 그 화자가 한 말 전체가 정답이다. 창으로 나눴으면 단어마다 가장 많이 겹치는 창에 붙이고, 절반 이상 들어 있지 않으면 붙이지 않는다.')
g.raw('</g>')
hb(g, 'cut.out', C, 770, 460, 52, ['행 R개 (길이를 맞춰 묶음)', '원본·단서 조각 [R, 257, T] · 상태 [R, T] · v_q [R, 192] · 정답 글'], 'fix', '행 묶음',
   '회의 전체에서 계산해 둔 단서를 행의 구간만큼 잘라 한 묶음으로 만든다(행마다 다시 계산하지 않는다). 행마다 그 화자의 v_q와 정답 글이 붙는다. 학습 때는 GPU 메모리에 맞게 행을 무작위로 덜어 낸다(max_row_frames).')
g.off(); L['full']['cut'] = (780, 770, 1260, BASE)

# ---- sep: the separator
S, R2 = 1670, 2030
g.on('col', 'sep')
hb(g, 'sep.feat', S, 1120, 440, 72, ['행마다 9채널 특징 [R, 9, 257, T]', '원본 log|X_ref| · log|Y_mvdr| · 둘의 위상차 cos, sin', 'C_target · C_interf · 나만 · 겹침 · 공간 유무'], 'fix', '9채널 특징',
   '첫 채널이 기준 마이크 원본이다. 분리기는 원본과 MVDR 출력을 나란히 보고, 나머지 채널은 덧붙인 단서다. 기준 마이크와 MVDR 출력의 크기, 둘 사이 위상차, 두 일치도, 상태(나만·겹침), 공간 단서가 있는지를 채널로 쌓는다. 학습하는 것은 없다.')
g.line((S, 1120), (S, 1088))
hb(g, 'sep.down', S, 1040, 440, 46, ['freq_down  Conv2d ×2', '주파수 257 → 129 → 65 · [R, 96, 65, T]'], 'dec', 'freq_down', '주파수 축만 두 번 절반으로 줄이는 합성곱이다. 시간 축 길이는 그대로다. 75,744개.')
g.line((S, 1040), (S, 1014))
hb(g, 'sep.blocks', S, 946, 440, 66, ['2× DualPath FiLM 블록', 'v_q로 FiLM → 주파수 BiGRU → 시간 BiGRU', '[R, 96, 65, T]'], 'att', 'DualPath FiLM 블록 ×2',
   '목소리 서명 v_q로 채널마다 크기와 치우침을 바꾼 뒤(FiLM), 주파수 방향과 시간 방향으로 번갈아 양방향 GRU를 돌린다. 어느 목소리를 남길지를 v_q가 알려 준다. 354,432개.')
g.line((S, 946), (S, 920))
hb(g, 'sep.mask', S, 862, 440, 56, ['freq_up ConvT ×2 → mask_head 1×1', '게이트 g · 보정 r₁, r₂ (복소) [R, 5, 257, T]'], 'dec', 'freq_up과 mask_head', '주파수 해상도를 되돌린 뒤 5채널을 낸다: 게이트 1개와 복소 보정 2개(실수·허수). 103,776 + 245개.')
g.line((S, 862), (S, 836))
hb(g, 'sep.mix', S, 778, 440, 56, ['Ŷ = (g + r₁)·Y_mvdr + r₂·X_ref (원본)', '0에서 시작 → 첫 걸음은 Ŷ = Y_mvdr'], 'dec', '분리된 스펙트럼 Ŷ',
   'MVDR 출력에 게이트와 보정을 곱하고, 기준 마이크 소리를 조금 더한다. mask_head가 0에서 시작하므로 학습 전에는 MVDR 출력 그대로다.')
g.line((S, 778), (S, 752))
hb(g, 'sep.istft', S, 700, 440, 50, ['iSTFT', '분리된 소리 wave_hat · 기준 마이크 원본 wave_ref [R, S]'], 'fix', 'iSTFT', '스펙트럼을 다시 파형으로 바꾼다. 백본이 자기 방식의 mel을 계산할 수 있게 파형으로 넘긴다.')
# conf_head hangs off the blocks; everything right of it is how the separation loss is derived (training only)
g.line((S + 220, 979), (1920, 979))
hb(g, 'sep.conf', 1995, 952, 150, 54, ['conf_head', 'sep_conf [R, T]'], 'dec', 'conf_head', '프레임마다 분리가 얼마나 믿을 만한지를 낸다. 혼합 경로 선택(hybrid)에 쓰고, 분리 손실의 신뢰도 항으로 지도한다. 4,705개.')
FX0, FX1, FY0 = 2100, 2640, 676
g.line((S + 220, 806), (FX0, 806)); g.txt(1905, 798, 'Ŷ · wave_hat', 12, c='b')
g.line((2070, 979), (FX0, 979))
C_OV, C_SOLO, C_MUTE, C_SIL, C_CONF = '#f6c48a', '#cdbdf0', '#a9c8e6', '#dddddd', '#f3e3a0'
UP = 46  # the frame grew upward to give the example picture a fourth wave
g.raw('<g class="lossfull">')
g.raw(f'<rect x="{FX0}" y="{FY0-UP}" width="{FX1-FX0}" height="{1190-FY0+UP}" rx="12" style="fill:#fffaf6;stroke:#c98a5a;stroke-width:1.6;stroke-dasharray:7 4"/>')
g.raw(f'<g transform="translate(0 {-UP})">')
g.txt((FX0 + FX1) / 2 - 30, FY0 + 24, '분리 손실 (학습 때만): 예측에서 정답을 뺀 오차를 상태별로 잰다', 13.5, 'middle', 'b')
g.raw(f'<g class="lossclose" data-id="sep.lossfold" role="button" tabindex="0" aria-label="손실 접기" style="cursor:pointer"><rect x="{FX1-72}" y="{FY0+8}" width="62" height="24" rx="5" class="foldr"/>')
g.txt(FX1 - 41, FY0 + 25, '▴ 접기', 12.5, 'middle', 'b'); g.raw('</g></g>')
# the picture: one example row, three rows on one time axis
PX0, PX1 = 2200, 2622
SEG = [(0.00, 0.08, 0), (0.08, 0.34, 1), (0.34, 0.52, 3), (0.52, 0.62, 1), (0.62, 0.68, 't'), (0.68, 0.88, 2), (0.88, 1.00, 0)]
SEGC = {0: C_SIL, 1: C_SOLO, 3: C_OV, 2: C_MUTE, 't': C_SOLO}
px = lambda t: PX0 + t * (PX1 - PX0)


def env_wave(y, amp_of, seed, color, other=0.0):
    pts = []
    for i in range(141):
        t = i / 140
        seg = next(k for a0, b0, k in SEG if a0 <= t <= b0)
        mine = amp_of(seg, t) * math.sin(i * 0.95 + seed) * math.sin(i * 0.21 + seed * 2)
        theirs = other * {0: 0.25, 1: 0.25, 3: 1, 2: 1, 't': 1}[seg] * math.sin(i * 1.7 + 4.1) * math.sin(i * 0.33 + 0.7) + other * 0.22 * math.sin(i * 2.9 + 1)
        pts.append(f'{px(t):.1f},{y + mine + theirs:.1f}')
    return f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="1.6"/>'


ITEMS['sep.pic'] = ('한 행의 예시 (개념도): 예측 − 정답 = 오차', '위쪽은 재료다: 분리기가 받는 원본(화자 k의 말에 남의 말과 잡음이 섞인 소리), 분리기가 낸 예측 Ŷ, 시뮬레이션이 알려 주는 정답(화자 k만 낸 소리). '
                    '아래쪽이 손실이 보는 것이다: 예측에서 정답을 뺀 오차. 학습은 이 오차를 줄이는 방향으로 분리기를 고친다. 정답이 0인 구간(남만 말함, 무음)에서는 예측에 새어 나온 소리가 그대로 오차다. '
                    '색 띠는 그 프레임의 오차가 어느 손실 항으로 가는지를 뜻한다. 말이 끝난 직후 정답에 잔향 꼬리가 남은 프레임(빗금)은 "나만" 쪽으로 센다. 실제 손실은 파형을 그대로 빼지 않고 눌린 스펙트럼 차이와 SI-SDR·SNR로 잰다. 파형은 그린 것이고 오차 줄은 2배로 키웠다.')
g.on('hit', 'sep.pic')
g.raw(f'<rect x="{FX0+8}" y="1006" width="{FX1-FX0-16}" height="176" rx="8" style="fill:#fff;stroke:#bbb;stroke-width:1"/>')
for a0, b0, k in SEG:
    g.raw(f'<rect x="{px(a0):.1f}" y="1014" width="{px(b0)-px(a0):.1f}" height="130" style="fill:{SEGC[k]};stroke:none;opacity:.38"/>')
    g.raw(f'<rect x="{px(a0):.1f}" y="1148" width="{px(b0)-px(a0):.1f}" height="14" style="fill:{SEGC[k]};stroke:#777;stroke-width:.8"/>')
    if k == 't':
        g.raw(''.join(f'<path d="M{px(a0)+j:.1f} 1162 l8 -14" style="stroke:#555;stroke-width:1;fill:none"/>' for j in range(2, int(px(b0) - px(a0)) - 6, 6)))
    else:
        g.txt((px(a0) + px(b0)) / 2, 1176, {0: '무음', 1: '나만', 3: '겹침', 2: '남만'}[k], 10.5, 'middle')
TGT = lambda k, t: {0: 0, 1: 10, 3: 9.5, 2: 0, 't': 10 * (0.68 - t) / 0.06 * 0.5}[k]
MISS = lambda k, t: {0: 0, 1: 0.8, 3: 1.0, 2: 0, 't': 0}[k]   # how far the prediction's own part is off; the rest of the error is leak
RED = '#c0392b'
g.raw(env_wave(1030, TGT, 1.3, TEAL, other=8))
g.raw(env_wave(1058, lambda k, t: TGT(k, t) + MISS(k, t), 1.3, '#5b3fb0', other=3.2))
g.raw(env_wave(1086, TGT, 1.3, '#333'))
g.raw(f'<path d="M{FX0+16} 1103 L{FX1-16} 1103" style="fill:none;stroke:#999;stroke-width:1;stroke-dasharray:4 4"/>')
g.raw(env_wave(1125, lambda k, t: 2 * MISS(k, t), 1.3, RED, other=6.4))   # exactly prediction minus target, drawn twice as large
for y, t, col in ((1034, '원본 (입력)', TEAL), (1062, '① 예측 Ŷ', '#5b3fb0'), (1090, '② 정답', '#333'), (1129, '① − ② = 오차', RED), (1159, '정답 상태', '#333')):
    g.raw(f'<text x="{PX0-8}" y="{y}" font-size="11.5" text-anchor="end" font-weight="700" style="fill:{col}">{E(t)}</text>')
g.raw(f'<text x="{FX0+14}" y="1114" font-size="10" style="fill:{RED}">손실이 줄이는 것 ↓ (2배 확대)</text>')
g.off()
g.raw(f'<g transform="translate(0 {-UP})">')
g.line(((FX0 + FX1) / 2, 1052), ((FX0 + FX1) / 2, 1034))


def card(key, x, y, color, head, weight, lines, title, desc):
    ITEMS[key] = (title, desc)
    g.on('hit', key)
    g.raw(f'<rect x="{x}" y="{y}" width="257" height="80" rx="8" style="fill:#fff;stroke:#555;stroke-width:1.4"/>'
          f'<path d="M{x+8} {y} h241 a8 8 0 0 1 8 8 v16 h-257 v-16 a8 8 0 0 1 8 -8 Z" style="fill:{color};stroke:#555;stroke-width:1.4"/>')
    g.txt(x + 10, y + 17, head, 12.5, c='b'); g.txt(x + 247, y + 17, weight, 12.5, 'end', 'b')
    for i, l in enumerate(lines): g.txt(x + 128.5, y + 43 + i * 17, l, 11.5, 'middle')
    g.off()


CX1, CX2 = FX0 + 8, FX0 + 275
card('sep.l.ov', CX1, 860, C_OV, '겹침 (상태 3)', '× 0.45', ['Ŷ ↔ 정답: 스펙트럼 L1 (크기^0.3 · 복소)', '+ 0.5 × 파형 (SI-SDR · SNR)'], '겹침 구간 손실 (가중 0.45)',
     '나와 남이 함께 말한 프레임만 모아, 분리된 소리가 정답에 얼마나 가까운지를 잰다. 스펙트럼은 크기를 0.3제곱으로 눌러 비교하고(크기 차이 + 0.5 × 복소 차이), 파형은 SI-SDR과 SNR을 반씩 섞어 ±30 dB로 눌러 쓴다. 가장 어려운 구간이라 가중이 가장 크다.')
card('sep.l.solo', CX2, 860, C_SOLO, '나만 (상태 1 + 잔향 꼬리)', '× 0.15', ['Ŷ ↔ 정답: 스펙트럼 L1 (크기^0.3 · 복소)', '+ 0.25 × 파형 (SI-SDR · SNR)'], '혼자 말한 구간 손실 (가중 0.15)',
     '화자 k만 말한 프레임에서 같은 비교를 한다. 말이 끝난 직후라도 정답에 잔향 에너지가 남은 프레임(그 행의 큰 프레임 RMS의 5% 이상)은 여기에 넣는다.')
card('sep.l.mute', CX2, 948, C_MUTE, '내 말 없음 (남만 + 무음×0.35)', '× 0.20', ['비교 대상 없이 Ŷ의 에너지 자체를 벌준다', '정답이 실제로 조용한 프레임만'], '내가 말하지 않는 구간 손실 (가중 0.20)',
     '화자 k가 조용해야 하는 프레임에서 출력이 남아 있으면 벌준다: 0.1 × log(1 + |Ŷ|²/ε²) + 2 × |wave_hat|. 남만 말하는 프레임은 온전히, 아무도 말하지 않는 프레임은 0.35배로 센다. 정답에 잔향 꼬리가 남은 프레임은 뺀다. 이 항이 없으면 남의 말이 새어 나와 전사에 섞인다.')
card('sep.l.conf', CX1, 948, C_CONF, '신뢰도 (모든 프레임)', '× 0.05', ['conf_head ↔ exp(−3 × 스펙트럼 오차)', '교차 엔트로피 · Ŷ 쪽으로는 기울기 없음'], '신뢰도 손실 (가중 0.05)',
     'conf_head가 프레임마다 "분리가 얼마나 맞았는지"를 스스로 맞히게 한다. 목표값은 그 프레임의 실제 스펙트럼 오차로 만든 0~1 값이고, 기울기를 끊어 계산하므로 분리 결과 자체는 이 항으로 바뀌지 않는다.')
g.line(((FX0 + FX1) / 2, 860), ((FX0 + FX1) / 2, 838))
hb(g, 'sep.loss', (FX0 + FX1) / 2, 790, 430, 46, ['분리 손실 = 0.45·겹침 + 0.15·나만 + 0.20·내 말 없음 + 0.05·신뢰도', '길이를 맞추려 덧댄 프레임은 어느 항에도 넣지 않는다'], 'loss', '분리 손실',
   '네 항을 가중해 더한다. 상태별로 나누는 이유는, 한꺼번에 평균하면 프레임 수가 많은 쉬운 구간(혼자 말함, 조용함)이 겹침 구간을 묻어 버리기 때문이다. 묶음 안에서 짧은 행에 덧댄 프레임은 분모에서 뺀다.')
g.line(((FX0 + FX1) / 2, 790), ((FX0 + FX1) / 2, 768))
hb(g, 'sep.total', (FX0 + FX1) / 2, 720, 430, 46, ['전체 손실 = 분리 손실 + 1.0 × 전사 손실', '전사 손실은 오른쪽 탑에서 온다 · 그 기울기도 분리기까지 흐른다'], 'loss', '전체 손실',
   '분리 손실에 전사 백본의 손실을 가중 1.0으로 더한다. 분리기는 두 손실 모두에서 기울기를 받는다: 정답 소리에 가깝게, 그리고 전사가 잘 되게. sep_only 설정은 전사 손실 없이 분리 손실만 쓴다.')
g.raw('</g></g>')
# the same loss, folded: what is weighed, in one small box
ITEMS['sep.lossfold'] = ('분리 손실 (학습 때만)', '분리기가 낸 소리 Ŷ를, 시뮬레이션이 알려 주는 정답(화자 k만 낸 소리)과 비교해 만든다. 한꺼번에 평균하지 않고 정답 상태로 프레임을 나눠 따로 잰다: '
                         '겹친 구간(0.45)과 혼자 말한 구간(0.15)은 정답에 얼마나 가까운지를, 내가 말하지 않는 구간(0.20)은 출력이 얼마나 조용한지를 잰다. 신뢰도(0.05)는 conf_head가 분리 오차를 스스로 맞히게 한다. '
                         '여기에 전사 손실을 1.0배로 더한 것이 전체 손실이고, 두 손실의 기울기가 모두 분리기로 돌아간다. 추론 때는 정답이 없으므로 이 부분은 쓰이지 않는다. 눌러서 펼치면 항마다 식이 보인다.')
FW = 236
g.raw('<g class="lossfold hit" data-id="sep.lossfold" role="button" tabindex="0" aria-label="분리 손실 펼치기" style="cursor:pointer">')
g.raw(f'<rect x="{FX0}" y="760" width="{FW}" height="252" rx="12" style="fill:#fffaf6;stroke:#c98a5a;stroke-width:1.6;stroke-dasharray:7 4"/>')
g.txt(FX0 + FW / 2, 784, '분리 손실 (학습 때만)', 13.5, 'middle', 'b')
for a0, b0, k in SEG:
    g.raw(f'<rect x="{FX0+14+a0*(FW-28):.1f}" y="796" width="{(b0-a0)*(FW-28):.1f}" height="12" style="fill:{SEGC[k]};stroke:#777;stroke-width:.7"/>')
g.txt(FX0 + FW / 2, 828, '정답 상태로 프레임을 나눠 따로 잰다', 11.5, 'middle')
for i, (col, name, wt) in enumerate(((C_OV, '겹침: 정답과 비교', '× 0.45'), (C_SOLO, '나만: 정답과 비교', '× 0.15'), (C_MUTE, '내 말 없음: 조용한가', '× 0.20'), (C_CONF, '신뢰도: conf_head', '× 0.05'))):
    y = 852 + i * 22
    g.raw(f'<rect x="{FX0+16}" y="{y-10}" width="12" height="12" rx="2" style="fill:{col};stroke:#777;stroke-width:.7"/>')
    g.txt(FX0 + 36, y, name, 12); g.txt(FX0 + FW - 16, y, wt, 12, 'end', 'b')
g.txt(FX0 + FW / 2, 948, '+ 1.0 × 전사 손실 = 전체 손실', 12, 'middle', 'b')
g.txt(FX0 + FW / 2, 968, '기울기는 분리기로 돌아간다', 11.5, 'middle')
g.txt(FX0 + FW / 2, 998, '▾ 눌러서 펼치기', 12.5, 'middle', 'hintt')
g.raw('</g>')
L['loss'] = {'open': (FY0 - UP, FX1 + 10), 'fold': (700, FX0 + FW + 10)}
g.raw('<g class="m1">')
for i, t in enumerate(('마이크 1개일 때', '공간 채널 6개는 정보 없음', '→ 원본 · 나만 · 겹침과', '   목소리 서명으로 분리')):
    g.txt(1902, 1136 + i * 17, t, 11.5, c='b' if i == 0 else '')
g.raw('</g>')
ITEMS['sep.raw'] = ('기준 마이크 원본', '기준 마이크의 원본 소리가 9채널 특징의 첫 채널로 들어가고, 출력에서도 다시 섞인다. 분리기는 단서만 보지 않는다.')
g.on('hit', 'sep.raw'); feed(g, S, 1192, 1, '기준 마이크 원본 X_ref'); g.off()
g.off(); L['full']['sep'] = (1440, FY0, FX1 + 10, BASE)

# ---- asr: the transcription backbone, one of three
A, T0 = 2650, 760


def heads(g, key, loss_name, loss_desc):
    g.line((A, 868), (A, 852), arrow=False); g.line((A - 115, 852), (A + 115, 852), arrow=False)
    g.line((A - 115, 852), (A - 115, 838)); g.line((A + 115, 852), (A + 115, 838))
    hb(g, f'{key}.loss', A - 115, 788, 210, 48, [loss_name, '학습 · 기울기가 분리기까지 흐름'], 'loss', loss_name, loss_desc + ' 전체 손실 = 분리 손실 + 1.0 × 전사 손실이고, 기울기는 분리기까지 흐른다.', 12)
    hb(g, f'{key}.out', A + 115, 788, 210, 48, ['글 + 토큰 신뢰도', '추론 → 화자별로 모아 cpWER'], 'fix', '출력', '행마다 글과 토큰 신뢰도를 낸다. 화자별로 모아 cpWER를 잰다.', 12)


def mel4(g, key, own):
    hb(g, f'{key}.in', A, 1126, 560, 60, [f'4채널 입력 [R, 4, 128, T] · ①②는 {own} 고유의 log-mel', '① 분리된 소리  ② 기준 마이크 원본  ③ 내 방향 일치도  ④ 남 방향 일치도 + 상태'], 'fix', '4채널 mel 입력',
       f'전사 백본은 분리된 소리(①)만 받지 않는다. 기준 마이크의 원본(②)을 함께 받아, 분리가 지운 것을 원본에서 다시 볼 수 있다. ①②는 {own}가 원래 쓰는 방식 그대로 미분 가능하게 계산한 log-mel이다(그래서 학습 전 결과가 원본 모델과 같다). ③④는 분리기가 만든 일치도 지도를 mel 띠로 평균한 것이고, ④에는 상태별 치우침이 더해진다.')
    g.line((A, 1126), (A, 1092))
    hb(g, f'{key}.stem', A, 1040, 420, 50, ['첫 합성곱 1 → 4채널 (학습)', '①은 원래 가중치 · ②③④는 0에서 시작'], 'dec', '첫 합성곱 넓히기',
       '백본의 첫 합성곱을 입력 4채널로 넓힌다. 새 채널의 가중치가 0에서 시작하므로 첫 걸음의 출력은 원본 모델과 같고, 학습하면서 공간 단서를 쓰게 된다.')
    g.line((A, 1040), (A, 1006))


def parakeet(g):
    mel4(g, 'pk', 'Parakeet')
    hb(g, 'pk.enc', A, 954, 420, 50, ['FastConformer 인코더 ❄', '어텐션 선형층에 LoRA · BatchNorm 고정'], 'frz', 'FastConformer 인코더', '가중치는 얼리고 어텐션의 선형층에만 LoRA(r=16, α=32)를 붙인다. BatchNorm 통계는 고정한다.'); lora(g, A, 954, 420, 50)
    g.line((A, 954), (A, 920))
    hb(g, 'pk.joint', A, 868, 420, 50, ['joint ❄', '[R, 프레임, 토큰, 어휘]'], 'frz', 'joint', '인코더 프레임과 예측망 토큰의 모든 조합을 본다. 선형층에 LoRA를 붙여 소문자·무구두점 정답에 맞춘다. 이 텐서가 커서 full에서 메모리를 가장 많이 쓴다.'); lora(g, A, 868, 420, 50)
    hb(g, 'pk.pred', 2975, 954, 180, 50, ['예측망 ❄', '앞 토큰 (학습: 정답)'], 'frz', '예측망 (동결)', '앞에서 낸 토큰을 읽는 작은 언어 모델이다. LoRA를 붙이지 않고 그대로 둔다.', 12)
    g.line((2975, 954), (2975, 893), (A + 216, 893))
    heads(g, 'pk', 'TDT 손실', '토큰과 그 길이를 함께 맞히는 트랜스듀서 손실이다.')


def cohere(g):
    mel4(g, 'co', 'Cohere')
    hb(g, 'co.enc', A, 954, 420, 50, ['인코더 ❄', '어텐션 선형층에 LoRA'], 'frz', '인코더', '가중치는 얼리고 어텐션의 선형층에만 LoRA(r=16, α=32)를 붙인다. GPU에서는 bfloat16으로 돌고 첫 합성곱만 float32다.'); lora(g, A, 954, 420, 50)
    g.line((A, 954), (A, 920))
    hb(g, 'co.dec', A, 868, 420, 50, ['디코더 ❄', '앞 토큰 → 다음 토큰'], 'frz', '디코더', '인코더 출력을 보며 한 토큰씩 쓴다. 여기에도 LoRA를 붙인다.'); lora(g, A, 868, 420, 50)
    hb(g, 'co.tok', 2975, 954, 180, 50, ['시작 토큰 + 앞 토큰', '(학습: 정답 글)'], 'fix', '디코더 입력', 'Cohere 처리기가 주는 시작 토큰들 뒤에 앞에서 낸 토큰이 이어진다. 학습 때는 정답 글을 넣는다.', 12)
    g.line((2975, 954), (2975, 893), (A + 216, 893))
    heads(g, 'co', '교차 엔트로피', '다음 토큰을 맞히는 교차 엔트로피다.')


def moonshine(g):
    hb(g, 'mo.in', A, 1126, 560, 60, ['분리된 파형 wave_hat (행마다, 패딩 없이)', '+ mel 3장: ② 기준 마이크 원본 ③ 내 방향 일치도 ④ 남 방향 일치도 + 상태'], 'fix', 'Moonshine의 입력',
       'Moonshine은 mel이 아니라 파형을 받는다. 그래서 분리된 소리는 파형 그대로 넣고, 공간 단서 세 장은 옆 가지로 따로 넣는다. 패딩이 정규화를 흔들지 않도록 행을 하나씩 넣는다.')
    g.line((A - 150, 1126), (A - 150, 1092)); g.line((A + 150, 1126), (A + 150, 1096))
    hb(g, 'mo.stem', A - 150, 1040, 260, 50, ['합성곱 줄기 ❄', '파형 → 토큰 [1, N, d]'], 'frz', 'Moonshine 합성곱 줄기 (동결)', '원본 그대로의 파형 입력단이다. 손대지 않는다.')
    hb(g, 'mo.branch', A + 150, 1034, 270, 60, ['SpatialMelBranch (학습)', 'Conv2d ×3 → Linear', '마지막 층은 0에서 시작'], 'dec', 'SpatialMelBranch',
       '공간 단서 mel 3장을 작은 합성곱으로 줄이고, 토큰 수에 맞춰 늘린 뒤 인코더 폭으로 바꾼다. 마지막 층이 0에서 시작하므로 첫 걸음은 원본 Moonshine과 같다.')
    g.line((A - 150, 1040), (A - 150, 1010), (A - 13, 1010)); g.line((A + 150, 1034), (A + 150, 1010), (A + 13, 1010)); g.plus(A, 1010)
    g.line((A, 999), (A, 988))
    hb(g, 'mo.enc', A, 936, 420, 50, ['인코더 층 ❄', '어텐션 선형층에 LoRA'], 'frz', '인코더 층', '첫 층 바로 앞에서 공간 토큰을 더한다. 가중치는 얼리고 LoRA(r=16, α=32)만 학습한다.'); lora(g, A, 936, 420, 50)
    g.line((A, 936), (A, 920))
    hb(g, 'mo.dec', A, 868, 420, 50, ['디코더 ❄', '앞 토큰 → 다음 토큰'], 'frz', '디코더', '인코더 출력을 보며 한 토큰씩 쓴다. 여기에도 LoRA를 붙인다.'); lora(g, A, 868, 420, 50)
    hb(g, 'mo.tok', 2975, 936, 180, 50, ['시작 토큰 + 앞 토큰', '(학습: 정답 글)'], 'fix', '디코더 입력', '시작 토큰 뒤에 앞에서 낸 토큰이 이어진다. 학습 때는 정답 글을 넣는다.', 12)
    g.line((2975, 936), (2975, 893), (A + 216, 893))
    heads(g, 'mo', '교차 엔트로피', '다음 토큰을 맞히는 교차 엔트로피다.')


# key, name, model id, fill, edge, drawing, folded-box picture, folded-box line
# (yellow, green, rose: none is a node colour of this figure, which uses grey, blue, purple and orange)
BACKBONES = [
    ('parakeet', 'Parakeet-TDT-0.6b-v2', 'nvidia/parakeet-tdt-0.6b-v2 · NeMo', '#fff4bf', '#c9a400', parakeet,
     asr_art('mel', '4채널 mel → 인코더·joint에 LoRA', '예측망은 동결 · TDT 손실'), '학습: 첫 합성곱 · LoRA r=16'),
    ('cohere', 'Cohere transcribe nano', 'CohereLabs/cohere-transcribe-2.0-nano · transformers', '#dcf3d3', '#4c9a4c', cohere,
     asr_art('mel', '4채널 mel → 인코더·디코더에 LoRA', '교차 엔트로피'), '학습: 첫 합성곱 · LoRA r=16'),
    ('moonshine', 'Moonshine-base', 'UsefulSensors/moonshine-base · transformers', '#fbdbe6', '#c2577a', moonshine,
     asr_art('wave', '파형은 그대로, 공간 단서는 옆 가지로', '인코더·디코더에 LoRA · 교차 엔트로피'), '학습: SpatialMelBranch · LoRA r=16'),
]
g.on('col', 'asr')
for i, (key, name, mid, fill, edge, draw, art, line) in enumerate(BACKBONES):
    g.raw(f'<g class="bb{" on" if i == 0 else ""}" data-bb="{key}">')
    g.raw(f'<rect x="2270" y="{T0}" width="810" height="{BASE-T0}" rx="12" style="fill:{fill};stroke:{edge};stroke-width:2"/>')
    g.txt(3068, T0 + 22, f'{name} · 버튼으로 바뀌는 탑', 13, 'end', 'b')
    g.txt(2282, BASE - 5, mid, 11, c='mono')
    draw(g)
    g.raw('</g>')
g.raw('<g class="m1">'); g.txt(A - 278, 1117, '마이크 1개일 때: ③ = 0 · ④ = 상태만', 11.5, c='b'); g.raw('</g>')
ITEMS['asr.raw'] = ('기준 마이크 원본', '기준 마이크의 원본 소리가 전사 백본의 ② 채널로 들어간다. 분리된 소리(①)와 나란히 보므로, 분리가 지운 것을 원본에서 다시 볼 수 있다.')
g.on('hit', 'asr.raw'); feed(g, A + 200, 1186, 1, '기준 마이크 원본 (②)', stub=True); g.off()
g.off(); L['full']['asr'] = (2270, T0, 3080, BASE)


def wire(key, name, label, title, desc):
    ITEMS[key] = (title, desc)
    g.raw(f'<g class="hit" data-id="{key}" data-wire="{name}"><path class="ln" marker-end="url(#@)"/>'); g.txt(0, 0, label, 13, 'middle', 'b'); g.raw('</g>')


wire('w.cue', 'cue', '기준 마이크 원본 + 단서', '기준 마이크 원본과 단서', '기준 마이크의 원본 X_ref가 그대로 가고, 회의 전체 길이로 계산한 화자 K명분의 단서(Y_mvdr, C_target, C_interf, 목소리 서명 v_q)가 덧붙는다.')
wire('w.rows', 'rows', '행: 원본 + 단서 [R, …]', '행 묶음', '자른 행들이 분리기로 간다. 행마다 기준 마이크 원본과 단서가 함께 들어 있다. turn이면 차례 하나가, full이면 회의 전체(또는 30 s 이하 창)가 한 행이다.')
wire('w.wave', 'wave', '분리된 소리 Ŷ + 기준 마이크 원본', '분리기에서 전사 백본으로', '분리된 소리만 넘기지 않는다. 분리된 파형 wave_hat과 함께 기준 마이크의 원본 파형 wave_ref가 간다. 분리가 틀렸을 때 전사 백본이 원본을 보고 고칠 수 있다. 반대 방향으로는 전사 손실의 기울기가 분리기까지 흐른다.')
wire('w.aux', 'aux', '방향 일치도 · 상태 (분리기를 거치지 않음)', '행 자르기에서 전사 백본으로 바로', '첫 탑에서 계산하고 행으로 자른 방향 일치도(C_target, C_interf)와 상태가 분리기 신경망을 거치지 않고 전사 백본의 ③④ 채널로 바로 간다. 그래서 전사 백본은 분리된 소리, 원본, 공간 단서를 모두 본다. 목소리 서명 v_q는 여기로 가지 않는다: 누구 목소리를 남길지는 분리기 안에서(FiLM) 정해지고, 전사 백본은 그 결과를 받는다. 마이크가 1개면 일치도는 0이다.')
RG = 140  # between the two rows: room for a wire, its label and what hangs under the upper tower
L['wires'] = [{'name': 'cue', 'from': 'cue', 'to': 'cut', 'fo': (300, 850), 'ti': (C + 230, 981), 'fd': 100, 'lane': 20, 'rank': 0, 'up': 1, 'right': 1},
              {'name': 'rows', 'from': 'cut', 'to': 'sep', 'fo': (C, 770), 'ti': (S - 220, 1156), 'fd': 100, 'lane': 52, 'rank': 0},
              {'name': 'wave', 'from': 'sep', 'to': 'asr', 'fo': (S, 700), 'ti': (A - 280, 1170), 'fd': 115, 'lane': 14, 'rank': 0, 'up': 1},
              {'name': 'aux', 'from': 'cut', 'to': 'asr', 'fo': (C + 150, 770), 'ti': (A - 280, 1142), 'fd': 75, 'lane': 26, 'rank': 1}]
# two columns, each [bottom, top]: the signal climbs the left column, crosses, and climbs the right one
L['act'] = {'ys': BASE - 95, 'cue': 1118, 'cut': 1155}
L.update(fold={k: (330, 200) for k in ('cue', 'cut', 'sep', 'asr')}, base=BASE, cols=[['cue', 'cut'], ['sep', 'asr']], rowgap=RG, colgap=150, lane1=LANE[1])

FOLDED = {'cue': ('공간 · 목소리 단서', ['전통적인 신호 처리 · 학습 없음'], 'fix', cue_art(), '실시간이 아니다: 녹음이 끝난 회의 전체에서 화자마다 공간 통계와 목소리 서명을 계산한다. 공간 쪽은 STFT · 공간 공분산 · MVDR 같은 전통적인 신호 처리이고, 목소리 쪽은 동결한 ECAPA다. 행들은 이 결과에서 자기 구간만 잘라 쓴다. 학습하는 것은 없다.'),
          'cut': ('행 자르기: turn / full', ['turn과 full이 다른 유일한 곳'], 'fix', cut_art(), CUT_TEXT, CUT_PIC),
          'sep': ('분리기 SpatialVoiceSeparator', [f'학습 {SEP_PARAMS:,}개 · sep_only에서 이어 받음'], 'dec', sep_art(),
                  f'화자 한 명의 소리만 남기는 작은 신경망이다({SEP_PARAMS:,}개). 전사 없이 5,000걸음 학습한 sep_only의 best.pt에서 이어 받고, 전사 손실의 기울기도 받아 함께 학습한다.')}
for name, (x0, y0, x1, y1) in L['full'].items():
    w, h = L['fold'][name]
    ITEMS[f'col.{name}'] = ('전사 백본', '버튼으로 고른 백본이다. 세 모델은 이 탑만 다르다.') if name == 'asr' else (FOLDED[name][0], *FOLDED[name][4:])
    g.raw(f'<g class="colbox" data-col="{name}" data-id="col.{name}" tabindex="0" role="button" aria-label="펼치기">')
    variants = ([(f' class="bb{" on" if i == 0 else ""}" data-bb="{k}"', n + ' ❄ + LoRA', [ln], '', f' style="fill:{fill};stroke:{edge}"', art) for i, (k, n, _, fill, edge, _, art, ln) in enumerate(BACKBONES)]
                if name == 'asr' else [('', FOLDED[name][0], FOLDED[name][1], FOLDED[name][2], '', FOLDED[name][3])])
    for attr, title, lines, cls, style, art in variants:
        g.raw(f'<g{attr}>')
        g.raw(f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" class="cb {cls}"{style}/>')
        g.txt(w / 2, 32, title, 17, 'middle', 'b'); g.raw(art)
        for i, l in enumerate(lines): g.txt(w / 2, h - 38 - (len(lines) - 1 - i) * 20, l, 12.5, 'middle')
        g.raw('</g>')
    g.txt(w / 2, h - 14, '▾ 눌러서 펼치기', 12.5, 'middle', 'hintt')
    pass  # ownership chips removed at the user's request
    if name in ('cue', 'cut'): act_arrow(g, [(-40, 120), (0, 120)])
    if name == 'cue': feed_all(g, w / 2, h + 2, h - BASE, '켜진 마이크 전부')
    elif name != 'cut': feed(g, w / 2, h + 2, 1, '기준 마이크 원본', h - BASE, stub=name == 'asr')
    else: g.txt(w / 2, h + 34, '활동만 받음 (마이크 소리는 쓰지 않음)', 12.5, 'middle', 'hintt')
    g.raw('</g>')
    g.raw(f'<g class="fold" data-col="{name}" role="button" tabindex="0" aria-label="접기"><rect x="{x0+2}" y="{y1+12}" width="62" height="24" rx="5" class="foldr"/>')
    g.txt(x0 + 33, y1 + 29, '▴ 접기', 12.5, 'middle', 'b'); g.raw('</g>')
MH = 400 + RG
ITEMS['col.pre'] = ('전처리: 화자를 가를 단서 만들기', '학습하는 것이 없는 두 단계다. ① 공간 · 목소리 단서: 녹음이 끝난 회의 전체에서 화자마다 방향(공간 통계)과 목소리 서명 v_q를 구한다. ② 행 자르기: 그 결과를 화자별 행으로 자른다. '
                    '둘 다 "활동"을 쓴다. 활동은 누가 언제 말했는지를 0.125 s 칸마다 적은 표 [K, Ta]이고, 모델이 만드는 것이 아니라 입력으로 받는다(화자 분할 결과에 해당한다). 학습과 평가에서는 시뮬레이션의 실제 활동을 일부러 흔들어서 준다. ' + NO_SPK)
g.raw('<g class="merged" data-id="col.pre" tabindex="0" role="button" aria-label="둘로 나누기" style="cursor:pointer">')
g.raw(f'<rect x="0" y="0" width="330" height="{MH}" rx="12" class="cb fix"/>')
g.txt(165, 32, '② 행 자르기: turn / full', 17, 'middle', 'b'); g.raw(cut_art()); g.txt(165, 172, 'turn과 full이 다른 유일한 곳', 12.5, 'middle')
g.raw(f'<path d="M165 {200+RG-22} L165 222" style="fill:none;stroke:#555;stroke-width:2"/><path d="M159 224 L165 212 L171 224 Z" style="fill:#555;stroke:none"/>')
g.txt(177, 200 + RG / 2 + 4, '원본 + 단서를 행으로 자른다', 12)
g.raw(f'<g transform="translate(0 {200+RG})">'); g.txt(165, 32, '① 공간 · 목소리 단서', 17, 'middle', 'b'); g.raw(cue_art())
g.txt(165, 162, '신호 처리 + 목소리 서명 추출기 · 학습 없음', 12.5, 'middle'); g.txt(165, 186, '▾ 눌러서 둘로 나누기', 12.5, 'middle', 'hintt'); g.raw('</g>')
feed_all(g, 165, MH + 2, MH - BASE, '켜진 마이크 전부')
act_arrow(g, [(-40, 120), (0, 120)]); act_arrow(g, [(-40, MH - 80), (0, MH - 80)])
pass  # ownership chips removed at the user's request
g.raw('</g>')
g.raw(f'<g class="unsplit" data-id="col.pre" role="button" tabindex="0" aria-label="하나로 합치기" style="cursor:pointer"><rect x="-104" y="{BASE+14}" width="68" height="24" rx="5" class="foldr"/>')
g.txt(-70, BASE + 31, '합치기', 12.5, 'middle', 'b'); g.raw('</g>')
ITEMS['act.src'] = ('활동 표 (누가 언제 말했나)', '화자 구분은 새로 만들지 않고 기존 모델 meeting_b를 재활용한다. 활동 표만 주면 되므로 다른 화자 구분 모델로 바꿔 끼울 수 있지만, 전체를 경량으로 두려고 가장 가벼운 meeting_b를 썼다. meeting_b가 낸 활동 표 [K, Ta]를 받아 화자별 공간 공분산, 목소리 서명의 창 가중, 행 자르기에 쓴다.')
g.raw(f'<path class="acttrunk" d="M0 0" style="fill:none;stroke:{AMBER};stroke-width:2.4"/>')
g.on('hit', 'act.src')
g.raw(f'<rect x="-290" y="{BASE-131}" width="220" height="72" rx="10" style="fill:#fff3d6;stroke:{AMBER};stroke-width:1.6"/>')
g.txt(-180, BASE - 107, '활동 표 [K, Ta]', 13.5, 'middle', 'b')
g.txt(-180, BASE - 88, '누가 언제 말했나', 11.5, 'middle')
g.txt(-180, BASE - 70, '기존 모델 meeting_b 재활용', 12, 'middle', 'b')
g.off()
ITEMS['mics'] = ('마이크', '녹음이 끝난 회의 전체다(실시간 아님). 마이크 전부(1~4개)는 첫 탑의 공간 계산에만 쓰인다: 공분산, MVDR, 방향 일치도. 그중 기준 마이크 하나의 원본 소리는 가공 없이 분리기와 전사 백본까지 직접 들어간다. 행 자르기는 소리를 쓰지 않고 활동(누가 언제)만 쓴다.')
g.raw(f'<g class="mics hit" data-id="mics"><rect class="strip" x="0" y="{STRIP_Y}" width="600" height="{STRIP_H}" rx="10" style="fill:#f4f8f8;stroke:#999;stroke-width:1.2"/>')
for mic in (4, 3, 2, 1):
    ref, y = mic == 1, LANE[mic]
    color = TEAL if ref else GREY
    g.raw(f'<g class="mk mk{mic}"><text x="74" y="{y+4.5}" font-size="12.5" text-anchor="end" font-weight="{700 if ref else 400}" style="fill:{color}">{"기준 마이크" if ref else f"마이크 {mic}"}</text>'
          f'<circle cx="90" cy="{y}" r="8" style="fill:{color if ref else "#fff"};stroke:{color};stroke-width:1.8"/>'
          f'<rect x="87.5" y="{y-4.5}" width="5" height="9" rx="2.5" style="fill:{"#fff" if ref else color};stroke:none"/>'
          + (f'<path class="reflane" d="M98 {y} L600 {y}" style="fill:none;stroke:{TEAL};stroke-width:2.6"/>' if ref else
             f'<path d="M98 {y} L{LANE_X0} {y}" style="fill:none;stroke:{GREY};stroke-width:2.6"/>') + '</g>')
g.raw(f'<path class="refup" d="M0 0" style="fill:none;stroke:{TEAL};stroke-width:2.6"/>')
g.raw(f'<text class="mnote" x="14" y="{STRIP_Y+STRIP_H-10}" font-size="12.5"></text>')
g.raw('</g>')
L['feed'] = {'sep': S, 'asr': A + 200}
g.layout = L
FIG = g

used = set(re.findall(r'data-id="([^"]+)"', FIG.svg()))
assert used <= set(ITEMS), sorted(used - set(ITEMS))

INTRO = ('<h2>SASR: 분리기 + 전사 백본</h2><p>' + NO_SPK + '</p><p>실시간 모델이 아니다: 녹음이 끝난 회의 전체를 받아 처리한다. 화자의 방향과 목소리를 회의 전체에서 구하고, 행마다 그 결과를 잘라 쓴다.</p><p>분리한 소리만 전사기에 넘기는 방식(GSS → ASR)과 다른 점은 세 가지다. ① 기준 마이크의 원본 소리가 분리기와 전사 백본까지 그대로 가고, 공간·목소리 단서는 거기에 덧붙이는 정보다. ② 분리기가 MVDR 출력을 고쳐 쓰는 신경망이다. ③ 분리기와 전사 백본을 함께 학습한다(전사 손실의 기울기가 분리기까지 흐른다). 원본 그대로 들어가는 것은 기준 마이크 하나이고, 나머지 마이크는 MVDR와 방향 일치도를 거쳐서 들어간다.</p><p>네 탑이 왼쪽에서 오른쪽으로 이어지고, 탑 안은 아래에서 위로 흐른다. 큰 상자를 누르면 펼쳐진다. '
         '</p><p>회색 = 학습 없이 정해진 계산이다: STFT · 공간 공분산 · MVDR 같은 전통적인 신호 처리로 단서를 만들고, 규칙대로 자르고 쌓는다. 파랑 ❄ = 동결한 신경망 · 보라·살구 = 새로 학습 · 주황 테 = 동결 가중치 위에 LoRA(r=16, α=32).</p>'
         '<p>세 백본은 마지막 탑만 다르고, turn과 full은 "행 자르기" 탑만 다르다. 분리기는 sep_only(전사 없이 5,000걸음)의 best.pt에서 이어 받고 6,000걸음을 함께 학습한다.</p>')

PAGE_CSS = (css + ''':root{--line:#b9c6cc;--muted:#536772}
.pick{display:flex;gap:8px;margin:14px 0 10px;flex-wrap:wrap;align-items:center}
.pick button{font:inherit;font-size:15px;padding:8px 16px;border:1.5px solid #555;border-radius:8px;color:#1b1b1b;cursor:pointer}
.pick .bbtn[aria-pressed="true"]{font-weight:700;box-shadow:0 0 0 3px #1b1b1b}.pick .bbtn[aria-pressed="false"]{opacity:.6}
.pick .all{background:#fff;font-size:14px;padding:6px 12px}.pick .sp{flex:1}
.hint{font-size:13px;color:var(--muted)}
.canvas{overflow-x:auto;background:#fff;border:1px solid var(--line);border-radius:8px;padding:8px}
.panel{margin-top:12px;border:1px solid var(--line);border-radius:8px;padding:14px 18px;min-height:96px}.panel h2{font-size:18px;margin:0 0 6px}.panel p{margin:0 0 8px;max-width:110ch}
svg .bb,svg .md{display:none}svg .bb.on,svg .md.on{display:inline}

.sasr-tw[data-m="1"] .mk2{opacity:.13}.sasr-tw[data-m="1"] .mk3{opacity:.13}.sasr-tw[data-m="1"] .mk4{opacity:.13}.sasr-tw[data-m="2"] .mk3{opacity:.13}.sasr-tw[data-m="2"] .mk4{opacity:.13}.sasr-tw[data-m="3"] .mk4{opacity:.13}
.sasr-tw[data-m="1"] .sp{opacity:.3}.sasr-tw[data-m="1"] .sp rect{stroke-dasharray:5 4}.sasr-tw[data-m="1"] .spl .ln{stroke-dasharray:4 6;opacity:.5}.sasr-tw[data-m="1"] [data-wire="aux"] .ln{stroke-dasharray:7 6;opacity:.55}.fig .m1{display:none}.sasr-tw[data-m="1"] .m1{display:inline}.fig .m1 text,.sasr-tw[data-m="1"] .m1hi text{fill:#b3541e}.sasr-tw[data-m="1"] .m1hi text{font-weight:700}
.who{font-size:13px;margin:0 0 10px;line-height:2}.who .chip{display:inline-block;border:1.4px solid;border-radius:11px;padding:0 9px;font-weight:700;line-height:1.6;margin:0 4px 0 8px}.who .chip:first-child{margin-left:0}
.panel .pic{overflow-x:auto;margin:6px 0}.panel .pic svg{max-width:900px}
.pick .seg{display:inline-flex;border:1.5px solid #555;border-radius:8px;overflow:hidden}.pick .seg button{border:0;border-radius:0;background:#fff;padding:8px 18px}.pick .seg button+button{border-left:1.5px solid #555}.pick .seg.n button{padding:8px 13px}.pick .seg button[aria-pressed="true"]{background:#1b1b1b;color:#fff;font-weight:700}
.pick .cfg{font-family:ui-monospace,Menlo,monospace;font-size:13px;color:var(--muted)}
.fig svg text.hintt{fill:#555}.fig .hit,.fig .colbox,.fig .fold{cursor:pointer}
.fig .hit:hover rect,.fig .hit:hover circle{stroke:#1f5fa8;stroke-width:2.6}.fig .mics.hit:hover circle{stroke-width:1.8}.fig .hit:hover path.ln{stroke:#1f5fa8;stroke-width:2.6}.fig .hit:hover text{fill:#1f5fa8}
.fig .sel rect,.fig .sel circle{stroke:#d35400!important;stroke-width:3.2!important}.fig .sel path.ln{stroke:#d35400;stroke-width:3}
.fig .cb{stroke:#555;stroke-width:1.6}.fig .colbox:hover .cb{stroke:#1f5fa8!important;stroke-width:3}
.fig .foldr{fill:#fff;stroke:#888}.fig .fold:hover .foldr{stroke:#1f5fa8;stroke-width:2}''')

# layout() is the one of TOWERS_JS in make_architecture_explorer.py (towers side by side, wires over the towers between)
PAGE_JS = r'''(function(){
const ROOT=document.querySelector('.sasr-tw'),D=JSON.parse(ROOT.querySelector('script[type="application/json"]').textContent);
const IT=D.items,LY=D.layout,canvas=ROOT.querySelector('.canvas'),panel=ROOT.querySelector('.panel'),svg=canvas.querySelector('svg');
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const open=new Set();let pinned=null,hover=null,lossOpen=false,voiceOpen=false,merged=false;const pre=c=>merged&&(c==='cue'||c==='cut'),on=c=>open.has(c)&&!pre(c);
function setWire(name,pts,lab){const g=canvas.querySelector(`[data-wire="${name}"]`);g.querySelector('path').setAttribute('d','M'+pts.map(p=>p[0]+' '+p[1]).join(' L'));
  const t=g.querySelector('text');t.setAttribute('x',lab[0]);t.setAttribute('y',lab[1])}
function layout(){
  const lo=LY.loss[lossOpen?'open':'fold'];LY.full.sep[1]=lo[0];LY.full.sep[2]=lo[1];
  LY.full.cue[2]=LY.voice[voiceOpen?1:0];svg.querySelector('.vfull').style.display=voiceOpen?'':'none';
  svg.querySelector('.lossfull').style.display=lossOpen?'':'none';svg.querySelector('.lossfold').style.display=lossOpen?'none':'';
  const X={},dx={},dy={},top={},cx={},W={},B=LY.base;let x=0,xr=0;
  const sz=c=>on(c)?[LY.full[c][2]-LY.full[c][0],B-LY.full[c][1]]:LY.fold[c];
  LY.cols.forEach(([b,t])=>{const sb=sz(b),st=sz(t);
    [[b,sb,B],[t,st,B-sb[1]-LY.rowgap]].forEach(([c,s,by])=>{X[c]=x;dx[c]=x-LY.full[c][0];dy[c]=by-B;top[c]=by-s[1];cx[c]=x+s[0]/2;W[c]=s[0]});
    xr=x+Math.max(sb[0],st[0]);x=xr+LY.colgap});
  canvas.querySelectorAll('g.col').forEach(g=>{const c=g.dataset.col;g.style.display=on(c)?'':'none';g.setAttribute('transform',`translate(${dx[c]} ${dy[c]})`)});
  canvas.querySelectorAll('.colbox').forEach(b=>{const c=b.dataset.col;b.style.display=on(c)||pre(c)?'none':'';b.setAttribute('transform',`translate(${X[c]} ${top[c]})`)});
  canvas.querySelectorAll('.fold').forEach(b=>{const c=b.dataset.col;b.style.display=on(c)?'':'none';b.setAttribute('transform',`translate(${dx[c]} ${dy[c]})`)});
  const mb=canvas.querySelector('.merged');mb.style.display=merged?'':'none';mb.setAttribute('transform',`translate(${X.cue} ${top.cut})`);
  canvas.querySelector('.unsplit').style.display='none';
  LY.wires.forEach(w=>{canvas.querySelector(`[data-wire="${w.name}"]`).style.display=merged&&w.name==='cue'?'none':'';
    const s=on(w.from)?[w.fo[0]+dx[w.from],w.fo[1]+dy[w.from]]:[cx[w.from],top[w.from]];
    const e=on(w.to)?[w.ti[0]+dx[w.to],w.ti[1]+dy[w.to]]:[X[w.to]+(w.right?W[w.to]:0),top[w.to]+w.fd];
    const yh=w.up?top[w.from]-34:top[w.from]-40-28*w.rank,lx=w.right?X[w.to]+W[w.to]+w.lane:X[w.to]-w.lane;
    setWire(w.name,[s,[s[0],yh],[lx,yh],[lx,e[1]],e],[(s[0]+lx)/2,yh-8]);
    if(w.up&&!w.right){const t=canvas.querySelector(`[data-wire="${w.name}"] text`);t.setAttribute('x',lx+8+t.getComputedTextLength()/2)}});
  const A=LY.act,yc=on('cue')?A.cue:top.cue+120,yt=on('cut')?A.cut+dy.cut:top.cut+120;
  canvas.querySelector('.acttrunk').setAttribute('d',`M-70 ${A.ys} L-40 ${A.ys} M-40 ${Math.max(A.ys,yc)} L-40 ${yt}`);
  const mg=canvas.querySelector('g.mics'),gx=xr+28,sy=B+dy.asr+62,fa=on('asr')?LY.feed.asr+dx.asr:cx.asr;
  mg.querySelector('.strip').setAttribute('width',gx+14);
  const rl=mg.querySelector('.reflane');rl.setAttribute('d',rl.getAttribute('d').replace(/L[-\d.]+ /,'L'+gx+' '));
  mg.querySelector('.refup').setAttribute('d',`M${gx} ${LY.lane1} L${gx} ${sy} L${fa} ${sy}`);
  canvas.querySelectorAll('[data-id]').forEach(g=>g.classList.toggle('sel',g.dataset.id===pinned));
  const a=svg.getBBox();svg.setAttribute('viewBox',[a.x-12,a.y-12,a.width+24,a.height+24].map(Math.round).join(' '));
  svg.style.minWidth=Math.round(a.width*.72)+'px';svg.style.maxWidth=Math.round(a.width*1.15)+'px';
}
function show(id){const it=id&&IT[id];
  panel.innerHTML=it?`<h2>${esc(it[0])}</h2><p>${esc(it[1])}</p>`+(it[2]||'')+(id.startsWith('col.')&&id!=='col.pre'?`<p class="hint">${on(id.slice(4))?'펼쳐져 있다. 탑 아래의 ‘접기’로 다시 접는다.':'눌러서 펼치기'}</p>`:''):D.intro+'<p class="hint">상자나 선에 마우스를 올리면 설명이 나온다. 누르면 고정된다.</p>'}
const target=ev=>{const g=ev.target.closest&&ev.target.closest('[data-id],.fold');return g&&canvas.contains(g)?g:null};
canvas.addEventListener('mouseover',ev=>{const g=target(ev),id=g&&g.dataset.id||null;if(id===hover)return;hover=id;show(id||pinned)});
canvas.addEventListener('mouseleave',()=>{hover=null;show(pinned)});
function act(g){
  if(!g)pinned=null;
  else if(g.classList.contains('merged')){merged=false;pinned='col.pre'}
  else if(g.classList.contains('unsplit')){merged=true;pinned=null}
  else if(g.classList.contains('vtoggle')){voiceOpen=!voiceOpen;pinned=voiceOpen?'cue.ecapa.in':'cue.ecapa'}
  else if(g.classList.contains('lossfold')){lossOpen=true;pinned='sep.lossfold'}
  else if(g.classList.contains('lossclose')){lossOpen=false;pinned=null}
  else if(g.classList.contains('fold')){open.delete(g.dataset.col);pinned=null}
  else if(g.classList.contains('colbox')){open.add(g.dataset.col);pinned='col.'+g.dataset.col}
  else pinned=pinned===g.dataset.id?null:g.dataset.id;
  hover=null;layout();show(pinned)}
canvas.addEventListener('click',ev=>act(target(ev)));
canvas.addEventListener('keydown',ev=>{if(ev.key==='Enter'||ev.key===' '){const g=target(ev);if(g){ev.preventDefault();act(g)}}});
ROOT.querySelectorAll('.all').forEach(b=>b.addEventListener('click',()=>{LY.cols.flat().forEach(c=>b.dataset.all==='open'?open.add(c):open.delete(c));lossOpen=voiceOpen=b.dataset.all==='open';pinned=null;layout();show(null)}));
ROOT.querySelectorAll('.bbtn').forEach(b=>b.addEventListener('click',()=>{const k=b.dataset.bb;
  ROOT.querySelectorAll('.bbtn').forEach(o=>o.setAttribute('aria-pressed',o===b?'true':'false'));
  svg.querySelectorAll('.bb').forEach(n=>n.classList.toggle('on',n.dataset.bb===k));cfg();layout();show(pinned)}));
ROOT.querySelectorAll('.mbtn').forEach(b=>b.addEventListener('click',()=>{const k=b.dataset.md;
  ROOT.querySelectorAll('.mbtn').forEach(o=>o.setAttribute('aria-pressed',o===b?'true':'false'));
  svg.querySelectorAll('.md').forEach(n=>n.classList.toggle('on',n.dataset.md===k));cfg();layout();show(pinned)}));
const MN={1:'마이크 1개: 방향을 잴 수 없다 → 공간 계산을 건너뛴다 (Y_mvdr = X_ref, 방향 일치도 = 0, 공간 유무 채널 꺼짐). 기준 마이크 원본과 목소리 서명으로 분리한다.'};
function mics(n){ROOT.dataset.m=n;ROOT.querySelectorAll('.nbtn').forEach(o=>o.setAttribute('aria-pressed',o.dataset.n==n?'true':'false'));
  svg.querySelector('[data-wire="aux"] text').textContent=n==1?'방향 일치도 = 0 · 상태만 (분리기를 거치지 않음)':'방향 일치도 · 상태 (분리기를 거치지 않음)';
  svg.querySelector('.mnote').textContent=MN[n]||`마이크 ${n}개: ${n}×${n} 공간 공분산 → MVDR · 방향 일치도. 기준 마이크만 원본 그대로 분리기와 전사 백본까지 간다. 신경망이 받는 모양은 마이크 수와 무관하게 같다.`}
ROOT.querySelectorAll('.nbtn').forEach(b=>b.addEventListener('click',()=>mics(b.dataset.n)));mics(4);
function cfg(){ROOT.querySelector('.cfg').textContent='configs/sasr/'+ROOT.querySelector('.bbtn[aria-pressed="true"]').dataset.bb+'_'+ROOT.querySelector('.mbtn[aria-pressed="true"]').dataset.md+'.json'}
cfg();
layout();show(null);window.sasrLayout=layout;
})();'''


def page(embed=False):
    buttons = ''.join(f'<button type="button" class="bbtn" data-bb="{key}" aria-pressed="{"true" if i == 0 else "false"}" style="background:{fill};border-color:{edge}">{E(name)}</button>'
                      for i, (key, name, _, fill, edge, _, _, _) in enumerate(BACKBONES))
    data = {'items': ITEMS, 'layout': FIG.layout, 'intro': INTRO}
    return (f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>SASR 구조</title><style>{PAGE_CSS}{"body{margin:0;padding:0;background:#fff}main{max-width:none;margin:0;padding:0}" if embed else ""}</style></head><body><main>'
            + ('' if embed else '<h1>SASR 경량 백본 3종의 구조 (초안)</h1><p>sasr/ 코드를 읽고 그렸다. 실시간 모델이 아니고, 녹음이 끝난 회의 전체를 받아 처리한다. 백본 안쪽의 층 수·폭은 이 맥에서 모델을 내려받아 확인하지 않아 적지 않았다.</p>') +
            f'<div class="sasr-tw"><div class="pick" role="group" aria-label="전사 백본 고르기"><span class="hint">전사 백본</span>{buttons}'
            f'<span class="hint" style="margin-left:14px">행 자르기</span><span class="seg" role="group" aria-label="행 자르기 방식"><button type="button" class="mbtn" data-md="turn" aria-pressed="true">turn</button>'
            f'<button type="button" class="mbtn" data-md="full" aria-pressed="false">full</button></span><span class="cfg"></span><span class="hint" style="margin-left:14px">마이크 수</span><span class="seg n" role="group" aria-label="마이크 수">'
            + ''.join(f'<button type="button" class="nbtn" data-n="{n}" aria-pressed="false">{n}</button>' for n in (1, 2, 3, 4)) + '</span>'
            f'<span class="sp"></span>'
            f'<button type="button" class="all" data-all="open">모두 펼치기</button><button type="button" class="all" data-all="close">모두 접기</button></div>'
            f'<div class="canvas fig">{FIG.svg()}</div><aside class="panel" aria-live="polite"></aside>'
            f'<script type="application/json">{json.dumps(data, ensure_ascii=False).replace("</", "<" + chr(92) + "/")}</script></div>'
            f'<script>{PAGE_JS}</script>' + (EMBED_JS if embed else '') + '</main></body></html>')


# inside index.html the figure lives in an iframe (its own styles and script): it sizes the frame to its content, and
# draws again when the tab that holds it is first shown (a hidden frame has no size to lay out in)
EMBED_JS = ('<script>(function(){const f=window.frameElement;if(!f)return;let w=0;'
            'const fit=()=>{const nw=document.documentElement.clientWidth;if(!nw)return;if(nw!==w){w=nw;window.sasrLayout&&window.sasrLayout()}'
            'f.style.height=Math.ceil(document.querySelector("main").getBoundingClientRect().height+8)+"px"};'
            'new ResizeObserver(fit).observe(document.documentElement);new ResizeObserver(fit).observe(document.querySelector("main"));'
            'document.addEventListener("click",()=>setTimeout(fit,60));fit()})();</script>')
EMBED_HEAD = ('<div class="subtopic-block"><h3 id="arch-fig-14" class="subtopic-h3" data-subtopic="Fig. 14 SASR: 분리기와 경량 전사 백본 3종"><span class="sub-num">Fig. 14</span>SASR: 분리기와 경량 전사 백본 3종</h3>'
              '<p>전사기를 Qwen3-ASR-1.7B 대신 가벼운 공개 모델 셋(Parakeet-TDT-0.6b-v2, Cohere transcribe nano, Moonshine-base)으로 바꾼 경로입니다. 화자 구분은 새로 만들지 않고 <code>meeting_b</code>의 활동 표를 받습니다. '
              '그 표와 여러 마이크로 화자별 방향 단서와 목소리 서명을 구하고, 분리기가 그 화자의 소리만 남긴 뒤, LoRA를 붙인 전사 백본이 적습니다. 실시간이 아니라 녹음이 끝난 회의 전체를 처리합니다. '
              '상자를 누르면 펼쳐지고, 위 단추로 전사 백본, 행 자르기 방식(turn · full), 마이크 수를 바꿉니다. <code>sasr/</code> 코드를 읽고 그렸으며, 백본 안쪽의 층 수와 폭은 모델을 내려받아 확인하지 않아 적지 않았습니다. 여섯 실행(백본 3종 × turn · full)은 학습을 마쳤고, 평가셋 채점은 아직입니다. 검증 값은 그림 아래 표 12.1에 있습니다.</p>')

# 학습 결과: sasr_a100.ipynb의 "VC-SASR 3x2 RESULTS" 출력(2026-12-11)에서 옮겨 적은 값.
# last_val은 6,000걸음의 검증 값, best_criterion은 고른 걸음의 '흐트린 활동' M = 1~4 평균이다.
# 검증은 sasr/train.py validate(): dev-clean으로 만든 40초 회의 12개(2~6명), 화자별 단어 오류율.
SASR_VAL = [  # (이름, 학습 파라미터, L4 시간, 흐트림 M1..M4, 정답 활동 M4, 겹침 있음 M4, 겹침 없음 M4, 고른 걸음, 고른 걸음의 기준값)
    ('Cohere nano · full', '3,890,714', '5.4', (0.252, 0.223, 0.195, 0.187), 0.173, 0.287, 0.053, '5,500', 0.205),
    ('Parakeet · full', '3,767,930', '4.8', (0.253, 0.226, 0.202, 0.201), 0.192, 0.312, 0.053, '6,000', 0.221),
    ('Parakeet · turn', '3,767,930', '4.9', (0.276, 0.246, 0.225, 0.214), 0.200, 0.319, 0.072, '5,500', 0.240),
    ('Cohere nano · turn', '3,890,714', '5.8', (0.260, 0.252, 0.235, 0.229), 0.192, 0.329, 0.094, '5,000', 0.241),
    ('Moonshine · full', '2,473,882', '5.7', (0.432, 0.356, 0.341, 0.325), 0.304, 0.438, 0.172, '6,000', 0.364),
    ('Moonshine · turn', '2,473,882', '10.5', (0.437, 0.361, 0.341, 0.336), 0.318, 0.421, 0.223, '3,500', 0.367),
]


def embed_tail():
    rows = ''.join(
        f'<tr><th scope="row">{n}</th><td>{pp}</td><td>{h}</td><td>{" / ".join(f"{v:.3f}" for v in d)}</td>'
        f'<td>{r:.3f}</td><td>{o:.3f} / {pl:.3f}</td><td>{st} · {c:.3f}</td></tr>'
        for n, pp, h, d, r, o, pl, st, c in SASR_VAL)
    return (
        '<div tabindex="0" role="region" aria-labelledby="cap-sasr-val" class="table-wrap" style="margin-block-start: 1.25rem;">'
        '<table style="min-inline-size: 52rem;">'
        '<caption id="cap-sasr-val">표 12.1 · SASR 여섯 실행의 검증 단어 오류율 (낮을수록 좋음)'
        '<span class="cap-sub">평가셋(eval-hard) 점수가 아닙니다. dev-clean 화자로 만든 40초 회의 12개(2~6명)에서, 정답 화자마다 그 화자의 행이 쓴 글을 정답과 비교한 단어 오류율입니다. '
        '‘흐트린 활동’은 정답 활동의 경계를 옮기고 일부를 지우거나 다른 화자와 바꾼 것으로, <code>meeting_b</code>의 실제 출력이 아닙니다. '
        '값은 6,000걸음의 검증이고, 마지막 칸은 체크포인트를 고른 걸음과 그때의 기준값(흐트린 활동, M = 1~4 평균)입니다. 학습 파라미터에는 분리기 538,906개가 들어 있습니다. 시드 하나, 회의 12개라 몇 %p 차이는 우연일 수 있습니다.</span></caption>'
        '<thead><tr><th scope="col">백본 · 방식</th><th scope="col">학습 파라미터</th><th scope="col">L4 학습 시간(h)</th>'
        '<th scope="col">흐트린 활동 M = 1 / 2 / 3 / 4</th><th scope="col">정답 활동 M = 4</th><th scope="col">M = 4 겹침 있는 회의 / 없는 회의</th><th scope="col">고른 걸음 · 기준값</th></tr></thead>'
        f'<tbody>{rows}</tbody></table></div>'
        '<ul>'
        '<li><strong>마이크가 늘면 오류가 줄어듭니다.</strong> M = 1에서 4로 가며 Cohere nano · full은 0.252 → 0.187, Parakeet · full은 0.253 → 0.201, Moonshine · full은 0.432 → 0.325입니다.</li>'
        '<li><strong>녹음 전체를 넘기는 full이 turn보다 낮거나 같습니다.</strong> 고른 체크포인트의 기준값으로 Cohere nano 0.205 대 0.241, Parakeet 0.221 대 0.240, Moonshine 0.364 대 0.367입니다.</li>'
        '<li><strong>겹친 말이 남은 문제입니다.</strong> M = 4에서 겹침이 없는 회의는 0.05~0.22, 겹침이 있는 회의는 0.29~0.44입니다.</li>'
        '<li><strong>화자 구분이 조금 틀려도 크게 흔들리지 않습니다.</strong> M = 4에서 정답 활동과 흐트린 활동의 차이는 1~4%p입니다.</li>'
        '<li><strong>Moonshine-base가 가장 약합니다.</strong> 학습 전 확인에서 원래 모델도 같은 문장을 두 번 적었습니다.</li>'
        '</ul>')



def embed_into_index():
    index = HERE / 'index.html'
    text = index.read_text(encoding='utf-8')
    a, b = '<!-- SASR:fig -->', '<!-- /SASR:fig -->'
    doc = page(embed=True).replace('&', '&amp;').replace('"', '&quot;')
    block = a + '\n' + EMBED_HEAD + f'<iframe title="SASR 구조 그림" style="width:100%;height:900px;border:0;display:block" srcdoc="{doc}"></iframe>' + embed_tail() + '</div>\n' + b
    if a in text:
        text = text[:text.index(a)] + block + text[text.index(b) + len(b):]
    else:
        anchor = '<!-- /ARCH:a100 -->'
        assert text.count(anchor) == 1
        text = text.replace(anchor, anchor + '\n' + block)
    index.write_text(text, encoding='utf-8')
    print('embedded into', index)


if __name__ == '__main__':
    import sys
    if '--index' in sys.argv:
        embed_into_index()
    (HERE / 'sasr-architecture.html').write_text(page(), encoding='utf-8')
    print('wrote', HERE / 'sasr-architecture.html')
