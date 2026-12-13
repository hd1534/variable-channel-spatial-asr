#!/usr/bin/env python3
"""Draw the explanatory figures of the web page (inline SVG) and put them into the pages.

    python3 tools_make_figures.py docs/index.html ../submission/Team_황재현_202126887.html

Every figure sits between ``<!-- fig:NAME -->`` and ``<!-- /fig:NAME -->`` (CSS and script between
``/* fig-css */`` and ``<!-- fig-js -->`` markers), so running the script again replaces them.  The leaderboard
chart reads its numbers from ``CHART`` below, which copies table 9.1 of the page; nothing here is measured.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

SPK = [f"var(--spk-{k})" for k in range(6)]
LETTERS = "ABCDEF"

CSS = """
.vf { inline-size: 100%; block-size: auto; display: block; }
.vf text { font-family: var(--font-sans); fill: var(--body); font-size: 13px; }
.vf .mut { fill: var(--muted); font-size: 12px; }
.vf .ttl { fill: var(--ink); font-weight: 600; font-size: 14px; }
.vf .on-color { fill: #fff; font-size: 10px; font-weight: 700; }
.vf .ln { stroke: var(--line); fill: none; }
.vf .ln2 { stroke: var(--muted); fill: none; }
.vf .ink-stroke { stroke: var(--ink); fill: none; }
.vf .box { fill: var(--subtle); stroke: var(--line); }
.vf .surf { fill: var(--surface); stroke: var(--line); }
.vf .acc-box { fill: var(--accent-soft); stroke: var(--accent); }
.vf .acc-text { fill: var(--accent); font-weight: 600; }
.vf .mic-on { fill: #d9443a; }
.vf .mic-halo { stroke: #d9443a; stroke-width: 1.5; }
.vf .mic-order { fill: #d9443a; font-size: 11px; font-weight: 700; }
.vf .mic-off { fill: var(--surface); stroke: var(--faint); stroke-dasharray: 2 2; }
.vf .table { fill: var(--subtle); stroke: var(--line); }
.vf .device { fill: var(--surface); stroke: var(--rule-strong); }
.fig-new { margin-block: 1rem 1.25rem; }
.rel-list { list-style: none; padding: 0; display: grid; gap: .9rem; }
.rel-list > li { display: grid; grid-template-columns: minmax(0, 1fr) 15.5rem; gap: 1.1rem; align-items: center; }
.rel-gmr { margin: .3rem 0 0; padding-inline-start: 1.1rem; }
.rel-gmr b { color: var(--ink); }
.rel-list summary { cursor: pointer; }
.rel-list .rel-who { color: var(--muted); font-size: .88em; }
.rel-list .rel-one { display: block; margin-block-start: .2rem; padding-inline-start: 1.05rem; }
.rel-list details[open] .rel-gmr { margin-block-start: .5rem; }
.rel-list .rel-pic { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; }
@media (max-width: 720px) { .rel-list > li { grid-template-columns: 1fr; } }
.scene-fig .scene-stage { transition: opacity .35s ease; }
.scene-fig .scene-stage.fading { opacity: 0; }
.scene-bar { display: flex; align-items: center; justify-content: center; gap: .5rem; margin-block-start: .5rem; flex-wrap: wrap; }
.scene-bar button { font: inherit; font-size: .8rem; color: var(--body); background: var(--surface); border: 1px solid var(--line);
  border-radius: 6px; padding: .2rem .6rem; cursor: pointer; }
.scene-bar .mut { font-size: .8rem; color: var(--muted); }
.scene-bar button:hover { border-color: var(--muted); }
#mir-b2[aria-pressed="true"], #mir-b3[aria-pressed="true"], .drop-m[aria-pressed="true"], .df-pos[aria-pressed="true"], .df-snr[aria-pressed="true"] { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }
.scene-dots { display: flex; gap: .35rem; }
.scene-dots button { inline-size: .75rem; block-size: .75rem; padding: 0; border-radius: 50%; }
.scene-dots button[aria-current="true"] { background: var(--accent); border-color: var(--accent); }
.set-cards { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: .6rem; }
.set-cards figure { margin: 0; text-align: center; }
.set-cards figcaption { font-size: .78rem; color: var(--muted); line-height: 1.4; margin-block-start: .25rem; }
.set-cards figcaption strong { color: var(--ink); font-family: var(--font-mono); font-weight: 600; }
@media (max-width: 720px) { .set-cards { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@media (max-width: 420px) { .set-cards { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
"""


def person(x: float, y: float, color: str, label: str = "", scale: float = 1.0, extra: str = "") -> str:
    """Head and shoulders, centred on the shoulders' top at ``(x, y)``."""
    s = scale
    body = (f"M{x - 13 * s:.1f} {y + 12 * s:.1f} C{x - 13 * s:.1f} {y + 1 * s:.1f} {x - 8 * s:.1f} {y - 1 * s:.1f} {x:.1f} {y - 1 * s:.1f} "
            f"C{x + 8 * s:.1f} {y - 1 * s:.1f} {x + 13 * s:.1f} {y + 1 * s:.1f} {x + 13 * s:.1f} {y + 12 * s:.1f} Z")
    out = (f'<g {extra}><circle cx="{x:.1f}" cy="{y - 9 * s:.1f}" r="{7 * s:.1f}" style="fill:{color}"/>'
           f'<path d="{body}" style="fill:{color}"/>')
    if label:
        out += f'<text class="on-color" x="{x:.1f}" y="{y + 8.5 * s:.1f}" text-anchor="middle" style="font-size:{10 * s:.0f}px">{label}</text>'
    return out + "</g>"


def arrow_defs(i: str) -> str:
    return (f'<defs><marker id="ah-{i}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
            f'<path d="M2 1L8 5L2 9" fill="none" stroke="var(--muted)" stroke-width="1.5" stroke-linecap="round"/></marker></defs>')


def arrow(x1, y1, x2, y2, i) -> str:  # noqa: ANN001
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="ln2" stroke-width="1.2" marker-end="url(#ah-{i})"/>'


def wave(x0: float, y: float, w: float, h: float, seed: int, bursts) -> str:  # noqa: ANN001
    """A speech-like waveform: loud inside ``bursts`` ((start, end) fractions), quiet elsewhere."""
    r = random.Random(seed)
    pts = []
    n = 90
    for k in range(n + 1):
        f = k / n
        amp = 0.12
        for a, b in bursts:
            if a <= f <= b:
                amp = 0.35 + 0.65 * math.sin(math.pi * (f - a) / (b - a))
        pts.append(f"{x0 + f * w:.1f},{y + (r.random() * 2 - 1) * amp * h / 2:.1f}")
    return f'<polyline points="{" ".join(pts)}" fill="none" stroke="currentColor" stroke-width="1"/>'


# ---------------------------------------------------------------- 1. scenario carousel (소개)
SCENES = [
    {"caption": "마이크 4개 · 3명. 켜진 마이크 사이의 도달 시간차로 말하는 사람의 방향을 알 수 있습니다.",
     "mics": [[-14, -9], [13, -11], [16, 10], [-10, 12]], "on": [1, 1, 1, 1],
     "people": [90, -25, -150],
     "turns": [[0, 0.2, 2.4, "예산부터 시작할까요?"], [1, 2.6, 4.6, "네, 첫 항목은 출장비예요."],
               [2, 4.8, 6.4, "그건 줄일 수 있을 것 같아요."], [0, 6.6, 7.8, "동의해요."]]},
    {"caption": "마이크 2개 · 5명 · 겹쳐 말하기. 마이크가 둘이면 앞뒤가 뒤집힐 수 있고, 두 사람이 동시에 말하는 구간도 나눠야 합니다.",
     "mics": [[-15, 0], [15, 2], [0, -12], [0, 12]], "on": [1, 1, 0, 0],
     "people": [110, 40, -30, -100, 175],
     "turns": [[0, 0.2, 1.8, "일정부터 볼게요."], [1, 1.5, 3.2, "잠깐, 그 전에…"], [3, 3.4, 4.8, "마감은 금요일이에요."],
               [2, 4.6, 6.0, "그건 너무 빨라요."], [4, 6.2, 7.8, "미룰 수 있어요."]]},
    {"caption": "마이크 1개 · 4명. 방향 단서가 없어 목소리만으로 사람을 가려야 합니다. 같은 모델이 그대로 답합니다.",
     "mics": [[-12, -10], [14, -8], [12, 12], [-13, 9]], "on": [1, 0, 0, 0],
     "people": [60, -40, -130, 160],
     "turns": [[0, 0.2, 2.0, "다들 잘 들리세요?"], [2, 2.2, 3.8, "네, 잘 들려요."], [1, 4.0, 5.8, "그럼 시작하죠."],
               [3, 6.0, 7.8, "질문 하나 있어요."]]},
    {"caption": "마이크 3개 · 6명. 인원은 알려 주지 않으므로 몇 명인지도 모델이 스스로 찾습니다.",
     "mics": [[-16, -6], [10, -13], [14, 12], [-6, 14]], "on": [1, 1, 1, 0],
     "people": [100, 45, -10, -70, -135, 165],
     "turns": [[0, 0.2, 1.4, "자, 짧게 돌아가죠."], [1, 1.5, 2.6, "설계는 끝났어요."], [2, 2.7, 3.8, "테스트는 통과해요."],
               [3, 3.9, 5.0, "문서가 남았어요."], [4, 5.1, 6.4, "문서는 제가 할게요."], [5, 6.5, 7.8, "모두 고마워요."]]},
    {"caption": "마이크 4개 · 4명 · 동시 발화. 두 사람이 함께 말하면 두 파동이 마이크마다 다른 순서로 섞여 닿습니다. 모델은 겹친 구간에서 두 사람을 모두 찾아야 합니다(평가는 동시에 두 명까지).",
     "mics": [[-14, -11], [15, -9], [13, 12], [-12, 10]], "on": [1, 1, 1, 1],
     "people": [150, 30, -45, -135],
     "turns": [[0, 0.2, 3.0, "자, 숫자부터 공유할게요."], [1, 1.0, 3.6, "죄송한데 하나 덧붙여도 될까요?"],
               [2, 3.8, 6.4, "예산은 정해져 있어요."], [3, 4.6, 7.8, "그래도 시간이 더 필요해요."], [0, 6.8, 7.8, "투표로 정하죠."]]},
]
SCENE_SEC = 8.0


def scenario() -> str:
    data = json.dumps({"scenes": SCENES, "sec": SCENE_SEC, "colors": SPK, "letters": LETTERS}, ensure_ascii=False)
    return f"""<figure class="fig-box fig-new scene-fig" id="scene-fig" aria-roledescription="carousel" aria-label="회의 시나리오">
          <svg class="vf" viewBox="0 0 680 330" role="img" aria-labelledby="scene-title scene-desc">
            <title id="scene-title">회의 시나리오</title>
            <desc id="scene-desc">탁자 가운데 마이크가 달린 기기가 있고 주위에 여러 사람이 앉아 회의합니다. 모델은 녹음에서 누가 언제 말했는지를 냅니다. 학습한 모델은 방향도 내고, 확장으로 무엇을 말했는지도 적습니다.</desc>
            {arrow_defs("sc")}
            <text class="ttl" x="20" y="24">입력: 탁자 위 기기의 마이크 1~4개</text>
            <text class="ttl" x="372" y="24">출력: 누가 · 언제 <tspan class="mut" style="font-weight:400">+ 어디서(순위 밖) · 무엇을(확장)</tspan></text>
            <line x1="342" y1="165" x2="362" y2="165" class="ln2" stroke-width="1.2" marker-end="url(#ah-sc)"/>
            <g class="scene-stage" id="scene-stage"></g>
          </svg>
          <div class="scene-bar">
            <button type="button" id="scene-prev" aria-label="이전 장면">‹ 이전</button>
            <div class="scene-dots" id="scene-dots" role="group" aria-label="장면 선택"></div>
            <button type="button" id="scene-next" aria-label="다음 장면">다음 ›</button>
            <button type="button" id="scene-pause" aria-pressed="false">일시정지</button>
          </div>
          <figcaption id="scene-caption" aria-live="polite"></figcaption>
          <script type="application/json" id="scene-data">{data}</script>
        </figure>"""


SCENE_JS = r"""
(function () {
  var fig = document.getElementById('scene-fig');
  if (!fig) return;
  var D = JSON.parse(document.getElementById('scene-data').textContent);
  var NS = 'http://www.w3.org/2000/svg';
  var stage = document.getElementById('scene-stage');
  var dots = document.getElementById('scene-dots');
  var cap = document.getElementById('scene-caption');
  var pauseBtn = document.getElementById('scene-pause');
  var still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var cx = 175, cy = 170, RX = 132, RY = 112, T0 = 430, TW = 220, SPEED = 140, EMIT = 0.6, FLASH = 0.4, HOLD = 0.5, STILL = 1.2, switching = false;
  var idx = 0, t0 = performance.now(), paused = still, shown = null, parts = null;
  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function text(str, attrs, parent) { var e = el('text', attrs, parent); e.textContent = str; return e; }
  function person(g, x, y, color, label) {
    var p = el('g', {}, g);
    el('circle', { cx: x, cy: y - 9, r: 7, style: 'fill:' + color }, p);
    el('path', { d: 'M' + (x - 13) + ' ' + (y + 12) + ' C' + (x - 13) + ' ' + (y + 1) + ' ' + (x - 8) + ' ' + (y - 1) + ' ' + x + ' ' + (y - 1) +
      ' C' + (x + 8) + ' ' + (y - 1) + ' ' + (x + 13) + ' ' + (y + 1) + ' ' + (x + 13) + ' ' + (y + 12) + ' Z', style: 'fill:' + color }, p);
    text(label, { 'class': 'on-color', x: x, y: y + 8.5, 'text-anchor': 'middle' }, p);
    return p;
  }
  function seat(az) { var a = az * Math.PI / 180; return [cx + RX * Math.cos(a), cy - RY * Math.sin(a)]; }
  function build(i) {
    var s = D.scenes[i];
    while (stage.firstChild) stage.removeChild(stage.firstChild);
    var m = s.on.reduce(function (a, b) { return a + b; }, 0);
    el('rect', { x: 20, y: 36, width: 310, height: 284, rx: 10, 'class': 'ln', 'stroke-dasharray': '4 4' }, stage);
    el('ellipse', { cx: cx, cy: cy, rx: 92, ry: 72, 'class': 'table' }, stage);
    var ripples = el('g', {}, stage);
    var aim = el('g', {}, stage);
    el('rect', { x: cx - 24, y: cy - 19, width: 48, height: 38, rx: 9, 'class': 'device' }, stage);
    var mics = s.mics.map(function (p, k) {
      var x = cx + p[0], y = cy + p[1], on = !!s.on[k];
      var halo = [0, 1].map(function () { return el('circle', { cx: x, cy: y, r: 4, fill: 'none', 'class': 'mic-halo', opacity: 0 }, stage); });
      var dot = el('circle', { cx: x, cy: y, r: 3.6, 'class': on ? 'mic-on' : 'mic-off', opacity: on ? 0.4 : 1 }, stage);
      var lb = text('', { 'class': 'mic-order', x: cx + p[0] * 1.75, y: cy + p[1] * 1.75 + 4, 'text-anchor': 'middle', opacity: 0 }, stage);
      return { x: x, y: y, on: on, halo: halo, dot: dot, lb: lb };
    });
    text('켜진 마이크 ' + m + '개', { 'class': 'mut', x: cx, y: cy + 50, 'text-anchor': 'middle' }, stage);
    var seats = s.people.map(function (az, k) { var q = seat(az); person(stage, q[0], q[1], D.colors[k], D.letters[k]); return q; });
    var rowH = Math.min(30, 150 / s.people.length), top = 52;
    text('0초', { 'class': 'mut', x: T0, y: top - 6 }, stage);
    text(D.sec + '초', { 'class': 'mut', x: T0 + TW, y: top - 6, 'text-anchor': 'end' }, stage);
    s.people.forEach(function (az, k) {
      var y = top + k * rowH;
      text(D.letters[k], { 'class': 'ttl', x: 372, y: y + rowH / 2 + 5 }, stage);
      text(m > 1 ? (az + '°') : '방향 ?', { 'class': 'mut', x: 386, y: y + rowH / 2 + 5 }, stage);
      el('rect', { x: T0, y: y + 3, width: TW, height: rowH - 6, rx: 3, 'class': 'surf' }, stage);
    });
    s.turns.forEach(function (u) {
      el('rect', { x: T0 + TW * u[1] / D.sec, y: top + u[0] * rowH + 5, width: TW * (u[2] - u[1]) / D.sec, height: rowH - 10, rx: 2,
        style: 'fill:' + D.colors[u[0]] }, stage);
    });
    var head = el('line', { x1: T0, x2: T0, y1: top - 2, y2: top + s.people.length * rowH + 2, stroke: 'var(--ink)', 'stroke-width': 1.5 }, stage);
    var boxY = top + s.people.length * rowH + 16;
    el('rect', { x: 372, y: boxY, width: 278, height: 320 - boxY > 92 ? 92 : 320 - boxY, rx: 8, 'class': 'box' }, stage);
    text('지금 말하는 사람', { 'class': 'mut', x: 384, y: boxY + 20 }, stage);
    var lines = [42, 61, 80].map(function (dy) { return text('', { x: 384, y: boxY + dy }, stage); });
    var rs = s.people.map(function (_, k) {
      return [0, 1, 2].map(function () { return el('circle', { cx: seats[k][0], cy: seats[k][1] - 4, r: 0, fill: 'none', stroke: D.colors[k], 'stroke-width': 1.6, opacity: 0 }, ripples); });
    });
    var fronts = s.people.map(function (_, k) {
      return [0, 1, 2, 3].map(function () { return el('path', { fill: 'none', stroke: D.colors[k], 'stroke-width': 2.2, 'stroke-linecap': 'round', opacity: 0 }, ripples); });
    });
    var src = seats.map(function (q) {
      var sx = q[0], sy = q[1] - 4;
      var dist = mics.map(function (mc) { return Math.hypot(mc.x - sx, mc.y - sy); });
      var order = mics.map(function (_, j) { return j; }).filter(function (j) { return mics[j].on; })
        .sort(function (a, b) { return dist[a] - dist[b]; });
      var rank = mics.map(function (_, j) { return order.indexOf(j) + 1; });
      return { x: sx, y: sy, a: Math.atan2(cy - sy, cx - sx), dist: dist, rank: rank, reach: Math.max.apply(null, dist) + 14 };
    });
    var aims = s.people.map(function (_, k) {
      return el('line', { x1: cx, y1: cy, x2: seats[k][0], y2: seats[k][1], stroke: D.colors[k], 'stroke-width': 1.6, 'stroke-dasharray': '5 4', opacity: 0 }, aim);
    });
    cap.textContent = (i + 1) + ' / ' + D.scenes.length + ' · ' + s.caption + ' (마이크 사이 도달 시간차는 실제의 1 ms 미만보다 크게 늘려 그렸습니다.)';
    Array.prototype.forEach.call(dots.children, function (b, k) { b.setAttribute('aria-current', k === i ? 'true' : 'false'); });
    // the scene ends once the last wave has passed the device, then holds still for HOLD seconds
    var end = s.turns.reduce(function (a, u) { return Math.max(a, u[2] + src[u[0]].reach / SPEED + FLASH); }, D.sec);
    return { s: s, m: m, head: head, rs: rs, aims: aims, lines: lines, mics: mics, fronts: fronts, src: src, end: end + HOLD };
  }
  function draw(t) {
    var P = parts, s = P.s;
    var hx = T0 + TW * Math.min(t, D.sec) / D.sec;
    P.head.setAttribute('x1', hx); P.head.setAttribute('x2', hx);
    var now = s.turns.filter(function (u) { return t >= u[1] && t <= u[2]; });
    s.people.forEach(function (_, k) {
      var talking = now.some(function (u) { return u[0] === k; });
      P.aims[k].setAttribute('opacity', talking && P.m > 1 ? 0.45 : 0);
      P.rs[k].forEach(function (c, j) {
        var ph = ((t * 1.4 + j / 3) % 1);
        c.setAttribute('r', talking ? 6 + 20 * ph : 0);
        c.setAttribute('opacity', talking ? (1 - ph) * 0.8 : 0);
      });
    });
    // wavefronts: one arc every EMIT seconds while a talker speaks, travelling at SPEED px/s toward the device
    var lit = P.mics.map(function () { return {}; });  // mic -> {talker: strength}
    var used = s.people.map(function () { return 0; });
    s.turns.forEach(function (u) {
      var k = u[0], S = P.src[k];
      // a talker sends waves only while speaking; waves already sent travel on until they pass the device
      var fade = 1;
      for (var e = u[1]; e <= Math.min(t, u[2]); e += EMIT) {
        var r = (t - e) * SPEED;
        if (r < 24 || r > S.reach) continue;
        var f = P.fronts[k][used[k]++];
        if (f) {
          var w = 0.26, near = r / S.reach;
          f.setAttribute('d', 'M' + (S.x + r * Math.cos(S.a - w)) + ' ' + (S.y + r * Math.sin(S.a - w)) + 'A' + r + ' ' + r + ' 0 0 1 ' +
            (S.x + r * Math.cos(S.a + w)) + ' ' + (S.y + r * Math.sin(S.a + w)));
          f.setAttribute('opacity', (0.95 - 0.8 * near) * fade);
          f.setAttribute('stroke-dasharray', near > 0.7 ? '3 4' : 'none');
        }
        P.mics.forEach(function (mc, j) {
          if (!mc.on) return;
          var dt = (r - S.dist[j]) / SPEED;
          if (dt >= 0 && dt < FLASH) lit[j][k] = Math.max(lit[j][k] || 0, (1 - dt / FLASH) * fade);
        });
      }
    });
    P.fronts.forEach(function (fs, k) { fs.forEach(function (f, j) { if (j >= used[k]) f.setAttribute('opacity', 0); }); });
    P.mics.forEach(function (mc, j) {
      if (!mc.on) return;
      // strongest hits first; two talkers reaching one mic together show two rings in their own colors
      var hits = Object.keys(lit[j]).map(Number).sort(function (a, b) { return lit[j][b] - lit[j][a]; });
      var top = hits.length ? hits[0] : -1, k = top >= 0 ? lit[j][top] : 0;
      mc.dot.setAttribute('opacity', 0.4 + 0.6 * k);
      mc.dot.style.fill = top >= 0 ? D.colors[top] : '';
      mc.halo.forEach(function (h, n) {
        var w = hits[n], kk = w === undefined ? 0 : lit[j][w];
        h.setAttribute('r', 4 + n * 3 + 7 * (1 - kk));
        h.setAttribute('opacity', kk * 0.9);
        if (w !== undefined) h.style.stroke = D.colors[w];
      });
      mc.lb.textContent = top >= 0 && P.m > 1 ? hits.map(function (w) { return P.src[w].rank[j]; }).join('·') : '';
      mc.lb.style.fill = top >= 0 ? D.colors[top] : '';
      mc.lb.setAttribute('opacity', k > 0 ? Math.min(1, k * 2.5) : 0);
    });
    if (now.length) {
      // one line per talker (two when they overlap), then the direction line
      var out = now.map(function (u) { return [D.letters[u[0]] + ': "' + u[3] + '"', '']; });
      out.push([P.m > 1 ? '방향 ' + now.map(function (u) { return s.people[u[0]] + '°'; }).join(', ') + (now.length > 1 ? ' · 겹침' : '') : '방향 단서 없음 · 목소리로 구분', 'mut']);
      P.lines.forEach(function (l, n) { l.textContent = out[n] ? out[n][0] : ''; l.setAttribute('class', out[n] ? out[n][1] : ''); });
    } else { P.lines.forEach(function (l, n) { l.textContent = n ? '' : '…'; l.setAttribute('class', ''); }); }
  }
  function go(i, user) {
    idx = (i + D.scenes.length) % D.scenes.length;
    stage.classList.add('fading');
    switching = true;
    setTimeout(function () { switching = false; parts = build(idx); t0 = performance.now(); draw(still ? STILL : 0); stage.classList.remove('fading'); }, user ? 120 : 300);
  }
  D.scenes.forEach(function (_, k) {
    var b = document.createElement('button');
    b.type = 'button'; b.setAttribute('aria-label', '장면 ' + (k + 1));
    b.addEventListener('click', function () { go(k, true); });
    dots.appendChild(b);
  });
  document.getElementById('scene-prev').addEventListener('click', function () { go(idx - 1, true); });
  document.getElementById('scene-next').addEventListener('click', function () { go(idx + 1, true); });
  function label() { pauseBtn.textContent = paused ? '재생' : '일시정지'; pauseBtn.setAttribute('aria-pressed', paused ? 'true' : 'false'); }
  pauseBtn.addEventListener('click', function () {
    paused = !paused;
    label();
  });
  label();
  parts = build(0); draw(still ? STILL : 0);
  var last = performance.now();
  function tick(now) {
    if (paused || document.hidden || switching) t0 += now - last;  // the clock stands still while paused or hidden
    last = now;
    if (!paused && parts && !document.hidden) {
      var t = (now - t0) / 1000;
      if (t > parts.end) { if (!switching) go(idx + 1, false); }
      else { shown = t; draw(shown); }
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})();
"""

# ---------------------------------------------------------------- 2. input -> output (과제 정의 1.1)


TIO_SCENES = [
    {"mask": "1111", "caption": "마이크 4개 · 3명. 켜진 네 채널에는 같은 소리가 말하는 사람의 방향에 따라 조금씩 늦게 닿습니다.",
     "talkers": [(90, [(0.03, 0.28), (0.62, 0.80)], '"Shall we start?"'), (-25, [(0.32, 0.56)], '"Yes, the first item..."'),
                 (-150, [(0.84, 0.98)], '"Agreed."')]},
    {"mask": "1010", "caption": "마이크 2개 · 4명 · 겹침. 꺼진 채널은 0으로 들어오고, 그 채널이 낀 마이크 쌍은 어텐션에서 읽히지 않습니다.",
     "talkers": [(110, [(0.02, 0.30)], '"Let\'s look at the plan."'), (40, [(0.22, 0.48)], '"Wait, one thing..."'),
                 (-30, [(0.55, 0.76)], '"The deadline is Friday."'), (-100, [(0.70, 0.97)], '"Too early."')]},
    {"mask": "0111", "caption": "마이크 3개 · 2명. 어느 마이크가 꺼지든 같은 가중치로 답합니다.",
     "talkers": [(150, [(0.05, 0.40), (0.70, 0.95)], '"Can everyone hear me?"'), (-60, [(0.45, 0.66)], '"Yes, clearly."')]},
    {"mask": "1000", "caption": "마이크 1개 · 3명. 마이크 쌍이 없어 위치 단서가 없고(쌍 어텐션 대신 학습 벡터 하나), 목소리로만 사람을 가립니다.",
     "talkers": [(60, [(0.03, 0.30)], '"Okay, let\'s begin."'), (-40, [(0.35, 0.62)], '"I have a question."'),
                 (-140, [(0.68, 0.96)], '"Go ahead."')]},
]
MIC_XY = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
PAIRS = [(i, j) for i in range(4) for j in range(4) if i != j]


def _carrier(x: float, k: int) -> float:
    return math.sin(x * (0.9 + 0.23 * k) + k) * 0.6 + math.sin(x * (2.1 + 0.31 * k) + 2 * k) * 0.4


def channel_wave(x0: float, y: float, w: float, h: float, talkers, c: int, seed: int) -> str:  # noqa: ANN001
    """One channel: every talker's own signal, shifted by that talker's (exaggerated) delay at mic ``c``, plus a little noise."""
    r = random.Random(seed)
    pts = []
    n = 170
    for s in range(n + 1):
        px = s * w / n
        v = 0.0
        for k, (az, segs, _) in enumerate(talkers):
            a = math.radians(az)
            shift = -3.0 * (MIC_XY[c][0] * math.cos(a) - MIC_XY[c][1] * math.sin(a))  # px, far larger than real
            q = px - shift
            for a0, b0 in segs:
                if a0 * w <= q <= b0 * w:
                    f = (q - a0 * w) / ((b0 - a0) * w)
                    env = math.sin(math.pi * f) ** 0.6 * (0.65 + 0.35 * math.sin(q * 0.16 + k * 1.7))
                    v += env * _carrier(q, k)
        v += (r.random() * 2 - 1) * 0.07
        pts.append(f"{x0 + px:.1f},{y - max(-1.0, min(1.0, v)) * h / 2:.1f}")
    return f'<polyline points="{" ".join(pts)}" fill="none" stroke="currentColor" stroke-width="1"/>'


def tio_scene(i: int, sc: dict) -> str:
    on = [ch == "1" for ch in sc["mask"]]
    talkers = sc["talkers"]
    m = sum(on)
    g = []
    # input
    g.append(f'<text class="mut" x="20" y="46">60초 · 16 kHz · 마스크 {sc["mask"]}</text>')
    for c in range(4):
        y = 80 + c * 36
        g.append(f'<text class="mut" x="20" y="{y + 4}">ch{c}</text>')
        if on[c]:
            g.append(f'<g style="color: var(--body)">{channel_wave(52, y, 130, 26, talkers, c, 31 * i + c)}</g>')
        else:
            g.append(f'<line x1="52" y1="{y}" x2="168" y2="{y}" stroke="var(--faint)" stroke-dasharray="3 3"/><text class="mut" x="172" y="{y + 4}">꺼짐</text>')
    # centre, left to right: position and voice -> added per token -> time attention -> one output row per talker
    pos_style = "stroke: var(--accent)" if m > 1 else "stroke: var(--faint); stroke-dasharray: 3 3"
    g.append(f'<rect x="240" y="80" width="96" height="34" rx="6" class="surf" style="{pos_style}"/>')
    g.append(f'<text class="ttl" x="288" y="102" text-anchor="middle"{"" if m > 1 else " style=\"fill: var(--faint)\""}>위치 정보</text>')
    g.append(f'<text class="mut" x="288" y="130" text-anchor="middle">{"PHAT·SRP → 쌍 어텐션" if m > 1 else "쌍 없음 → 학습 벡터"}</text>')
    g.append('<rect x="240" y="168" width="96" height="34" rx="6" class="surf" style="stroke: var(--rule-strong)"/>')
    g.append('<text class="ttl" x="288" y="190" text-anchor="middle">목소리</text>')
    g.append('<text class="mut" x="288" y="218" text-anchor="middle">ECAPA ❄ · log-mel</text>')
    g.append('<circle cx="360" cy="141" r="10" class="surf" style="stroke: var(--rule-strong)"/><text class="ttl" x="360" y="146" text-anchor="middle">+</text>')
    g.append('<path d="M338 97 Q360 97 360 129" class="ln2" stroke-width="1.2" marker-end="url(#ah-tio)"/>')
    g.append('<path d="M338 185 Q360 185 360 153" class="ln2" stroke-width="1.2" marker-end="url(#ah-tio)"/>')
    n_tok, cs, mx, my = 12, 7, 396, 96  # time tokens, cell size, matrix corner
    owners = []
    for t in range(n_tok):
        f = (t + 0.5) / n_tok
        owners.append([k for k, (_, segs, _) in enumerate(talkers) if any(a <= f <= b for a, b in segs)])

    def strip(x, y, t, horizontal):  # one token, coloured by who speaks in it
        own = owners[t]
        if not own:
            return f'<rect x="{x}" y="{y}" width="{cs - 1}" height="{cs - 1}" rx="1" class="surf"/>'
        w = (cs - 1) / len(own)
        return "".join(f'<rect x="{x + (n * w if horizontal else 0):.1f}" y="{y + (0 if horizontal else n * w):.1f}" '
                       f'width="{w if horizontal else cs - 1:.1f}" height="{cs - 1 if horizontal else w:.1f}" style="fill:{SPK[k]}" opacity="0.7"/>'
                       for n, k in enumerate(own))

    for t in range(n_tok):
        g.append(strip(mx + t * cs, my - cs - 3, t, True))   # keys along the top
        g.append(strip(mx - cs - 3, my + t * cs, t, False))  # queries down the left
    for r_ in range(n_tok):
        for c_ in range(n_tok):
            # a concept sketch, not measured weights: nearby instants matter most, the same talker a little more
            common = set(owners[r_]) & set(owners[c_])
            near = math.exp(-abs(r_ - c_) / 2.0)
            if common:
                fill, op = SPK[min(common)], 0.25 + 0.55 * near + 0.15
            elif owners[r_] and owners[c_]:
                fill, op = "var(--muted)", 0.08 + 0.5 * near
            else:
                fill, op = "var(--muted)", 0.04 + 0.35 * near
            op = round(min(op, 0.95), 2)
            g.append(f'<rect x="{mx + c_ * cs}" y="{my + r_ * cs}" width="{cs - 0.8}" height="{cs - 0.8}" style="fill:{fill}" opacity="{op}"/>')
    g.append(f'<rect x="{mx - 0.6}" y="{my - 0.6}" width="{n_tok * cs + 0.4}" height="{n_tok * cs + 0.4}" class="ln"/>')
    for t in range(n_tok):
        if owners[t]:
            g.append(f'<rect class="tio-row" data-t="{t}" x="{mx - cs - 4.5}" y="{my + t * cs - 1}" width="{n_tok * cs + cs + 5}" height="{cs + 1.2}" rx="1.5" fill="none" style="stroke: var(--ink)" stroke-width="1.2" opacity="0"/>')
    g.append(f'<path d="M371 141 L{mx - cs - 6} 141" class="ln2" stroke-width="1.2" marker-end="url(#ah-tio)"/>')
    g.append(f'<text class="mut" x="{mx + n_tok * cs / 2}" y="{my + n_tok * cs + 18}" text-anchor="middle">시간 어텐션 (개념도)</text>')
    g.append(f'<text class="mut" x="{mx + n_tok * cs / 2}" y="{my + n_tok * cs + 33}" text-anchor="middle">0.125초 토큰끼리</text>')
    # talker queries read the mixed tokens (cross-attention); each used one becomes one output row
    rowH = 50 if len(talkers) <= 3 else 44
    ex, qx = mx + n_tok * cs + 3, 520
    g.append(f'<path d="M{ex} {my + n_tok * cs / 2} L{qx - 10} {my + n_tok * cs / 2}" class="ln2" stroke-width="1.2" marker-end="url(#ah-tio)"/>')
    for q in range(8):
        qy = my + 3 + q * 11.5
        if q < len(talkers):
            oy = 62 + q * rowH + 8
            g.append(f'<path d="M{qx + 5} {qy} C548 {qy} 540 {oy} 556 {oy}" fill="none" style="stroke:{SPK[q]}" stroke-width="1.3" stroke-dasharray="3 3"/>')
            g.append(f'<circle cx="{qx}" cy="{qy}" r="4.5" style="fill:{SPK[q]}"/>')
        else:
            g.append(f'<circle cx="{qx}" cy="{qy}" r="4.5" class="surf" style="stroke: var(--rule-strong)"/>')
    g.append(f'<text class="mut" x="{qx}" y="{my + n_tok * cs + 18}" text-anchor="middle">질의</text>')
    g.append(f'<text class="mut" x="{qx}" y="{my + n_tok * cs + 33}" text-anchor="middle">8개</text>')
    # every microphone that is on feeds the position side; the first one alone feeds the voice side
    ref = on.index(True)
    for c in range(4):
        if on[c]:
            y = 80 + c * 36
            g.append(f'<path d="M186 {y} C214 {y} 214 97 238 97" fill="none" style="stroke: var(--accent)" stroke-width="1.1" opacity="0.7"/>')
            if c == ref:
                g.append(f'<path d="M186 {y} C220 {y} 210 185 238 185" fill="none" style="stroke: var(--rule-strong)" stroke-width="1.3"/>')
    # output
    for k, (az, segs, said) in enumerate(talkers):
        y = 62 + k * rowH
        g.append(f'<text class="ttl" x="560" y="{y + 12}">{LETTERS[k]}</text><rect x="576" y="{y}" width="172" height="16" rx="3" class="surf"/>')
        g.extend(f'<rect x="{576 + 172 * a:.1f}" y="{y + 2}" width="{172 * (b - a):.1f}" height="12" rx="2" style="fill:{SPK[k]}"/>' for a, b in segs)
        where = f"방위 {az}°" if m > 1 else "방위 ?"
        g.append(f'<text class="mut" x="576" y="{y + 32}">{where} · {html_escape(said)}</text>')
    hidden = '' if i == 0 else ' style="display:none"'
    return f'<g class="tio-scene" data-caption="{html_escape(sc["caption"])}"{hidden}>{"".join(g)}</g>'


def html_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def task_io() -> str:
    scenes = "".join(tio_scene(i, sc) for i, sc in enumerate(TIO_SCENES))
    return f"""<figure class="fig-box fig-new scene-fig" id="tio-fig" aria-roledescription="carousel" aria-label="입력과 출력">
              <svg class="vf" viewBox="0 0 760 272" role="img" aria-labelledby="tio-t">
                <title id="tio-t">입력과 출력: 켜진 마이크의 파형과 좌표를 받아, 위치 정보와 목소리를 더해 시간 어텐션으로 섞은 뒤 화자별 구간, 방위, 전사를 냅니다</title>
                {arrow_defs("tio")}
                <text class="ttl" x="20" y="28">입력</text>
                <text class="mut" x="20" y="232">+ 마이크 좌표 (x, y) · 인원은 주지 않음</text>
                <rect x="228" y="40" width="316" height="208" rx="10" class="acc-box"/>
                <text class="acc-text" x="386" y="62" text-anchor="middle">회의 모델</text>
                <text class="mut" x="386" y="266" text-anchor="middle">가중치 하나 · 마이크 1~4개, 2~6명</text>
                <text class="ttl" x="560" y="28">출력</text>
                <text class="mut" x="560" y="46">누가 · 언제 (+ 어디서, 무엇을)</text>
                <g class="scene-stage" id="tio-stage">{scenes}</g>
              </svg>
              <div class="scene-bar">
                <button type="button" id="tio-prev" aria-label="이전 장면">‹ 이전</button>
                <div class="scene-dots" id="tio-dots" role="group" aria-label="장면 선택"></div>
                <button type="button" id="tio-next" aria-label="다음 장면">다음 ›</button>
                <button type="button" id="tio-pause" aria-pressed="false">일시정지</button>
              </div>
              <figcaption><span id="tio-caption" aria-live="polite"></span> 마이크 쌍의 시간차로 위치를, 기준 마이크로 목소리를 뽑아 합치고, 화자 질의 8개 가운데 쓰인 것만 답이 됩니다(11장). 그림은 개념도이고 채널 사이 시간차는 실제보다 크게 그렸습니다.</figcaption>
            </figure>"""


TIO_JS = r"""
(function () {
  var fig = document.getElementById('tio-fig');
  if (!fig) return;
  var stage = document.getElementById('tio-stage'), scenes = stage.querySelectorAll('.tio-scene');
  var dots = document.getElementById('tio-dots'), cap = document.getElementById('tio-caption'), btn = document.getElementById('tio-pause');
  var still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var SEC = 6, idx = 0, paused = still, t0 = performance.now(), last = t0, switching = false;
  function show(i) {
    idx = (i + scenes.length) % scenes.length;
    Array.prototype.forEach.call(scenes, function (s, k) { s.style.display = k === idx ? '' : 'none'; });
    Array.prototype.forEach.call(dots.children, function (b, k) { b.setAttribute('aria-current', k === idx ? 'true' : 'false'); });
    cap.textContent = (idx + 1) + ' / ' + scenes.length + ' · ' + scenes[idx].getAttribute('data-caption');
  }
  function go(i) {
    stage.classList.add('fading'); switching = true;
    setTimeout(function () { show(i); t0 = performance.now(); switching = false; stage.classList.remove('fading'); }, 250);
  }
  Array.prototype.forEach.call(scenes, function (_, k) {
    var b = document.createElement('button');
    b.type = 'button'; b.setAttribute('aria-label', '장면 ' + (k + 1));
    b.addEventListener('click', function () { go(k); });
    dots.appendChild(b);
  });
  document.getElementById('tio-prev').addEventListener('click', function () { go(idx - 1); });
  document.getElementById('tio-next').addEventListener('click', function () { go(idx + 1); });
  function label() { btn.textContent = paused ? '재생' : '일시정지'; btn.setAttribute('aria-pressed', paused ? 'true' : 'false'); }
  btn.addEventListener('click', function () { paused = !paused; label(); });
  label(); show(0);
  function tick(now) {
    if (paused || document.hidden || switching) t0 += now - last;  // the clock stands still while paused or hidden
    last = now;
    if (!paused && !document.hidden) {
      var t = (now - t0) / 1000;
      if (t > SEC && !switching) go(idx + 1);
      // one row (a token reading all the others) is outlined at a time
      var rows = scenes[idx].querySelectorAll('.tio-row');
      var cur = rows.length ? Math.floor(t / 0.6) % rows.length : -1;
      Array.prototype.forEach.call(rows, function (r, k) { r.setAttribute('opacity', k === cur ? 1 : 0); });
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})();
"""


# ---------------------------------------------------------------- 3. scoring (1.3)
TRUTH = [0, 0, 0, 0, -1, 1, 1, 1, 1, 1, 2, 2, 2, -1, 0, 0]
PRED = [0, 0, 0, 1, -1, 1, 1, 1, 2, 1, 2, 2, 2, 2, 0, 0]
OVER = {9: 0}  # window 9: talker 1 and talker 0 at once (truth labels one; DER counts both)


def scoring() -> str:
    cells = []
    x0, w = 120, 30
    for i, (t, p) in enumerate(zip(TRUTH, PRED)):
        x = x0 + i * w
        if t >= 0:
            cells.append(f'<rect x="{x + 1}" y="52" width="{w - 2}" height="24" rx="2" style="fill:{SPK[t]}"/>')
        else:
            cells.append(f'<rect x="{x + 1}" y="52" width="{w - 2}" height="24" rx="2" class="surf"/>')
        if i in OVER:
            cells.append(f'<rect x="{x + 1}" y="64" width="{w - 2}" height="12" rx="2" style="fill:{SPK[OVER[i]]}"/>')
        if p >= 0:
            cells.append(f'<rect x="{x + 1}" y="96" width="{w - 2}" height="24" rx="2" style="fill:{SPK[p]}"/>')
        else:
            cells.append(f'<rect x="{x + 1}" y="96" width="{w - 2}" height="24" rx="2" class="surf"/>')
        if t >= 0:
            ok = t == p
            cells.append(f'<text x="{x + w / 2}" y="142" text-anchor="middle" class="{"mut" if ok else "ttl"}">{"○" if ok else "×"}</text>')
    labelled = sum(t >= 0 for t in TRUTH)
    right = sum(t >= 0 and t == p for t, p in zip(TRUTH, PRED))
    return f"""<figure class="fig-box fig-new">
              <svg class="vf" viewBox="0 0 680 200" role="img" aria-labelledby="sco-t">
                <title id="sco-t">0.25초 창마다 정답 화자와 모델이 고른 화자를 비교합니다</title>
                <text class="mut" x="120" y="40">0.25초 창 16개 (4초)</text>
                <text class="ttl" x="24" y="69">정답</text>
                <text class="ttl" x="24" y="113">모델</text>
                <text class="mut" x="24" y="146">맞음</text>
                {"".join(cells)}
                <text x="24" y="182">Spk Acc = 맞은 창 {right} / 정답 화자가 있는 창 {labelled} = {right / labelled:.3f}</text>
              </svg>
              <figcaption>모델의 화자 번호는 정답과 일대일로 가장 잘 맞도록 짝지은 뒤 비교합니다(색이 같으면 같은 사람). 열 번째 창처럼 두 사람이 함께 말하면 <code>Spk Acc</code>는 한 사람만 보지만, <code>DER</code>는 두 사람을 모두 셉니다. 아무도 말하지 않는 창은 <code>Spk Acc</code>에서는 세지 않고, <code>DER</code>에서는 모델이 화자를 내면 오류로 셉니다. 그림의 숫자는 설명용 예시입니다.</figcaption>
            </figure>"""


# ---------------------------------------------------------------- 4. mirror (3.2)


def mirror() -> str:
    """Two microphones, two talkers mirrored across their axis; the arrival times only differ once a third one is on."""
    cx, cy = 190, 112
    R = 85
    mics = [(-22, 0), (22, 0), (0, 15)]  # (x, y up) in px around the centre; m2 sits a little off the axis
    talk = [(55, "A", SPK[0]), (-55, "B", SPK[1])]
    states = []
    for m in (2, 3):
        g = []
        g.append(f'<circle cx="{cx}" cy="{cy - 15}" r="5" class="{"mic-on" if m == 3 else "mic-off"}"/>')
        g.append(f'<text class="mut" x="{cx - 9}" y="{cy - 19}" text-anchor="end">m2{"" if m == 3 else " (꺼짐)"}</text>')
        # arrival-time panel: one row per microphone, a dot where the wave lands (earlier to the left)
        x0, x1 = 448, 648
        mid = (x0 + x1) / 2
        for n, (az, lab, col) in enumerate(talk):
            u = (math.cos(math.radians(az)), math.sin(math.radians(az)))
            y0 = 66 + n * 66
            g.append(f'<text class="ttl" x="412" y="{y0 + 22}" style="fill:{col}">{lab}</text>')
            for k, (mx, my) in enumerate(mics):
                y = y0 + k * 18
                g.append(f'<text class="mut" x="426" y="{y + 4}">m{k}</text>')
                g.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" class="ln"/>')
                if k < m:
                    t = -(mx * u[0] + my * u[1])
                    g.append(f'<circle class="mir-dot" data-who="{n}" data-mic="{k}" cx="{mid + t * 2.4:.1f}" cy="{y}" r="5" style="fill:{col}"/>')
                else:
                    g.append(f'<text class="mut" x="{mid}" y="{y + 4}" text-anchor="middle">꺼짐</text>')
        if m == 2:
            g.append('<text x="412" y="206" style="fill: var(--spk-3); font-weight: 600">m0 · m1에 A와 B가 같은 자리로 찍힘</text>'
                     '<text x="412" y="224" style="fill: var(--spk-3); font-weight: 600">→ 위치로는 둘을 가를 수 없음</text>')
        else:
            g.append('<text x="412" y="206" style="fill: var(--spk-2); font-weight: 600">m2에서 A는 먼저, B는 늦게 찍힘</text>'
                     '<text x="412" y="224" style="fill: var(--spk-2); font-weight: 600">→ 위치로 둘이 갈림</text>')
        states.append(f'<g class="mir-state" data-m="{m}"{"" if m == 2 else " style=\"display:none\""}>{"".join(g)}</g>')
    people = []
    for az, lab, col in talk:
        a = math.radians(az)
        px, py = cx + R * math.cos(a), cy - R * math.sin(a)
        people.append(f'<line x1="{cx}" y1="{cy}" x2="{px:.1f}" y2="{py + (10 if az > 0 else -10):.1f}" style="stroke:{col}" stroke-width="1.4" stroke-dasharray="5 4"/>'
                      + person(px, py, col, lab) + f'<text x="{px + 24:.1f}" y="{py + (0 if az > 0 else 6):.1f}">{"+55°" if az > 0 else "−55°"}</text>')
    return f"""<figure class="fig-box fig-new" id="mir-fig">
              <svg class="vf" viewBox="0 0 680 236" role="img" aria-labelledby="mir-t">
                <title id="mir-t">마이크 두 개를 잇는 축에 대칭인 두 자리는 두 마이크에 같은 시각 차이로 닿고, 축 밖의 세 번째 마이크에서만 달라집니다</title>
                <line x1="60" y1="{cy}" x2="330" y2="{cy}" class="ln" stroke-dasharray="4 4"/>
                <text class="mut" x="60" y="{cy - 6}">두 마이크를 잇는 축</text>
                <circle cx="{cx - 22}" cy="{cy}" r="5" class="mic-on"/><circle cx="{cx + 22}" cy="{cy}" r="5" class="mic-on"/>
                <text class="mut" x="{cx - 22}" y="{cy + 18}" text-anchor="middle">m0</text><text class="mut" x="{cx + 22}" y="{cy + 18}" text-anchor="middle">m1</text>
                {"".join(people)}
                <text class="ttl" x="412" y="30">마이크에 닿는 시각</text>
                <text class="mut" x="448" y="48">빠름</text><text class="mut" x="648" y="48" text-anchor="end">늦음</text>
                <g id="mir-stage">{"".join(states)}</g>
                <g id="mir-waves"></g>
                <script type="application/json" id="mir-data">{json.dumps({"mics": [[cx + x, cy - y] for x, y in mics], "people": [[cx + R * math.cos(math.radians(az)), cy - R * math.sin(math.radians(az))] for az, _, _ in talk], "colors": [c for _, _, c in talk]})}</script>
              </svg>
              <div class="scene-bar">
                <button type="button" id="mir-b2" aria-pressed="true">마이크 2개</button>
                <button type="button" id="mir-b3" aria-pressed="false">마이크 3개</button>
                <button type="button" id="mir-pause" aria-pressed="false">일시정지</button>
              </div>
              <figcaption>A와 B가 두 마이크의 축에 대칭으로 앉으면, m0과 m1에 닿는 시각이 둘이 똑같습니다. 축 밖의 마이크 m2가 켜져야 A는 먼저, B는 늦게 닿아 둘이 갈립니다. 시각 차이는 실제(1 ms 미만)보다 크게 늘려 그렸습니다.</figcaption>
            </figure>"""


MIR_JS = r"""
(function () {
  var fig = document.getElementById('mir-fig');
  if (!fig) return;
  var D = JSON.parse(document.getElementById('mir-data').textContent), NS = 'http://www.w3.org/2000/svg';
  var states = fig.querySelectorAll('.mir-state'), layer = document.getElementById('mir-waves');
  var b2 = document.getElementById('mir-b2'), b3 = document.getElementById('mir-b3'), btn = document.getElementById('mir-pause');
  var still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var SPEED = 70, EMIT = [0.4, 0.4], HOLD = 4.0, FLASH = 0.45, POP = 0.35;
  var cur = 2, paused = still, t0 = performance.now(), last = t0, stamped = {};
  function el(tag, attrs) { var e = document.createElementNS(NS, tag); for (var k in attrs) e.setAttribute(k, attrs[k]); layer.appendChild(e); return e; }
  var fronts = D.people.map(function (_, n) { return el('path', { fill: 'none', stroke: D.colors[n], 'stroke-width': 2, 'stroke-linecap': 'round', opacity: 0 }); });
  // one ring per talker per microphone; when both arrive together the two rings alternate dashes, so the colours mix
  var halos = D.mics.map(function (m) {
    return D.people.map(function (_, n) { return el('circle', { cx: m[0], cy: m[1], r: 5, fill: 'none', stroke: D.colors[n], 'stroke-width': 2, opacity: 0 }); });
  });
  function dist(n, k) { return Math.hypot(D.mics[k][0] - D.people[n][0], D.mics[k][1] - D.people[n][1]); }
  function dots() { return fig.querySelector('.mir-state[data-m="' + cur + '"]').querySelectorAll('.mir-dot'); }
  function show(m) {
    cur = m; t0 = performance.now();
    stamped = {};  // every round the dots land again as the waves arrive (same places as before)
    Array.prototype.forEach.call(states, function (g) { g.style.display = +g.getAttribute('data-m') === m ? '' : 'none'; });
    b2.setAttribute('aria-pressed', m === 2 ? 'true' : 'false');
    b3.setAttribute('aria-pressed', m === 3 ? 'true' : 'false');
    draw(0);
  }
  function draw(t) {
    var hit = D.mics.map(function () { return [0, 0]; });
    D.people.forEach(function (p, n) {
      var r = (t - EMIT[n]) * SPEED, reach = Math.max(dist(n, 0), dist(n, 1), dist(n, 2)) + 12;
      var f = fronts[n];
      if (r > 6 && r < reach) {
        var a = Math.atan2(D.mics[0][1] / 2 + D.mics[1][1] / 2 - p[1], (D.mics[0][0] + D.mics[1][0]) / 2 - p[0]), w = 0.5;
        f.setAttribute('d', 'M' + (p[0] + r * Math.cos(a - w)) + ' ' + (p[1] + r * Math.sin(a - w)) + 'A' + r + ' ' + r + ' 0 0 1 ' +
          (p[0] + r * Math.cos(a + w)) + ' ' + (p[1] + r * Math.sin(a + w)));
        f.setAttribute('opacity', 0.9 - 0.5 * r / reach);
      } else f.setAttribute('opacity', 0);
      for (var k = 0; k < cur; k++) {
        var dt = (r - dist(n, k)) / SPEED;
        if (dt >= 0 && !(n + ',' + k in stamped)) stamped[n + ',' + k] = t;  // the dot lands the moment the wave does
        if (dt >= 0 && dt < FLASH) hit[k][n] = 1 - dt / FLASH;
      }
    });
    halos.forEach(function (rings, k) {
      var both = hit[k][0] > 0 && hit[k][1] > 0;
      rings.forEach(function (h, n) {
        var v = hit[k][n];
        h.setAttribute('opacity', v * 0.95);
        h.setAttribute('r', 5 + 8 * (1 - v));
        h.setAttribute('stroke-dasharray', both ? '4 4' : 'none');
        h.setAttribute('stroke-dashoffset', both && n ? 4 : 0);
      });
    });
    Array.prototype.forEach.call(dots(), function (d) {
      var at = stamped[d.getAttribute('data-who') + ',' + d.getAttribute('data-mic')];
      d.setAttribute('opacity', at === undefined ? 0 : 1);
      d.setAttribute('r', at === undefined ? 5 : 5 + 5 * Math.max(0, 1 - (t - at) / POP));
    });
  }
  b2.addEventListener('click', function () { show(2); });
  b3.addEventListener('click', function () { show(3); });
  function label() { btn.textContent = paused ? '재생' : '일시정지'; btn.setAttribute('aria-pressed', paused ? 'true' : 'false'); }
  btn.addEventListener('click', function () { paused = !paused; label(); });
  label(); show(2);
  if (still) { stamped = { '0,0': -99, '0,1': -99, '0,2': -99, '1,0': -99, '1,1': -99, '1,2': -99 }; draw(99); }
  function tick(now) {
    if (paused || document.hidden) t0 += now - last;  // the clock stands still while paused or hidden
    last = now;
    if (!paused && !document.hidden) {
      var t = (now - t0) / 1000;
      if (t > HOLD) show(cur === 2 ? 3 : 2); else draw(t);
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})();
"""


# ---------------------------------------------------------------- 4b. channel drop (7.1)
# Device microphones as drawn in 8.1 (ch0 at 0°, ch1 at 90°, ch2 lower left, ch3 lower right), scaled to the device box.
# SVG coordinates (y down), px from the device centre.
DROP_MICS = [(15.6, 0.0), (0.0, -12.0), (-13.8, 7.2), (7.2, 15.0)]
DROP_MASKS = ["1111", "1110", "1010", "1000"]  # the transcription masks (M = 4, 3, 2, 1)
DROP_CX, DROP_CY, DROP_R = 175, 172, 112
DROP_K = 7.5  # px on the time axis per px of path difference (delays drawn far larger than real)
DROP_SEC = 8.0
DROP_TURNS = [[0, 0.2, 1.8, "A"], [1, 2.0, 3.6, "B"], [2, 3.8, 5.4, "C"], [3, 5.6, 7.4, "D"]]


def _reflect(p, a, b):  # noqa: ANN001
    """Mirror point p across the line through a and b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)
    fx, fy = a[0] + t * dx, a[1] + t * dy
    return (2 * fx - p[0], 2 * fy - p[1])


def drop_geometry() -> dict:
    seat = lambda az: (DROP_R * math.cos(math.radians(az)), -DROP_R * math.sin(math.radians(az)))  # noqa: E731
    a, b, c = seat(140), seat(70), seat(-160)
    d = _reflect(b, DROP_MICS[0], DROP_MICS[2])  # D sits where B's mirror image is for the 1010 pair
    people = [a, b, c, d]
    patterns = {}
    for mask in DROP_MASKS:
        on = [k for k in range(4) if mask[k] == "1"]
        rows = []
        for p in people:
            dist = [math.hypot(p[0] - DROP_MICS[k][0], p[1] - DROP_MICS[k][1]) for k in on]
            rows.append([round((x - min(dist)) * DROP_K, 1) for x in dist])
        patterns[mask] = rows
    # what the caption claims, checked on the drawn numbers
    def same(r1, r2):  # noqa: ANN001
        return max(abs(x - y) for x, y in zip(r1, r2)) < 4  # under 4 px: indistinguishable on the drawing
    for mask in ("1111", "1110"):
        rows = patterns[mask]
        assert all(not same(rows[i], rows[j]) for i in range(4) for j in range(i + 1, 4)), mask
    assert same(patterns["1010"][1], patterns["1010"][3])
    assert all(r == [0.0] for r in patterns["1000"])
    return {"people": [[DROP_CX + x, DROP_CY + y] for x, y in people],
            "mics": [[DROP_CX + x, DROP_CY + y] for x, y in DROP_MICS], "masks": DROP_MASKS, "patterns": patterns}


def drop() -> str:
    g = drop_geometry()
    data = json.dumps({**g, "turns": DROP_TURNS, "sec": DROP_SEC, "colors": SPK[:4], "letters": LETTERS[:4]}, ensure_ascii=False)
    buttons = "".join(f'<button type="button" class="drop-m" data-mask="{m}" aria-pressed="{"true" if i == 0 else "false"}">M = {m.count("1")} ({m})</button>'
                      for i, m in enumerate(DROP_MASKS))
    return f"""<figure class="fig-box fig-new" id="drop-fig">
              <svg class="vf" viewBox="0 0 680 340" role="img" aria-labelledby="drop-t">
                <title id="drop-t">같은 회의에서 켜진 마이크만 4개에서 1개로 줄이면, 사람마다 마이크에 닿는 시각의 모양이 같아지기 시작합니다</title>
                <text class="ttl" x="20" y="24">같은 회의, 켜진 마이크만 바꾼다</text>
                <text class="ttl" x="372" y="24">마이크에 닿는 시각 (먼저 닿은 마이크 기준)</text>
                <g id="drop-stage"></g>
                <script type="application/json" id="drop-data">{data}</script>
              </svg>
              <div class="scene-bar">{buttons}<button type="button" id="drop-pause" aria-pressed="false">일시정지</button></div>
              <figcaption id="drop-cap">A·B·C·D가 차례로 말합니다. 파동이 켜진 마이크에 닿는 순간 오른쪽 줄에 그 마이크 번호가 찍힙니다. 모델은 이 시각 차이의 모양으로 말하는 사람의 방향을 짐작합니다. 반사와 잡음이 없고 사람이 멀리 있다고 보고 방향(방위각)만 그린 이상적인 그림입니다. 위치(x, y, z)와 말을 시작한 시각까지 구하려면 미지수가 넷이라 같은 평면에 있지 않은 마이크 4개가 필요하지만, 이 과제는 방향만 씁니다. 실제 방에서는 반사와 잡음 때문에 마이크가 셋이어도 방향이 흔들리고, 같은 방향에 앉은 두 사람(평가 세트의 together)은 마이크가 몇 개든 목소리로 가려야 합니다. 마이크 배치는 8.1절 그림과 같고, 시각 차이는 실제(1 ms 미만)보다 크게 늘려 그렸습니다.</figcaption>
            </figure>"""


DROP_JS = r"""
(function () {
  var fig = document.getElementById('drop-fig');
  if (!fig) return;
  var D = JSON.parse(document.getElementById('drop-data').textContent), NS = 'http://www.w3.org/2000/svg';
  var stage = document.getElementById('drop-stage'), btns = fig.querySelectorAll('.drop-m'), pauseBtn = document.getElementById('drop-pause');
  var still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var cx = 175, cy = 172, X0 = 420, SPEED = 140, EMIT = 0.6, FLASH = 0.4, HOLD = 1.2, POP = 0.35;
  var VERDICT = {
    '1111': ['네 사람의 모양이 모두 다릅니다', '→ 방향 단서가 가장 많습니다', 2],
    '1110': ['셋이어도 평면 위 방향은 정해집니다', '→ 다만 반사·잡음 속에서는 넷보다 약합니다', 2],
    '1010': ['B와 D는 ch0 · ch2를 잇는 축에 대칭이라 모양이 같습니다', '→ 위치만으로는 둘을 못 가르고, 목소리가 필요합니다', 3],
    '1000': ['마이크가 하나라 시각 차이가 없습니다', '→ 목소리로만 사람을 가립니다', 3]
  };
  var mask = D.masks[0], paused = still, t0 = performance.now(), last = t0, P = null;
  function el(tag, attrs, parent) { var e = document.createElementNS(NS, tag); for (var k in attrs) e.setAttribute(k, attrs[k]); (parent || stage).appendChild(e); return e; }
  function text(s, attrs, parent) { var e = el('text', attrs, parent); e.textContent = s; return e; }
  function person(x, y, color, label, ghost) {
    var g = el('g', ghost ? { opacity: 0 } : {});
    var st = ghost ? 'fill:none;stroke:' + color + ';stroke-dasharray:3 3;stroke-width:1.3' : 'fill:' + color;
    el('circle', { cx: x, cy: y - 9, r: 7, style: st }, g);
    el('path', { d: 'M' + (x - 13) + ' ' + (y + 12) + ' C' + (x - 13) + ' ' + (y + 1) + ' ' + (x - 8) + ' ' + (y - 1) + ' ' + x + ' ' + (y - 1) +
      ' C' + (x + 8) + ' ' + (y - 1) + ' ' + (x + 13) + ' ' + (y + 1) + ' ' + (x + 13) + ' ' + (y + 12) + ' Z', style: st }, g);
    if (!ghost) text(label, { 'class': 'on-color', x: x, y: y + 8.5, 'text-anchor': 'middle' }, g);
    return g;
  }
  function reflect(p, a, b) {
    var dx = b[0] - a[0], dy = b[1] - a[1], t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy);
    return [2 * (a[0] + t * dx) - p[0], 2 * (a[1] + t * dy) - p[1]];
  }
  function build() {
    while (stage.firstChild) stage.removeChild(stage.firstChild);
    var on = D.mics.map(function (_, k) { return mask[k] === '1'; }), m = on.filter(Boolean).length;
    el('rect', { x: 20, y: 36, width: 310, height: 290, rx: 10, 'class': 'ln', 'stroke-dasharray': '4 4' });
    el('ellipse', { cx: cx, cy: cy, rx: 84, ry: 74, 'class': 'table' });
    if (m === 2) {  // the axis through the two microphones that are on
      var a = D.mics[mask.indexOf('1')], b = D.mics[mask.lastIndexOf('1')], dx = b[0] - a[0], dy = b[1] - a[1], n = Math.hypot(dx, dy);
      var clip = el('clipPath', { id: 'drop-clip' }, el('defs', {}));
      el('rect', { x: 20, y: 36, width: 310, height: 290, rx: 10 }, clip);
      el('line', { x1: a[0] - dx / n * 220, y1: a[1] - dy / n * 220, x2: a[0] + dx / n * 220, y2: a[1] + dy / n * 220, 'class': 'ln2', 'stroke-dasharray': '2 4', 'clip-path': 'url(#drop-clip)' });
    }
    var waves = el('g', {}), aims = el('g', {});
    el('rect', { x: cx - 24, y: cy - 19, width: 48, height: 38, rx: 9, 'class': 'device' });
    var mics = D.mics.map(function (p, k) {
      var halo = el('circle', { cx: p[0], cy: p[1], r: 4, fill: 'none', 'class': 'mic-halo', opacity: 0 });
      var dot = el('circle', { cx: p[0], cy: p[1], r: 3.6, 'class': on[k] ? 'mic-on' : 'mic-off', opacity: on[k] ? 0.5 : 1 });
      return { x: p[0], y: p[1], on: on[k], halo: halo, dot: dot };
    });
    text('켜진 마이크 ' + m + '개 · ' + mask, { 'class': 'mut', x: cx, y: cy + 52, 'text-anchor': 'middle' });
    var ghosts = D.people.map(function (p, k) {
      if (m !== 2) return null;
      var q = reflect(p, D.mics[mask.indexOf('1')], D.mics[mask.lastIndexOf('1')]);
      return { g: person(q[0], q[1], D.colors[k], '', true), line: el('line', { x1: cx, y1: cy, x2: q[0], y2: q[1], stroke: D.colors[k], 'stroke-width': 1.4, 'stroke-dasharray': '2 4', opacity: 0 }, aims) };
    });
    D.people.forEach(function (p, k) { person(p[0], p[1], D.colors[k], D.letters[k]); });
    var aimLines = D.people.map(function (p, k) { return el('line', { x1: cx, y1: cy, x2: p[0], y2: p[1], stroke: D.colors[k], 'stroke-width': 1.6, 'stroke-dasharray': '5 4', opacity: 0 }, aims); });
    var fronts = D.people.map(function (_, k) { return [0, 1, 2, 3].map(function () { return el('path', { fill: 'none', stroke: D.colors[k], 'stroke-width': 2.2, 'stroke-linecap': 'round', opacity: 0 }, waves); }); });
    // right: one row per talker; a stamp per microphone that is on, at its delay after the first one
    var rows = D.patterns[mask], idx = D.mics.map(function (_, k) { return k; }).filter(function (k) { return on[k]; });
    var stamps = D.people.map(function (_, k) {
      var y = 62 + k * 46;
      text(D.letters[k], { 'class': 'ttl', x: 384, y: y + 5, style: 'fill:' + D.colors[k] });
      el('line', { x1: X0, y1: y, x2: 660, y2: y, 'class': 'ln' });
      return idx.map(function (j, n) {
        // each microphone has its own lane in the row, so stamps that land together stay readable
        var x = X0 + rows[k][n], yy = y + (n - (idx.length - 1) / 2) * 10;
        var g = el('g', { opacity: 0 });
        var c = el('circle', { cx: x, cy: yy, r: 5.5, style: 'fill:' + D.colors[k] }, g);
        text(String(j), { 'class': 'on-color', x: x, y: yy + 3, 'text-anchor': 'middle', style: 'font-size:8.5px' }, g);
        return { g: g, c: c, mic: j, at: null };
      });
    });
    text('먼저', { 'class': 'mut', x: X0, y: 44, 'text-anchor': 'middle' });
    text('늦게', { 'class': 'mut', x: 660, y: 44, 'text-anchor': 'end' });
    var v = VERDICT[mask];
    if (mask === '1010') text('= B와 같은 모양', { x: 660, y: 62 + 3 * 46 - 12, 'text-anchor': 'end', style: 'fill: var(--spk-3); font-weight: 600; font-size: 12px' });
    text(v[0], { x: 384, y: 266, style: 'fill: var(--spk-' + v[2] + '); font-weight: 600' });
    text(v[1], { x: 384, y: 286, style: 'fill: var(--spk-' + v[2] + '); font-weight: 600' });
    var src = D.people.map(function (p) {
      var dist = D.mics.map(function (q) { return Math.hypot(q[0] - p[0], q[1] - p[1] + 4); });
      return { x: p[0], y: p[1] - 4, a: Math.atan2(cy - p[1] + 4, cx - p[0]), dist: dist, reach: Math.max.apply(null, dist) + 14 };
    });
    var end = D.turns.reduce(function (acc, u) { return Math.max(acc, u[2] + src[u[0]].reach / SPEED + FLASH); }, D.sec);
    return { m: m, mics: mics, fronts: fronts, aimLines: aimLines, ghosts: ghosts, stamps: stamps, src: src, end: end + HOLD };
  }
  function draw(t) {
    var lit = P.mics.map(function () { return -1; }), used = D.people.map(function () { return 0; });
    var now = D.turns.filter(function (u) { return t >= u[1] && t <= u[2]; }).map(function (u) { return u[0]; });
    D.people.forEach(function (_, k) {
      var talking = now.indexOf(k) >= 0;
      P.aimLines[k].setAttribute('opacity', talking && P.m > 1 ? 0.5 : 0);
      if (P.ghosts[k]) { P.ghosts[k].g.setAttribute('opacity', talking ? 0.8 : 0); P.ghosts[k].line.setAttribute('opacity', talking ? 0.45 : 0); }
    });
    D.turns.forEach(function (u) {
      var k = u[0], S = P.src[k];
      for (var e = u[1]; e <= Math.min(t, u[2]); e += EMIT) {
        var r = (t - e) * SPEED;
        if (r < 24 || r > S.reach) continue;
        var f = P.fronts[k][used[k]++];
        if (f) {
          var w = 0.28, near = r / S.reach;
          f.setAttribute('d', 'M' + (S.x + r * Math.cos(S.a - w)) + ' ' + (S.y + r * Math.sin(S.a - w)) + 'A' + r + ' ' + r + ' 0 0 1 ' +
            (S.x + r * Math.cos(S.a + w)) + ' ' + (S.y + r * Math.sin(S.a + w)));
          f.setAttribute('opacity', 0.95 - 0.8 * near);
        }
        P.mics.forEach(function (mc, j) {
          if (!mc.on) return;
          var dt = (r - S.dist[j]) / SPEED;
          if (dt >= 0 && dt < FLASH) lit[j] = k;
          if (dt >= 0) P.stamps[k].forEach(function (st) { if (st.mic === j && st.at === null) st.at = t; });  // lands with the first wave
        });
      }
    });
    P.fronts.forEach(function (fs, k) { fs.forEach(function (f, j) { if (j >= used[k]) f.setAttribute('opacity', 0); }); });
    P.mics.forEach(function (mc, j) {
      if (!mc.on) return;
      var k = lit[j];
      mc.dot.setAttribute('opacity', k >= 0 ? 1 : 0.5);
      mc.dot.style.fill = k >= 0 ? D.colors[k] : '';
      mc.halo.setAttribute('opacity', k >= 0 ? 0.9 : 0);
      if (k >= 0) mc.halo.style.stroke = D.colors[k];
    });
    P.stamps.forEach(function (row) {
      row.forEach(function (st) {
        st.g.setAttribute('opacity', st.at === null ? 0 : 1);
        st.c.setAttribute('r', st.at === null ? 5.5 : 5.5 + 4 * Math.max(0, 1 - (t - st.at) / POP));
      });
    });
  }
  function show(m) {
    mask = m; t0 = performance.now();
    Array.prototype.forEach.call(btns, function (b) { b.setAttribute('aria-pressed', b.getAttribute('data-mask') === m ? 'true' : 'false'); });
    P = build();
    if (still) { P.stamps.forEach(function (row) { row.forEach(function (st) { st.at = -99; }); }); draw(99); } else draw(0);
  }
  Array.prototype.forEach.call(btns, function (b) { b.addEventListener('click', function () { show(b.getAttribute('data-mask')); }); });
  function label() { pauseBtn.textContent = paused ? '재생' : '일시정지'; pauseBtn.setAttribute('aria-pressed', paused ? 'true' : 'false'); }
  pauseBtn.addEventListener('click', function () { paused = !paused; label(); });
  label(); show(mask);
  function tick(nowTs) {
    if (paused || document.hidden) t0 += nowTs - last;  // the clock stands still while paused or hidden
    last = nowTs;
    if (!paused && !document.hidden) {
      var t = (nowTs - t0) / 1000;
      if (t > P.end) show(D.masks[(D.masks.indexOf(mask) + 1) % D.masks.length]); else draw(t);
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})();
"""


# ---------------------------------------------------------------- 5. how data is made (데이터셋 5장)


def data_flow() -> str:
    """The four steps top to bottom; to the right of each step, what it does to one talker's sound on one shared time axis."""
    boxes = [("LibriSpeech 발화", "실제 사람의 녹음"), ("가상의 방", "크기 · 잔향 · 자리"), ("소리 섞기", "확산 잡음 또는 깨끗함"),
             ("4채널 오디오 + 정답", "누가 · 언제 · 어디서 · 무엇을")]
    rows = [(14, 39), (110, 136), (214, 240), (300, 326)]  # (box top, row centre)
    out = []
    for k, ((a, b), (top, mid)) in enumerate(zip(boxes, rows)):
        cls = "acc-box" if k == 3 else "box"
        out.append(f'<rect x="14" y="{top}" width="156" height="52" rx="8" class="{cls}"/>'
                   f'<text class="{"acc-text" if k == 3 else "ttl"}" x="92" y="{top + 22}" text-anchor="middle">{a}</text>'
                   f'<text class="mut" x="92" y="{top + 40}" text-anchor="middle">{b}</text>'
                   f'<line x1="174" y1="{mid}" x2="190" y2="{mid}" class="ln" stroke-dasharray="2 3"/>')
        if k < 3:
            out.append(arrow(92, top + 56, 92, rows[k + 1][0] - 4, "df"))
    rx0, ry0, rw, rh = 200, 84, 180, 104
    mic = (352, 170)
    near, far = (300, 140), (226, 108)
    data = {"room": [rx0, ry0, rw, rh], "mic": list(mic), "spots": [list(near), list(far)], "color": SPK[0],
            "wave": [200, 660], "rows": {"dry": 39, "mix": 240, "grid": 326}}
    right = (
        # 1. the clean recording
        f'<text class="mut" x="200" y="14">A의 녹음 (방 없음)</text>'
        f'<polyline id="df-dry" fill="none" stroke-width="1.2" style="stroke:{SPK[0]}"/>'
        # 2. the room: one talker, one microphone
        f'<defs><clipPath id="df-clip"><rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}"/></clipPath></defs>'
        f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" rx="2" class="surf" style="stroke: var(--rule-strong); stroke-width: 2.5"/>'
        f'<g id="df-waves" clip-path="url(#df-clip)"></g>'
        f'<g id="df-person">{person(0, 10, SPK[0], "A", 0.8)}</g>'
        f'<circle id="df-halo" cx="{mic[0]}" cy="{mic[1]}" r="5" fill="none" stroke-width="2" style="stroke:{SPK[0]}" opacity="0"/>'
        f'<circle cx="{mic[0]}" cy="{mic[1]}" r="4.5" class="mic-on"/><text class="mut" x="{mic[0] - 8}" y="{mic[1] + 4}" text-anchor="end">m0</text>'
        f'<text class="ttl" x="404" y="94">마이크 하나에 닿는 소리</text>'
        f'<line x1="404" y1="188" x2="660" y2="188" class="ln"/><text class="mut" x="660" y="204" text-anchor="end">시간 →</text>'
        f'<g id="df-spikes"></g>'
        f'<text id="df-direct" class="mut" x="0" y="112" text-anchor="middle" opacity="0">직접음</text>'
        f'<text id="df-echo" class="mut" x="0" y="128" opacity="0">벽에서 온 반사음 (잔향)</text>'
        # 3. room + noise
        f'<text id="df-mixlab" class="mut" x="200" y="214">마이크에 남는 소리</text>'
        f'<polyline id="df-mix" fill="none" stroke-width="1.2" style="stroke:{SPK[0]}"/>'
        # 4. the truth, per 0.125 s
        f'<g id="df-grid"></g>'
        f'<text class="mut" x="200" y="362">0.125초 칸마다 누가 말하는지 (깨끗한 녹음에서 정하므로 잡음과 상관없이 정확함)</text>'
        f'<script type="application/json" id="df-data">{json.dumps(data)}</script>')
    return f"""<figure class="fig-box fig-new" id="df-fig">
              <svg class="vf" viewBox="0 0 680 372" role="img" aria-labelledby="df-t">
                <title id="df-t">데이터를 만드는 순서: 발화를 가상의 방에 놓고 잡음을 섞어 4채널 오디오와 정답을 만듭니다. 오른쪽은 단계마다 한 사람의 소리가 어떻게 바뀌는지입니다</title>
                {arrow_defs("df")}
                {"".join(out)}
                {right}
              </svg>
              <div class="scene-bar">
                <span class="mut">자리</span>
                <button type="button" class="df-pos" data-v="0" aria-pressed="true">가까이</button>
                <button type="button" class="df-pos" data-v="1" aria-pressed="false">멀리</button>
                <span class="mut" style="margin-inline-start: 1rem">잡음</span>
                <button type="button" class="df-snr" data-v="" aria-pressed="false">깨끗함</button>
                <button type="button" class="df-snr" data-v="20" aria-pressed="true">20 dB</button>
                <button type="button" class="df-snr" data-v="10" aria-pressed="false">10 dB</button>
                <button type="button" class="df-snr" data-v="5" aria-pressed="false">5 dB</button>
              </div>
              <figcaption>녹음을 실제로 하지 않고, 공개 음성을 방 음향 시뮬레이션으로 섞습니다. 정답은 섞기 전 깨끗한 녹음에서 정합니다. 잡음은 확산 핑크 잡음이고(평가 세트 SNR 5·10·20 dB), 마이크 수는 같은 4채널에서 일부를 꺼서 만듭니다. 오른쪽 파형은 개념도입니다.</figcaption>
            </figure>"""


ROOM_JS = r"""
(function () {
  var fig = document.getElementById('df-fig');
  if (!fig) return;
  var D = JSON.parse(document.getElementById('df-data').textContent), NS = 'http://www.w3.org/2000/svg';
  var waves = document.getElementById('df-waves'), spikes = document.getElementById('df-spikes'), halo = document.getElementById('df-halo');
  var lDirect = document.getElementById('df-direct'), lEcho = document.getElementById('df-echo'), who = document.getElementById('df-person');
  var still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var SPEED = 80, EMIT = 0.3, HOLD = 1.6, FLASH = 0.4, X0 = 414, X1 = 650, LOSS = 0.6;
  var R = D.room, M = D.mic, W0 = D.wave[0], W1 = D.wave[1], N = W1 - W0;
  function el(parent, tag, attrs) { var e = document.createElementNS(NS, tag); for (var k in attrs) e.setAttribute(k, attrs[k]); parent.appendChild(e); return e; }
  function rand(seed) { return function () { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }; }

  // image sources up to two bounces, for a talker at p
  function sources(p) {
    var out = [];
    [-1, 0, 1].forEach(function (ix) { [-1, 0, 1].forEach(function (iy) {
      var x = ix === 0 ? p[0] : ix < 0 ? 2 * R[0] - p[0] : 2 * (R[0] + R[2]) - p[0];
      var y = iy === 0 ? p[1] : iy < 0 ? 2 * R[1] - p[1] : 2 * (R[1] + R[3]) - p[1];
      var order = Math.abs(ix) + Math.abs(iy), d = Math.hypot(M[0] - x, M[1] - y);
      out.push({ x: x, y: y, order: order, d: d, amp: Math.pow(LOSS, order) / d });
    }); });
    return out;
  }
  var all = D.spots.map(sources);
  var aRef = all[0].filter(function (s) { return !s.order; })[0].amp;  // the near direct sound is the tallest spike
  var dMin = Math.min.apply(null, all.map(function (S) { return Math.min.apply(null, S.map(function (s) { return s.d; })); }));
  var dMax = Math.max.apply(null, all.map(function (S) { return Math.max.apply(null, S.map(function (s) { return s.d; })); }));
  var TA = EMIT + dMin / SPEED, TB = EMIT + dMax / SPEED;
  function xOf(t) { return X0 + (X1 - X0) * (t - TA + 0.1) / (TB - TA + 0.2); }

  // the clean recording: syllables with pauses, one sample per pixel
  var rnd = rand(7), env = new Float64Array(N), dry = new Float64Array(N);
  [[10, 58], [70, 128], [172, 214], [262, 328], [342, 378], [418, 446]].forEach(function (w) {
    for (var i = w[0]; i < w[1]; i++) { var u = (i - w[0]) / (w[1] - w[0]); env[i] = Math.max(env[i], Math.pow(Math.sin(Math.PI * u), 0.7) * (0.8 + 0.2 * Math.sin(u * 7))); }
  });
  for (var i = 0; i < N; i++) dry[i] = env[i] * (rnd() * 2 - 1);
  var noise = new Float64Array(N), nr = rand(99);
  for (i = 0; i < N; i++) noise[i] = (nr() + nr() + nr() - 1.5) * 1.15;
  function line(id, y, v, amp) {
    var pts = [];
    for (var i = 0; i < N; i++) pts.push((W0 + i) + ',' + (y - amp * Math.max(-1.3, Math.min(1.3, v[i]))).toFixed(1));
    document.getElementById(id).setAttribute('points', pts.join(' '));
  }
  line('df-dry', D.rows.dry, dry, 20);

  // the truth grid from the clean recording: 32 cells of 0.125 s
  var grid = document.getElementById('df-grid'), cells = 32, cw = N / cells;
  for (var c = 0; c < cells; c++) {
    var on = false;
    for (i = Math.floor(c * cw); i < Math.floor((c + 1) * cw); i++) if (env[i] > 0.15) on = true;
    el(grid, 'rect', { x: W0 + c * cw + 0.5, y: D.rows.grid - 12, width: cw - 1, height: 24, rx: 2,
                       style: on ? 'fill:' + D.color : 'fill: var(--subtle); stroke: var(--line)' });
    if (on) el(grid, 'text', { x: W0 + (c + 0.5) * cw, y: D.rows.grid + 4, 'text-anchor': 'middle', 'class': 'on-color' }).textContent = 'A';
  }

  var pos = 0, snr = 20, src, rings = [], bars = [], first, t0 = performance.now(), last = t0;
  function mix() {
    // dry through the drawn impulse response (delays stretched to pixels), then noise at the chosen SNR
    var wet = new Float64Array(N);
    src.forEach(function (s) {
      var lag = Math.round((s.d - first.d) * 0.35), g = s.amp / aRef;
      for (var i = lag; i < N; i++) wet[i] += g * dry[i - lag];
    });
    var ps = 0, pn = 0, peak = 0;
    for (var i = 0; i < N; i++) peak = Math.max(peak, Math.abs(wet[i]));
    for (i = 0; i < N; i++) wet[i] /= peak;  // the renderer sets every session to a target level, so near and far look equally loud
    for (i = 0; i < N; i++) { ps += wet[i] * wet[i]; pn += noise[i] * noise[i]; }
    var k = snr === null ? 0 : Math.sqrt(ps / pn / Math.pow(10, snr / 10));
    var out = new Float64Array(N);
    for (i = 0; i < N; i++) out[i] = wet[i] + k * noise[i];
    line('df-mix', D.rows.mix, out, 18);
  }
  function setup() {
    src = all[pos];
    first = src.filter(function (s) { return !s.order; })[0];
    who.setAttribute('transform', 'translate(' + D.spots[pos][0] + ' ' + D.spots[pos][1] + ')');
    waves.textContent = ''; spikes.textContent = '';
    rings = src.map(function (s) { return el(waves, 'circle', { cx: s.x, cy: s.y, r: 0, fill: 'none', stroke: D.color, 'stroke-width': s.order ? 1.5 : 2.2, opacity: 0 }); });
    bars = src.map(function (s) {
      var x = xOf(EMIT + s.d / SPEED), h = 70 * s.amp / aRef;
      return el(spikes, 'line', { x1: x, x2: x, y1: 188, y2: 188 - h, stroke: D.color, 'stroke-width': 3, 'stroke-linecap': 'round', opacity: 0 });
    });
    var xd = xOf(EMIT + first.d / SPEED);
    lDirect.setAttribute('x', xd); lEcho.setAttribute('x', xd + 30);
    lDirect.setAttribute('y', 188 - 70 * first.amp / aRef - 6);
    mix(); t0 = performance.now();
  }
  function draw(t) {
    var flash = 0;
    src.forEach(function (s, i) {
      var r = (t - EMIT) * SPEED, dt = (r - s.d) / SPEED;
      rings[i].setAttribute('r', Math.max(0, r));
      rings[i].setAttribute('opacity', r > 0 && r < s.d + 60 ? Math.pow(LOSS, s.order) * 0.9 * Math.max(0, 1 - Math.max(0, dt) * SPEED / 60) : 0);
      bars[i].setAttribute('opacity', dt >= 0 ? 1 : 0);
      if (dt >= 0 && dt < FLASH) flash = Math.max(flash, (1 - dt / FLASH) * Math.pow(LOSS, s.order));
    });
    halo.setAttribute('opacity', flash);
    halo.setAttribute('r', 5 + 8 * (1 - flash));
    var t1 = EMIT + first.d / SPEED;
    lDirect.setAttribute('opacity', t >= t1 ? 1 : 0);
    lEcho.setAttribute('opacity', t >= t1 + 0.4 ? 1 : 0);
  }
  function press(cls, v) { Array.prototype.forEach.call(fig.querySelectorAll(cls), function (b) { b.setAttribute('aria-pressed', b.getAttribute('data-v') === v ? 'true' : 'false'); }); }
  Array.prototype.forEach.call(fig.querySelectorAll('.df-pos'), function (b) {
    b.addEventListener('click', function () { pos = +b.getAttribute('data-v'); press('.df-pos', b.getAttribute('data-v')); setup(); if (still) draw(99); });
  });
  Array.prototype.forEach.call(fig.querySelectorAll('.df-snr'), function (b) {
    b.addEventListener('click', function () { var v = b.getAttribute('data-v'); snr = v === '' ? null : +v; press('.df-snr', v); mix(); });
  });
  setup();
  if (still) { draw(99); return; }
  function tick(now) {
    if (document.hidden) t0 += now - last;  // the clock stands still while hidden
    last = now;
    if (!document.hidden) {
      var t = (now - t0) / 1000;
      if (t > EMIT + Math.max.apply(null, src.map(function (s) { return s.d; })) / SPEED + 0.5 + HOLD) { t0 = now; t = 0; }
      draw(t);
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})();
"""


# ---------------------------------------------------------------- 6. evaluation sets (5.2)


def set_card(name: str, desc: str, seats, colors, timeline=None) -> str:  # noqa: ANN001
    cx, cy = 70, 62
    g = [f'<ellipse cx="{cx}" cy="{cy}" rx="30" ry="22" class="table"/><g transform="translate({cx} {cy}) scale(0.7)"><rect x="-4" y="-12" width="8" height="13" rx="4" style="fill: var(--ink)"/>'
         f'<path d="M-7 -3 a7 7 0 0 0 14 0 M0 4 v5 M-4 9 h8" fill="none" style="stroke: var(--ink)" stroke-width="1.8" stroke-linecap="round"/></g>']
    for (az, r), c in zip(seats, colors):
        a = math.radians(az)
        x, y = cx + r * 46 * math.cos(a), cy - r * 38 * math.sin(a)
        g.append(person(x, y, c, "", 0.62))
    if timeline:
        for k, (a, b, c) in enumerate(timeline):
            g.append(f'<rect x="{14 + 112 * a:.1f}" y="{112 + 6 * (k % 2)}" width="{112 * (b - a):.1f}" height="5" rx="1.5" style="fill:{c}"/>')
    return (f'<figure><svg class="vf" viewBox="0 0 140 126" role="img" aria-label="{name}: {desc}">{"".join(g)}</svg>'
            f'<figcaption><strong>{name}</strong><br>{desc}</figcaption></figure>')


def eval_sets() -> str:
    four = [(90, 1), (0, 1), (-90, 1), (180, 1)]
    cards = [
        set_card("easy", "서로 다른 사람", four, SPK[:4]),
        set_card("similar", "같은 성별, 비슷한 목소리", four, ["#3b7dd8", "#4f8fe0", "#2f6cc0", "#6aa0e6"]),
        set_card("twin", "같은 목소리 둘, 다른 자리", four, [SPK[0], SPK[0], SPK[2], SPK[3]]),
        set_card("together", "다른 목소리 둘, 같은 자리", [(80, 1), (100, 1), (-60, 1), (-150, 1)], [SPK[0], SPK[1], SPK[2], SPK[3]]),
        set_card("overlap", "턴이 겹침 (두 명까지)", four, SPK[:4],
                 [(0.0, 0.35, SPK[0]), (0.25, 0.6, SPK[1]), (0.55, 0.8, SPK[2]), (0.75, 1.0, SPK[3])]),
    ]
    return f"""<figure class="fig-box fig-new">
              <div class="set-cards">{"".join(cards)}</div>
              <figcaption>가운데는 탁자 위 마이크입니다. 마이크는 4개이고, 세션마다 그중 1~4개만 켠 여섯 가지 조합으로 모두 채점합니다. 색은 목소리입니다. 같은 색은 같은 사람의 목소리, 비슷한 색은 비슷한 목소리입니다. 세트마다 2~6명이고, 그림은 4명인 경우입니다. 모두 깨끗한 판과 잡음 판이 있어 10세트입니다.</figcaption>
            </figure>"""


# ---------------------------------------------------------------- 7. leaderboard chart (9.1)
CHART = [  # copied from table 9.1 (M = 1, 2, 3, 4)
    ("meeting_h", [0.874, 0.954, 0.973, 0.974], SPK[3], ""),
    ("meeting_b12", [0.863, 0.946, 0.953, 0.956], SPK[4], ""),
    ("meeting_b_nolevel", [0.837, 0.939, 0.963, 0.969], SPK[1], ""),
    ("meeting_b", [0.829, 0.942, 0.968, 0.967], SPK[0], ""),
    ("meeting_voice", [0.883, 0.883, 0.883, 0.883], SPK[2], ""),
    ("목소리 + 위치 군집 (결합)", [0.776, 0.853, 0.891, 0.903], "var(--muted)", "5 4"),
    ("목소리만 군집 (ECAPA)", [0.775, 0.775, 0.775, 0.775], "var(--faint)", "2 3"),
    ("위치만 군집 (SRP)", [0.411, 0.836, 0.889, 0.903], "var(--faint)", "8 3 2 3"),
]


def _spk_body() -> str:
    X0, X1, Y0, Y1 = 70, 440, 30, 250
    lo, hi = 0.4, 1.0
    X = lambda m: X0 + (m - 1) * (X1 - X0) / 3  # noqa: E731
    Y = lambda v: Y1 - (v - lo) / (hi - lo) * (Y1 - Y0)  # noqa: E731
    g = []
    for v in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        g.append(f'<line x1="{X0}" x2="{X1}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="ln"/><text class="mut" x="{X0 - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>')
    for m in (1, 2, 3, 4):
        g.append(f'<text class="mut" x="{X(m):.1f}" y="{Y1 + 20}" text-anchor="middle">M = {m}</text>')
    g.append(f'<text class="mut" x="{(X0 + X1) / 2}" y="{Y1 + 40}" text-anchor="middle">켜진 마이크 수</text>')
    g.append(f'<text class="mut" x="{X0 - 50}" y="{Y0 - 12}">Spk Acc</text>')
    legend = []
    for k, (name, vals, color, dash) in enumerate(CHART):
        pts = " ".join(f"{X(m + 1):.1f},{Y(v):.1f}" for m, v in enumerate(vals))
        d = f' stroke-dasharray="{dash}"' if dash else ""
        g.append(f'<polyline points="{pts}" fill="none" style="stroke:{color}" stroke-width="2"{d}/>')
        g.extend(f'<circle cx="{X(m + 1):.1f}" cy="{Y(v):.1f}" r="3" style="fill:{color}"><title>{name}, M = {m + 1}: {v:.3f}</title></circle>' for m, v in enumerate(vals))
        y = 44 + k * 26
        legend.append(f'<line x1="466" x2="494" y1="{y - 4}" y2="{y - 4}" style="stroke:{color}" stroke-width="2"{d}/>'
                      f'<text x="502" y="{y}">{k + 1}. {name}</text>')
    legend.append(f'<text class="mut" x="466" y="{44 + len(CHART) * 26 + 6}">번호는 순위(네 M의 평균)</text>')
    return "".join(g) + "".join(legend)


WER = [  # copied from table 15.2 (cpWER at M = 4, M = 1; SASR rows are the turn runs); None = not applicable
    ("자르기 + Qwen3-ASR", 0.061, 0.341),
    ("GSS + Qwen3-ASR", 0.030, None),
    ("C2", 0.173, 0.409),
    ("C3", 0.171, 0.464),
    ("SASR · Parakeet", 0.060, 0.350),
    ("SASR · Cohere", 0.061, 0.357),
    ("SASR · Moonshine", 0.186, 0.509),
    ("MOSS (공개 모델)", None, 0.323),
    ("VibeVoice (공개 모델)", None, 0.399),
]


def _wer_body() -> str:
    X0, W, top, rh, hi = 150, 250, 44, 27, 0.55
    g = [f'<text class="mut" x="{X0}" y="18">cpWER (낮을수록 좋음)</text>']
    for v in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        x = X0 + v / hi * W
        g.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top - 6}" y2="{top + len(WER) * rh}" class="ln"/>'
                 f'<text class="mut" x="{x:.1f}" y="{top + len(WER) * rh + 16}" text-anchor="middle">{v:.1f}</text>')
    for k, (name, m4, m1) in enumerate(WER):
        y = top + k * rh
        g.append(f'<text x="{X0 - 8}" y="{y + 14}" text-anchor="end">{name}</text>')
        for n, (v, color, lab) in enumerate(((m4, SPK[0], "M = 4"), (m1, SPK[2], "M = 1"))):
            yy = y + 2 + n * 10
            if v is None:
                g.append(f'<text class="mut" x="{X0 + 4}" y="{yy + 8}" style="font-size:9px">{lab} 해당 없음</text>')
                continue
            g.append(f'<rect x="{X0}" y="{yy}" width="{v / hi * W:.1f}" height="8" style="fill:{color}"><title>{name}, {lab}: {v:.3f}</title></rect>'
                     f'<text class="mut" x="{X0 + v / hi * W + 4:.1f}" y="{yy + 8}" style="font-size:9px">{v:.3f}</text>')
    ly = top + len(WER) * rh + 36
    g.append(f'<rect x="{X0}" y="{ly - 8}" width="14" height="8" style="fill:{SPK[0]}"/><text class="mut" x="{X0 + 20}" y="{ly}">마이크 4개</text>'
             f'<rect x="{X0 + 100}" y="{ly - 8}" width="14" height="8" style="fill:{SPK[2]}"/><text class="mut" x="{X0 + 120}" y="{ly}">마이크 1개</text>')
    return "".join(g)


WER_H = 44 + len(WER) * 27 + 46
SMALL = ' style="max-inline-size: 38rem; margin-inline: auto;"'


def chart() -> str:
    return f"""<figure class="fig-box fig-new"{SMALL}>
              <svg class="vf" viewBox="0 0 680 300" role="img" aria-labelledby="ch-t">
                <title id="ch-t">켜진 마이크 수에 따른 Spk Acc (표 15.1의 값)</title>
                {_spk_body()}
              </svg>
              <figcaption>표 15.1의 값을 그대로 그렸습니다. 학습한 회의 모델은 마이크 2개까지 크게 오르고 3·4개에서는 거의 같으며, 마이크 하나에서는 위치를 뺀 <code>meeting_voice</code>가 평균으로 가장 높고 ASR 은닉층을 더한 <code>meeting_h</code>가 그다음입니다. 위치만 쓰는 SRP 군집은 마이크 하나에서 무너집니다. 마이크 하나로 화자를 나누는 공개 모델(Nemotron-3-Diarization 등)은 6세트만 채점해 조건이 달라 빠져 있습니다.</figcaption>
            </figure>"""


def wer_chart() -> str:
    return f"""<figure class="fig-box fig-new"{SMALL}>
              <svg class="vf" viewBox="0 0 470 {WER_H}" role="img" aria-labelledby="wer-t">
                <title id="wer-t">전사 방식별 cpWER, 마이크 4개와 1개 (표 15.2의 값)</title>
                {_wer_body()}
              </svg>
              <figcaption>표 15.2의 값을 그대로 그렸습니다. 공개 모델을 뺀 행의 화자 구간은 <code>meeting_b</code>의 것이고, SASR은 turn 실행의 값입니다. GSS는 마이크가 2개 이상일 때만, 공개 모델은 마이크 하나로만 쟀습니다. 세션 수가 행마다 달라(5~10세션) 작은 차이는 가를 수 없습니다.</figcaption>
            </figure>"""


def lb_both() -> str:
    return f"""<figure class="fig-box fig-new">
              <svg class="vf" viewBox="0 0 1160 {WER_H + 20}" role="img" aria-labelledby="lb-both-t">
                <title id="lb-both-t">화자 구분(Spk Acc)과 전사(cpWER) 결과를 한 장에 (표 15.1, 표 15.2의 값)</title>
                <text x="70" y="14" style="font-weight:600">화자 구분 (높을수록 좋음)</text>
                <g transform="translate(0 14)">{_spk_body()}</g>
                <line x1="676" x2="676" y1="10" y2="{WER_H + 20 - 10}" class="ln"/>
                <text x="840" y="14" style="font-weight:600">전사 (낮을수록 좋음)</text>
                <g transform="translate(690 14)">{_wer_body()}</g>
              </svg>
              <figcaption>두 리더보드를 한 장에 그렸습니다. 왼쪽은 켜진 마이크 수에 따른 <code>Spk Acc</code>(표 15.1), 오른쪽은 <code>meeting_b</code>의 화자 구간 위에 전사를 얹은 방식별 <code>cpWER</code>(표 15.2)입니다.</figcaption>
            </figure>"""


LOSS = {  # mean of the logged "activity" loss per 1,000 steps, from runs/exported-colab-results/runs/<name>/metrics.jsonl (kind = train)
    "meeting_h": [0.332, 0.194, 0.174, 0.16, 0.154, 0.152, 0.144, 0.141, 0.139, 0.135, 0.133, 0.129, 0.125, 0.125, 0.123, 0.12, 0.118, 0.116, 0.114, 0.113, 0.11, 0.11, 0.107, 0.108, 0.107, 0.105, 0.103, 0.103, 0.103, 0.104],
    "meeting_b12": [0.382, 0.279, 0.251, 0.233, 0.224, 0.217, 0.21, 0.2, 0.194, 0.191, 0.185, 0.181, 0.177, 0.173, 0.168, 0.164, 0.161, 0.157, 0.155, 0.152, 0.151, 0.146, 0.146, 0.143, 0.141, 0.142, 0.139, 0.139, 0.138, 0.139],
    "meeting_b_nolevel": [0.353, 0.229, 0.204, 0.191, 0.181, 0.179, 0.17, 0.166, 0.16, 0.157, 0.154, 0.15, 0.15, 0.144, 0.141, 0.14, 0.136, 0.134, 0.13, 0.129, 0.126, 0.124, 0.123],
    "meeting_b": [0.368, 0.225, 0.204, 0.189, 0.182, 0.176, 0.171, 0.168, 0.163, 0.158, 0.155, 0.152, 0.149, 0.145, 0.144, 0.14, 0.136, 0.135, 0.132, 0.13, 0.128, 0.127, 0.124, 0.124, 0.121, 0.122, 0.119, 0.12, 0.12, 0.12],
    "meeting_voice": [0.376, 0.273, 0.242, 0.225, 0.212, 0.205, 0.199, 0.195, 0.191, 0.184, 0.184, 0.175, 0.171, 0.168, 0.165, 0.162, 0.157, 0.156, 0.151, 0.15, 0.147],
}
LOSS_STYLE = {"meeting_h": SPK[3], "meeting_b12": SPK[4], "meeting_b_nolevel": SPK[1], "meeting_b": SPK[0], "meeting_voice": SPK[2]}


def loss_chart() -> str:
    X0, X1, Y0, Y1, lo, hi = 70, 440, 30, 250, 0.0, 0.4
    X = lambda step: X0 + step / 30000 * (X1 - X0)  # noqa: E731
    Y = lambda v: Y1 - (v - lo) / (hi - lo) * (Y1 - Y0)  # noqa: E731
    g = []
    for v in (0.0, 0.1, 0.2, 0.3, 0.4):
        g.append(f'<line x1="{X0}" x2="{X1}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="ln"/><text class="mut" x="{X0 - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>')
    for s in (0, 10000, 20000, 30000):
        g.append(f'<text class="mut" x="{X(s):.1f}" y="{Y1 + 20}" text-anchor="middle">{s:,}</text>')
    g.append(f'<text class="mut" x="{(X0 + X1) / 2}" y="{Y1 + 40}" text-anchor="middle">학습 걸음</text>')
    g.append(f'<text class="mut" x="{X0 - 50}" y="{Y0 - 12}">활동 손실 (학습 장면)</text>')
    for k, (name, vals) in enumerate(LOSS.items()):
        color = LOSS_STYLE[name]
        pts = " ".join(f"{X((n + 1) * 1000):.1f},{Y(v):.1f}" for n, v in enumerate(vals))
        g.append(f'<polyline points="{pts}" fill="none" style="stroke:{color}" stroke-width="2"><title>{name}</title></polyline>')
        y = 44 + k * 26
        g.append(f'<line x1="466" x2="494" y1="{y - 4}" y2="{y - 4}" style="stroke:{color}" stroke-width="2"/><text x="502" y="{y}">{name}</text>')
    return f"""<figure class="fig-box fig-new"{SMALL}>
              <svg class="vf" viewBox="0 0 680 300" role="img" aria-labelledby="loss-t">
                <title id="loss-t">학습 걸음에 따른 활동 손실 (회의 모델 다섯 개)</title>
                {"".join(g)}
              </svg>
              <figcaption>학습 걸음에 따른 손실입니다. 전체 손실은 모델마다 항이 달라(<code>meeting_voice</code>에는 방향 항이 없음) 견줄 수 없어, 다섯 모델에 모두 있는 <strong>활동 손실</strong>(누가 언제 말했는지)을 1,000걸음씩 평균해 그렸습니다. 학습 장면에서 잰 값이고 평가셋 점수가 아닙니다. <code>meeting_b_nolevel</code>과 <code>meeting_voice</code>는 내려받아 둔 기록이 각각 22,650걸음과 20,200걸음까지만 있습니다.</figcaption>
            </figure>"""


VAL_BY_M = {  # meeting_b, validation scenes "twin": Spk Acc by number of mics, (step, acc) from metrics.jsonl (kind = val)
    "M = 4": [(2000, 0.937), (4000, 0.968), (6000, 0.964), (8000, 0.96), (10000, 0.972), (12000, 0.981), (14000, 0.98), (16000, 0.984), (18000, 0.986), (20000, 0.989), (22000, 0.984), (24000, 0.984), (26000, 0.987), (28000, 0.987), (30000, 0.987)],
    "M = 3": [(2000, 0.925), (4000, 0.948), (6000, 0.963), (8000, 0.947), (10000, 0.962), (12000, 0.973), (14000, 0.965), (16000, 0.974), (18000, 0.975), (20000, 0.985), (22000, 0.981), (24000, 0.981), (26000, 0.978), (28000, 0.983), (30000, 0.982)],
    "M = 2": [(2000, 0.828), (4000, 0.888), (6000, 0.887), (8000, 0.909), (10000, 0.915), (12000, 0.937), (14000, 0.927), (16000, 0.943), (18000, 0.942), (20000, 0.953), (22000, 0.947), (24000, 0.956), (26000, 0.953), (28000, 0.953), (30000, 0.955)],
    "M = 1": [(2000, 0.626), (4000, 0.649), (6000, 0.712), (8000, 0.73), (10000, 0.724), (12000, 0.722), (14000, 0.747), (16000, 0.747), (18000, 0.751), (20000, 0.763), (22000, 0.755), (24000, 0.745), (26000, 0.764), (28000, 0.765), (30000, 0.771)],
}
VAL_MODELS = {  # validation scenes "easy": Spk Acc averaged over M = 1..4 with equal weight, (step, acc)
    "meeting_h": [(2000, 0.882), (4000, 0.911), (6000, 0.921), (8000, 0.926), (10000, 0.932), (12000, 0.939), (14000, 0.941), (16000, 0.943), (18000, 0.953), (20000, 0.952), (22000, 0.951), (24000, 0.954), (26000, 0.958), (28000, 0.96), (30000, 0.961)],
    "meeting_b12": [(2000, 0.796), (4000, 0.851), (6000, 0.876), (8000, 0.896), (10000, 0.904), (12000, 0.912), (14000, 0.927), (16000, 0.931), (18000, 0.937), (20000, 0.943), (22000, 0.946), (24000, 0.946), (26000, 0.949), (28000, 0.946), (30000, 0.95)],
    "meeting_b_nolevel": [(2000, 0.841), (4000, 0.87), (6000, 0.887), (8000, 0.903), (10000, 0.906), (12000, 0.917), (14000, 0.921), (16000, 0.925), (18000, 0.929), (20000, 0.939), (22000, 0.944)],
    "meeting_b": [(2000, 0.837), (4000, 0.872), (6000, 0.888), (8000, 0.895), (10000, 0.91), (12000, 0.919), (14000, 0.915), (16000, 0.94), (18000, 0.933), (20000, 0.939), (22000, 0.94), (24000, 0.944), (26000, 0.952), (28000, 0.947), (30000, 0.948)],
    "meeting_voice": [(2000, 0.71), (4000, 0.8), (6000, 0.846), (8000, 0.812), (10000, 0.873), (12000, 0.886), (14000, 0.9), (16000, 0.913), (18000, 0.897), (20000, 0.914)],
}


def _steps_chart(tid: str, title: str, ylabel: str, series, colors, lo: float, hi: float, ticks, caption: str) -> str:
    X0, X1, Y0, Y1 = 70, 440, 30, 250
    X = lambda step: X0 + step / 30000 * (X1 - X0)  # noqa: E731
    Y = lambda v: Y1 - (v - lo) / (hi - lo) * (Y1 - Y0)  # noqa: E731
    g = []
    for v in ticks:
        g.append(f'<line x1="{X0}" x2="{X1}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="ln"/><text class="mut" x="{X0 - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>')
    for s in (0, 10000, 20000, 30000):
        g.append(f'<text class="mut" x="{X(s):.1f}" y="{Y1 + 20}" text-anchor="middle">{s:,}</text>')
    g.append(f'<text class="mut" x="{(X0 + X1) / 2}" y="{Y1 + 40}" text-anchor="middle">학습 걸음</text>')
    g.append(f'<text class="mut" x="{X0 - 50}" y="{Y0 - 12}">{ylabel}</text>')
    for k, (name, pts) in enumerate(series.items()):
        color = colors[k]
        line = " ".join(f"{X(s):.1f},{Y(v):.1f}" for s, v in pts)
        g.append(f'<polyline points="{line}" fill="none" style="stroke:{color}" stroke-width="2"/>')
        g.extend(f'<circle cx="{X(s):.1f}" cy="{Y(v):.1f}" r="2.5" style="fill:{color}"><title>{name}, {s:,}걸음: {v:.3f}</title></circle>' for s, v in pts)
        y = 44 + k * 26
        g.append(f'<line x1="466" x2="494" y1="{y - 4}" y2="{y - 4}" style="stroke:{color}" stroke-width="2"/><text x="502" y="{y}">{name}</text>')
    return f"""<figure class="fig-box fig-new"{SMALL}>
              <svg class="vf" viewBox="0 0 680 300" role="img" aria-labelledby="{tid}">
                <title id="{tid}">{title}</title>
                {"".join(g)}
              </svg>
              <figcaption>{caption}</figcaption>
            </figure>"""


def val_charts() -> str:
    a = _steps_chart("val-m-t", "meeting_b의 검증 Spk Acc, 마이크 수별 (같은 목소리 둘인 검증 장면)", "검증 Spk Acc (twin 장면)", VAL_BY_M,
                     [SPK[0], SPK[1], SPK[4], SPK[2]], 0.5, 1.0, (0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
                     "<code>meeting_b</code>를 학습하는 동안 2,000걸음마다 잰 검증 <code>Spk Acc</code>입니다(같은 목소리 둘이 다른 자리에 앉은 검증 장면). 마이크 2개 이상에서는 학습이 진행될수록 올라 0.95를 넘고, 마이크 하나에서는 0.8 아래에 머뭅니다. 검증 장면의 값이고 평가셋 점수(표 15.1)가 아닙니다.")
    b = _steps_chart("val-models-t", "회의 모델 다섯 개의 검증 Spk Acc (보통 검증 장면, M = 1~4 평균)", "검증 Spk Acc (easy 장면)", VAL_MODELS,
                     [LOSS_STYLE[k] for k in VAL_MODELS], 0.6, 1.0, (0.6, 0.7, 0.8, 0.9, 1.0),
                     "회의 모델 다섯 개의 검증 <code>Spk Acc</code>입니다(보통 검증 장면, M = 1~4를 같은 비중으로 평균). <code>meeting_b_nolevel</code>과 <code>meeting_voice</code>는 내려받아 둔 기록이 중간까지만 있습니다. 검증 장면의 값이고 평가셋 점수가 아닙니다.")
    return a + "\n" + b


# ---------------------------------------------------------------- inject


CARRY_CSS = """
.carry-fig { --c-space: #0c6c86; --c-voice: #96386b; --c-loss: #b23a1e; --c-ta: #8a5a00; --c-tb: #3e6f2a; --c-on: #ffffff; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) .carry-fig { --c-space: #5cc0dc; --c-voice: #e58fbd; --c-loss: #ff9275; --c-ta: #e0ac4c; --c-tb: #8fc873; --c-on: #10191e; } }
:root[data-theme="dark"] .carry-fig { --c-space: #5cc0dc; --c-voice: #e58fbd; --c-loss: #ff9275; --c-ta: #e0ac4c; --c-tb: #8fc873; --c-on: #10191e; }
.carry-fig .carry-scroll { overflow-x: auto; }
.carry-fig svg { display: block; inline-size: 100%; min-inline-size: 860px; block-size: auto; font-family: var(--font-sans); }
.carry-fig svg text { fill: var(--body); }
.carry-fig svg text.m { fill: var(--muted); }
.carry-fig svg text.cs { fill: var(--c-space); } .carry-fig svg text.cv { fill: var(--c-voice); }
.carry-fig svg text.cl { fill: var(--c-loss); } .carry-fig svg text.on { fill: var(--c-on); }
.carry-fig .b { fill: var(--bg); stroke: var(--muted); } .carry-fig .b.sp { stroke: var(--c-space); }
.carry-fig .b.vo { stroke: var(--c-voice); } .carry-fig .b.gt { stroke: var(--c-loss); }
.carry-fig .el { stroke: var(--c-loss); stroke-width: 1.5; stroke-dasharray: 6 4; fill: none; }
.carry-fig .fi { fill: var(--muted); } .carry-fig .fl { fill: var(--c-loss); }
.carry-fig .ws { stroke: var(--c-space); } .carry-fig .wv { stroke: var(--c-voice); }
.carry-fig .ds { fill: var(--c-space); } .carry-fig .dv { fill: var(--c-voice); } .carry-fig .do { fill: var(--ink); }
.carry-fig .mic { fill: var(--ink); } .carry-fig .ta { fill: var(--c-ta); } .carry-fig .tb { fill: var(--c-tb); }
.carry-fig .e { stroke: var(--muted); stroke-width: 1.5; fill: none; }
"""


ARCH_UI_CSS = """
details.arch-more { margin-block: 0.5rem; border: 1px solid var(--line); border-radius: 8px; background: var(--surface); }
details.arch-more > summary { cursor: pointer; padding: 0.6rem 0.9rem; font-weight: 600; color: var(--ink); }
details.arch-more > summary .sub-num { margin-inline-end: 0.5rem; color: var(--muted); }
details.arch-more[open] > summary { border-block-end: 1px solid var(--line); }
details.arch-more > :not(summary) { margin: 0.75rem; }
.mcards-legend { display: flex; flex-wrap: wrap; gap: 0.4rem 1rem; font-size: 0.85rem; color: var(--muted); margin-block: 0.5rem; }
.mcards-legend i { display: inline-block; inline-size: 0.9rem; block-size: 0.6rem; border-radius: 2px; margin-inline-end: 0.3rem; border: 1px solid #555; }
.mcards { display: grid; grid-template-columns: repeat(auto-fill, minmax(12.5rem, 1fr)); gap: 0.6rem; margin-block-end: 1rem; }
.mcard { display: grid; gap: 0.35rem; padding: 0.7rem 0.8rem; border: 1px solid var(--line); border-radius: 8px; background: var(--surface); color: var(--body); text-decoration: none; }
.mcard:hover { border-color: var(--accent); }
.mcard b { color: var(--ink); }
.mcard-glyph { inline-size: 100%; max-inline-size: 11.5rem; block-size: auto; }
.mcard-glyph rect { stroke: #555; stroke-width: 1; }
.mcard-line { font-size: 0.9rem; }
.mcard-meta { font-size: 0.8rem; color: var(--muted); }
.mcards .pos, .mcards-legend .pos { fill: #cfe8d5; background: #cfe8d5; }
.mcards .voi, .mcards-legend .voi { fill: #f6d3e0; background: #f6d3e0; }
.mcards .dec, .mcards-legend .dec { fill: #ded3f2; background: #ded3f2; }
.mcards .att, .mcards-legend .att { fill: #ffcfa8; background: #ffcfa8; }
.mcards .off { fill: none; stroke-dasharray: 3 2; opacity: 0.6; }
.arch svg .off { fill: none; stroke-dasharray: 3 2; }
"""


def carry() -> str:
    """The earlier proposed model (TAC + ECAPA + gated GRU), drawn once in docs/arch_static/proposed_carry.html."""
    src = (Path(__file__).parent / "docs" / "arch_static" / "proposed_carry.html").read_text(encoding="utf-8").strip()
    head = '<figure><h2>이전 모델 (proposed_carry / reset)</h2><div class="scroll">'
    assert src.startswith(head), "proposed_carry.html changed shape"
    src = src[len(head):]
    src = src.replace("<figcaption>", '<figcaption><strong>1단계 4번 Proposed(위 표)의 구조 (proposed_carry / reset).</strong> ', 1)
    return '<figure class="fig-box carry-fig"><div class="carry-scroll">' + src


# ---------------------------------------------------------------- overview: microphones in everyday devices, and the outer ear


def devices() -> str:
    """Three everyday devices with their microphones as red dots.  A sketch: places and counts differ by model."""
    def mic(x: float, y: float) -> str:
        return f'<circle cx="{x}" cy="{y}" r="7.5" class="ln mic-halo" style="opacity:.45"/><circle cx="{x}" cy="{y}" r="4" class="mic-on"/>'
    phone = ('<rect x="62" y="30" width="66" height="128" rx="11" class="device" stroke-width="1.5"/>'
             '<rect x="70" y="42" width="50" height="100" rx="3" class="box"/>' + mic(95, 36) + mic(95, 151) + mic(121, 60))
    tablet = ('<rect x="212" y="46" width="150" height="104" rx="9" class="device" stroke-width="1.5"/>'
              '<rect x="222" y="56" width="130" height="84" rx="3" class="box"/>' + mic(252, 51) + mic(322, 51) + mic(357, 98))
    laptop = ('<rect x="436" y="40" width="132" height="88" rx="6" class="device" stroke-width="1.5"/>'
              '<rect x="444" y="50" width="116" height="70" rx="2" class="box"/>'
              '<path d="M420 132 L584 132 L596 152 L408 152 Z" class="device" stroke-width="1.5"/>' + mic(486, 45) + mic(502, 45) + mic(518, 45))
    cx, cy, r = 670, 98, 52
    pod = (f'<circle cx="{cx}" cy="{cy}" r="{r}" class="device" stroke-width="1.5"/><circle cx="{cx}" cy="{cy}" r="24" class="box"/>'
           + "".join(mic(round(cx + (r - 11) * math.cos(math.radians(a)), 1), round(cy + (r - 11) * math.sin(math.radians(a)), 1)) for a in (45, 135, 225, 315)))
    names = ((95, "스마트폰"), (287, "태블릿"), (502, "노트북"))
    labels = "".join(f'<text class="ttl" x="{x}" y="186" text-anchor="middle">{n}</text>' for x, n in names)
    return f"""<figure class="fig-box fig-new">
              <svg class="vf" viewBox="0 0 640 214" role="img" aria-labelledby="dev-t">
                <title id="dev-t">일상 기기 세 가지와 그 안의 마이크 위치(개념도)</title>
                {phone}{tablet}{laptop}{labels}
                <circle cx="238" cy="205" r="4" class="mic-on"/><text class="mut" x="248" y="209">마이크 (기기마다 2개 이상)</text>
              </svg>
              <figcaption>빨간 점이 마이크입니다. 통화, 주변 소음 줄이기, 영상 녹음을 위해 한 기기에 여러 개가 들어갑니다. 위치와 개수는 기종마다 다르며, 그림은 개념도입니다.</figcaption>
            </figure>"""


def pinna() -> str:
    """Why two ears tell front from back: same arrival-time difference, different colouring by the outer ear.  A sketch, not measured HRTFs."""
    # (a) head from above: a source in front and its mirror image behind, about the line through the ears
    hx, hy, hr, d = 118, 122, 34, 92
    ang = math.radians(38)  # off the ear axis
    fx, fy = hx + d * math.cos(ang), hy - d * math.sin(ang)
    bx, by = fx, 2 * hy - fy  # mirror about the ear axis (y = hy): equal distance to each ear
    lx, rx = hx - hr, hx + hr
    assert abs(math.hypot(fx - lx, fy - hy) - math.hypot(bx - lx, by - hy)) < 1e-9 and abs(math.hypot(fx - rx, fy - hy) - math.hypot(bx - rx, by - hy)) < 1e-9
    head = (f'<line x1="{hx - 78}" y1="{hy}" x2="{hx + 112}" y2="{hy}" class="ln" stroke-dasharray="3 4"/>'
            f'<ellipse cx="{lx - 3}" cy="{hy}" rx="5" ry="10" class="device" stroke-width="1.3"/><ellipse cx="{rx + 3}" cy="{hy}" rx="5" ry="10" class="device" stroke-width="1.3"/>'
            f'<path d="M{hx - 7} {hy - hr + 2} L{hx} {hy - hr - 10} L{hx + 7} {hy - hr + 2} Z" class="device" stroke-width="1.3"/>'
            f'<circle cx="{hx}" cy="{hy}" r="{hr}" class="device" stroke-width="1.5"/>'
            f'<text class="mut" x="{hx}" y="{hy + 4}" text-anchor="middle">머리</text>')
    rays = "".join(f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex}" y2="{hy}" stroke-width="1.2" style="stroke:{c}" stroke-dasharray="{dash}"/>'
                   for sx, sy, c, dash in ((fx, fy, "var(--accent)", "none"), (bx, by, "var(--muted)", "5 4")) for ex in (lx - 3, rx + 3))
    src = (f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="7" style="fill:var(--accent)"/><text class="acc-text" x="{fx + 12:.1f}" y="{fy + 4:.1f}">앞</text>'
           f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="7" style="fill:var(--muted)"/><text x="{bx + 12:.1f}" y="{by + 4:.1f}">뒤</text>')
    # (b) the outer ear from the side, face to the left
    ear = ('<path d="M338 58 C380 48 404 82 396 124 C391 152 378 178 356 190 C343 197 334 189 336 176 C338 161 329 151 325 136 C318 110 312 68 338 58 Z" class="device" stroke-width="1.6"/>'
           '<path d="M342 74 C368 67 385 90 379 120 C376 141 367 158 355 168" class="ln2" stroke-width="1.4"/>'
           '<ellipse cx="350" cy="130" rx="11" ry="16" class="box"/><circle cx="347" cy="132" r="3.5" style="fill:var(--ink)"/>'
           '<line x1="262" y1="131" x2="330" y2="131" stroke-width="1.6" style="stroke:var(--accent)" marker-end="url(#ah-pin-a)"/>'
           '<text class="acc-text" x="262" y="122">앞에서</text><text class="mut" x="262" y="150">바로 들어옴</text>'
           '<line x1="462" y1="131" x2="404" y2="131" stroke-width="1.6" style="stroke:var(--muted)" stroke-dasharray="5 4" marker-end="url(#ah-pin)"/>'
           '<text x="428" y="122">뒤에서</text><text class="mut" x="412" y="150">귓바퀴에 가림</text>')
    # (c) two response curves over frequency, drawn by formula to show the idea
    x0, x1, yt, yb = 520, 740, 52, 184
    def X(f: float) -> float: return x0 + (x1 - x0) * math.log2(f) / 4.0          # 1..16 kHz
    def Y(g: float) -> float: return yt + (yb - yt) * (10.0 - g) / 40.0          # +10..-30 dB
    def front(f: float) -> float:
        u = math.log2(f)
        return 6.0 * math.exp(-((u - math.log2(3.5)) / 0.7) ** 2) - 18.0 * math.exp(-((u - math.log2(8.0)) / 0.18) ** 2)
    def back(f: float) -> float:
        u = math.log2(f)
        return -1.0 - 12.0 / (1.0 + math.exp(-(u - 2.0) * 3.0)) - 6.0 * math.exp(-((u - math.log2(11.0)) / 0.25) ** 2)
    fs = [2 ** (k / 30.0) for k in range(0, 121)]
    line = lambda fn: " ".join(f"{X(f):.1f},{Y(fn(f)):.1f}" for f in fs)  # noqa: E731
    ticks = "".join(f'<line x1="{X(f):.1f}" y1="{yb}" x2="{X(f):.1f}" y2="{yb + 4}" class="ln2"/><text class="mut" x="{X(f):.1f}" y="{yb + 17}" text-anchor="middle">{f}</text>' for f in (1, 2, 4, 8, 16))
    chart = (f'<line x1="{x0}" y1="{yt - 6}" x2="{x0}" y2="{yb}" class="ln2"/><line x1="{x0}" y1="{yb}" x2="{x1}" y2="{yb}" class="ln2"/>{ticks}'
             f'<text class="mut" x="{(x0 + x1) / 2}" y="{yb + 33}" text-anchor="middle">주파수 (kHz)</text>'
             f'<text class="mut" x="{x0 - 8}" y="{yt + 2}" text-anchor="end">큼</text><text class="mut" x="{x0 - 8}" y="{yb - 2}" text-anchor="end">작음</text>'
             f'<polyline points="{line(front)}" fill="none" stroke-width="2" style="stroke:var(--accent)"/>'
             f'<polyline points="{line(back)}" fill="none" stroke-width="2" stroke-dasharray="5 4" style="stroke:var(--muted)"/>'
             f'<text class="acc-text" x="{X(3.2):.1f}" y="{Y(front(3.5)) - 7:.1f}" text-anchor="middle">앞</text>'
             f'<text x="{X(5.2):.1f}" y="{Y(back(5.2)) + 17:.1f}" text-anchor="middle">뒤</text>')
    return f"""<figure class="fig-box fig-new">
              <svg class="vf" viewBox="0 0 760 232" role="img" aria-labelledby="pin-t">
                <title id="pin-t">앞과 뒤의 음원은 두 귀 도달 시간차가 같지만 귓바퀴가 고주파를 다르게 바꾼다(개념도)</title>
                <defs><marker id="ah-pin-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M2 1L8 5L2 9" fill="none" stroke="var(--accent)" stroke-width="1.5" stroke-linecap="round"/></marker>
                <marker id="ah-pin" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M2 1L8 5L2 9" fill="none" stroke="var(--muted)" stroke-width="1.5" stroke-linecap="round"/></marker></defs>
                <text class="ttl" x="118" y="20" text-anchor="middle">① 두 귀까지의 시간차는 같다</text>
                <text class="ttl" x="358" y="20" text-anchor="middle">② 귓바퀴가 방향마다 다르게 거른다</text>
                <text class="ttl" x="630" y="20" text-anchor="middle">③ 귀에 닿는 소리의 주파수별 크기</text>
                {head}{rays}{src}{ear}{chart}
              </svg>
              <figcaption>앞의 음원과 뒤의 음원은 두 귀를 잇는 선에 대해 대칭이어서 도달 시간차가 같습니다(①). 그래도 귓바퀴가 앞에서 온 소리와 뒤에서 온 소리의 높은 주파수를 다르게 바꾸므로(②, ③) 사람은 앞뒤를 가릅니다. 이 방향별 주파수 응답이 HRTF입니다. 곡선은 측정값이 아닌 개념도입니다. 무지향성 마이크에는 이런 거름이 없습니다.</figcaption>
            </figure>"""



REL_COLS = ("마이크 수가 달라도|한 모델", "위치 + 목소리", "화자 질의", "방향 출력", "전사까지")
# what each line of work is about, read off section 2.1 of the page (itself read from the abstracts); 2 = as an extension
REL_ROWS = (("마이크 수·순서에 매이지 않는 구조", "TAC · Horiguchi et al. [1][2]", (1, 0, 0, 0, 0)),
            ("공간 단서를 더한 화자 구분", "Cord-Landwehr et al. [3]", (0, 1, 0, 0, 0)),
            ("화자마다 질의 하나", "EEND-EDA · EEND-M2F [4][5]", (0, 0, 1, 0, 0)),
            ("방향과 전사를 함께", "Directional ASR [6]", (0, 0, 0, 1, 1)),
            ("기기 여러 대를 가상 마이크 배열로", "Yoshioka et al. [7]", (0, 0, 0, 0, 1)),
            ("이 과제", "가중치 하나로 M = 4 · 3 · 2 · 1, 2~6명 회의", (1, 1, 1, 1, 2)))


def related() -> str:
    """Dot grid: which topics each line of prior work is about, and this challenge in the last row."""
    x0, cw, y0, rh = 330, 84, 62, 38
    out = []
    for c, name in enumerate(REL_COLS):
        cx = x0 + cw * c + cw / 2
        for k, part in enumerate(name.split("|")):
            out.append(f'<text class="ttl" x="{cx}" y="{24 + 16 * k + (8 if "|" not in name else 0)}" text-anchor="middle" style="font-size:12.5px">{part}</text>')
    for r, (name, who, cells) in enumerate(REL_ROWS):
        y = y0 + rh * r
        ours = r == len(REL_ROWS) - 1
        if ours:
            out.append(f'<rect x="8" y="{y + 2}" width="{x0 + cw * len(REL_COLS) - 4}" height="{rh - 2}" rx="6" class="acc-box"/>')
        else:
            out.append(f'<line x1="12" y1="{y + rh}" x2="{x0 + cw * len(REL_COLS)}" y2="{y + rh}" class="ln"/>')
        out.append(f'<text class="{"acc-text" if ours else "ttl"}" x="18" y="{y + 17}">{name}</text><text class="mut" x="18" y="{y + 32}">{who}</text>')
        for c, v in enumerate(cells):
            cx, cy = x0 + cw * c + cw / 2, y + rh / 2 + 1
            fill = "var(--accent)" if ours else "var(--ink)"
            if v == 1:
                out.append(f'<circle cx="{cx}" cy="{cy}" r="7" style="fill:{fill}"/>')
            elif v == 2:
                out.append(f'<circle cx="{cx}" cy="{cy}" r="6.2" fill="none" stroke-width="2" style="stroke:{fill}"/><circle cx="{cx}" cy="{cy}" r="2.6" style="fill:{fill}"/>')
            else:
                out.append(f'<circle cx="{cx}" cy="{cy}" r="2" style="fill:var(--faint)"/>')
    h = y0 + rh * len(REL_ROWS)
    lx = 18
    legend = (f'<circle cx="{lx + 6}" cy="{h + 20}" r="6" style="fill:var(--ink)"/><text class="mut" x="{lx + 18}" y="{h + 24}">2.1절에 적은 그 연구의 초점</text>'
              f'<circle cx="{lx + 232}" cy="{h + 20}" r="5.4" fill="none" stroke-width="2" style="stroke:var(--accent)"/><circle cx="{lx + 232}" cy="{h + 20}" r="2.4" style="fill:var(--accent)"/>'
              f'<text class="mut" x="{lx + 244}" y="{h + 24}">확장으로 다룸</text>')
    return f"""<figure class="fig-box fig-new">
              <svg class="vf" viewBox="0 0 760 {h + 36}" role="img" aria-labelledby="rel-t">
                <title id="rel-t">선행 연구 갈래와 이 과제가 다루는 범위를 견준 격자</title>
                {"".join(out)}{legend}
              </svg>
              <figcaption>선행 연구 갈래마다 2.1절에 적은 초점에 점을 찍고, 맨 아래 줄에 이 과제의 설정을 두었습니다. 점이 없는 칸은 그 연구가 다루지 않았다는 뜻이 아니라 초록에서 초점으로 확인하지 않았다는 뜻입니다.</figcaption>
            </figure>"""



REL_GAIN = ((3, 14.8), (5, 20.3), (7, 22.4))  # Yoshioka et al. [7]: relative SAWER gain over one device, as quoted in section 2.1


def related_lines() -> list[str]:
    """Six small scenes, one per line of prior work in section 2.1.  Sketches, except the three bars of panel 5."""
    W, H = 250, 138
    def seg(x, y, w, c):  # noqa: ANN001, ANN202
        return f'<rect x="{x}" y="{y}" width="{w}" height="9" rx="2" style="fill:{c}"/>'
    def mic(x, y, on=True):  # noqa: ANN001, ANN202
        return f'<circle cx="{x}" cy="{y}" r="4.5" class="{"mic-on" if on else "mic-off"}"/>'
    def ar(x1, y1, x2, y2):  # noqa: ANN001, ANN202
        return arrow(x1, y1, x2, y2, "rl")
    def wav(x, y, c, k):  # noqa: ANN001, ANN202
        pts = " ".join(f"{x + i * 3},{y + (5 + 3 * ((i * k) % 3)) * (1 if i % 2 else -1):.0f}" for i in range(17))
        return f'<polyline points="{pts}" fill="none" stroke-width="1.6" style="stroke:{c}"/>'

    def p1(ox, oy):  # one model for any number of microphones
        out = ""
        for r, ons in enumerate(((1, 1, 1, 1), (1, 1, 0, 0))):
            y = oy + 58 + 42 * r
            out += f'<text class="mut" x="{ox + 12}" y="{y - 12}">M = {sum(ons)}</text>' + "".join(mic(ox + 18 + 17 * i, y, bool(v)) for i, v in enumerate(ons)) + ar(ox + 84, y, ox + 108, y)
        out += f'<rect x="{ox + 110}" y="{oy + 40}" width="62" height="78" rx="6" class="acc-box"/><text class="acc-text" x="{ox + 141}" y="{oy + 76}" text-anchor="middle">같은</text><text class="acc-text" x="{ox + 141}" y="{oy + 92}" text-anchor="middle">모델</text>'
        out += ar(ox + 174, oy + 79, ox + 194, oy + 79) + seg(ox + 198, oy + 68, 24, SPK[0]) + seg(ox + 224, oy + 68, 14, "var(--line)") + seg(ox + 198, oy + 82, 10, "var(--line)") + seg(ox + 210, oy + 82, 28, SPK[1])
        return out

    def p2(ox, oy):  # where and whose voice, together
        dx, dy = ox + 58, oy + 108
        out = f'<rect x="{dx - 12}" y="{dy - 5}" width="24" height="10" rx="3" class="device"/>' + mic(dx - 6, dy, True).replace('r="4.5"', 'r="2.5"') + mic(dx + 6, dy, True).replace('r="4.5"', 'r="2.5"')
        for k, (px, py) in enumerate(((ox + 24, oy + 52), (ox + 94, oy + 52))):
            out += f'<line x1="{dx}" y1="{dy - 6}" x2="{px}" y2="{py + 12}" stroke-width="1.4" stroke-dasharray="4 3" style="stroke:{SPK[k]}"/>' + person(px, py, SPK[k], LETTERS[k], 0.8)
        out += f'<text class="mut" x="{dx}" y="{oy + 132}" text-anchor="middle">방향</text><text class="ttl" x="{ox + 124}" y="{oy + 84}" text-anchor="middle">+</text>'
        out += wav(ox + 146, oy + 62, SPK[0], 1) + wav(ox + 146, oy + 92, SPK[1], 2) + f'<text class="mut" x="{ox + 170}" y="{oy + 132}" text-anchor="middle">목소리</text>'
        return out

    def p3(ox, oy):  # one query per talker
        out, spans = "", (((0, 46), (96, 30)), ((40, 62),), ((108, 44),))
        for k, sp in enumerate(spans):
            y = oy + 50 + 26 * k
            out += f'<circle cx="{ox + 24}" cy="{y}" r="8" style="fill:{SPK[k]}"/><text class="on-color" x="{ox + 24}" y="{y + 3.5}" text-anchor="middle">Q</text>' + ar(ox + 36, y, ox + 58, y)
            out += f'<rect x="{ox + 62}" y="{y - 4.5}" width="172" height="9" rx="2" class="box"/>' + "".join(seg(ox + 62 + a, y - 4.5, w, SPK[k]) for a, w in sp)
        return out + f'<text class="mut" x="{ox + 148}" y="{oy + 132}" text-anchor="middle">질의마다 그 화자가 말한 구간</text>'

    def p4(ox, oy):  # direction as the hidden step towards the words
        dx, dy = ox + 34, oy + 100
        a = math.radians(48)
        px, py = dx + 62 * math.cos(a), dy - 62 * math.sin(a)
        arc = f'M{dx + 26} {dy} A26 26 0 0 0 {dx + 26 * math.cos(a):.1f} {dy - 26 * math.sin(a):.1f}'
        out = (f'<line x1="{dx}" y1="{dy}" x2="{dx + 70}" y2="{dy}" class="ln" stroke-dasharray="3 3"/><line x1="{dx}" y1="{dy}" x2="{px - 9:.1f}" y2="{py + 10:.1f}" stroke-width="1.4" style="stroke:{SPK[0]}"/>'
               f'<path d="{arc}" class="ln2" fill="none"/><text class="ttl" x="{dx + 36}" y="{dy - 10}">θ</text>' + mic(dx, dy) + person(px, py - 4, SPK[0], "A", 0.8))
        out += ar(ox + 112, oy + 80, ox + 138, oy + 80)
        out += f'<rect x="{ox + 142}" y="{oy + 50}" width="92" height="60" rx="6" class="box"/>' + "".join(f'<line x1="{ox + 152}" y1="{oy + 66 + 14 * i}" x2="{ox + 152 + w}" y2="{oy + 66 + 14 * i}" class="ink-stroke" stroke-width="2.4" stroke-linecap="round"/>' for i, w in enumerate((70, 54, 62)))
        return out + f'<text class="mut" x="{ox + 188}" y="{oy + 132}" text-anchor="middle">전사 손실만으로 학습</text><text class="mut" x="{ox + 62}" y="{oy + 132}" text-anchor="middle">방위</text>'

    def p5(ox, oy):  # more devices, larger gain (numbers from the abstract)
        base, out = oy + 108, f'<line x1="{ox + 60}" y1="{oy + 108}" x2="{ox + 232}" y2="{oy + 108}" class="ln2"/>'
        for i, (n, g) in enumerate(REL_GAIN):
            x, h = ox + 76 + 54 * i, g * 2.6
            out += (f'<rect x="{x}" y="{base - h:.1f}" width="30" height="{h:.1f}" rx="2" style="fill:var(--accent)"/><text class="ttl" x="{x + 15}" y="{base - h - 5:.1f}" text-anchor="middle" style="font-size:12px">{g}%</text>'
                    f'<text class="mut" x="{x + 15}" y="{base + 15}" text-anchor="middle">{n}개</text>')
        return out + f'<text class="mut" x="{ox + 12}" y="{oy + 62}">기기 1개</text><text class="mut" x="{ox + 12}" y="{oy + 78}">대비 이득</text>'

    def p6(ox, oy):  # LLM systems fall off with more talkers; a sketch of the abstract's statement
        x0, x1, yb, yt = ox + 40, ox + 228, oy + 108, oy + 40
        llm = " ".join(f"{x0 + (x1 - x0) * i / 4:.0f},{yb - 10 - (yb - yt - 14) * (i / 4) ** 1.6:.0f}" for i in range(5))
        mod = " ".join(f"{x0 + (x1 - x0) * i / 4:.0f},{yb - 10 - 20 * i / 4:.0f}" for i in range(5))
        return (f'<line x1="{x0}" y1="{yt - 6}" x2="{x0}" y2="{yb}" class="ln2"/><line x1="{x0}" y1="{yb}" x2="{x1 + 4}" y2="{yb}" class="ln2"/>'
                f'<polyline points="{llm}" fill="none" stroke-width="2" style="stroke:var(--accent)"/><polyline points="{mod}" fill="none" stroke-width="2" stroke-dasharray="5 4" style="stroke:var(--muted)"/>'
                f'<text class="acc-text" x="{x1 - 34}" y="{yt + 4}" text-anchor="end">LLM 기반</text><text x="{x1}" y="{yb - 7}" text-anchor="end">모듈형</text>'
                f'<text class="mut" x="{x0 + 4}" y="{yb + 15}">2명</text><text class="mut" x="{x1}" y="{yb + 15}" text-anchor="end">화자 수 · 겹침 ↑</text>'
                f'<text class="mut" x="{x0 - 6}" y="{yt + 4}" text-anchor="end">오류</text>')

    panels = (("마이크 수가 달라도 한 모델: 마이크 4개와 2개가 같은 모델로 들어간다", p1), ("위치와 목소리를 함께: 방향 단서와 목소리 단서", p2),
              ("화자마다 질의 하나: 질의마다 그 화자가 말한 구간", p3), ("방향과 전사를 함께: 방위를 거쳐 글자가 나온다", p4),
              ("마이크 수에 따른 이득: 기기 3·5·7개의 상대 이득(논문 값)", p5), ("LLM 기반과 모듈형: 화자 수와 겹침이 늘 때의 오류(개념도)", p6))
    return [f'''<svg class="vf rel-pic" viewBox="0 26 {W - 6} {H - 22}" role="img" aria-label="{name}">{arrow_defs("rl" + str(i))}{fn(0, 0).replace("url(#ah-rl)", f"url(#ah-rl{i})")}</svg>'''
            for i, (name, fn) in enumerate(panels)]



def put(html: str, name: str, body: str, anchor: str, before: bool = True, replace_div_from: str | None = None) -> str:
    start, end = f"<!-- fig:{name} -->", f"<!-- /fig:{name} -->"
    block = f"{start}\n{body}\n{end}"
    if start in html:
        a, b = html.index(start), html.index(end) + len(end)
        return html[:a] + block + html[b:]
    if replace_div_from:
        a = html.index(replace_div_from)
        depth, k = 0, a
        while True:
            o, c = html.find("<div", k), html.find("</div>", k)
            if o != -1 and o < c:
                depth += 1
                k = o + 4
            else:
                depth -= 1
                k = c + 6
                if depth == 0:
                    break
        return html[:a] + block + html[k:]
    i = html.index(anchor)
    if not before:
        i += len(anchor)
    return html[:i] + block + "\n" + html[i:]


def inject(html: str) -> str:
    html = put(html, "scenario", scenario(), '<section class="chapter-section" id="ov-main"')
    html = put(html, "task-io", task_io(), "", replace_div_from='<div class="pipeline-fig" role="group" aria-label="2~6명 회의 화자 구분과 전사의 입출력">')
    for name, fn, hid in (("devices", devices, 'id="ov-ambiguity"'), ("pinna", pinna, 'id="ov-physics"')):
        if f"<!-- fig:{name} -->" not in html:
            k = html.index("</p>", html.index(hid)) + len("</p>")
            html = html[:k] + f"\n<!-- fig:{name} -->\n<!-- /fig:{name} -->" + html[k:]
        html = put(html, name, fn(), "")
    if "<!-- fig:related -->" not in html:
        k = html.rindex("<p", 0, html.index("2.1절의 요약은"))
        html = html[:k] + "<!-- fig:related -->\n<!-- /fig:related -->\n            " + html[k:]
    html = put(html, "related", related(), "")
    for i, svg in enumerate(related_lines(), 1):
        html = put(html, f"rel-{i}", svg, "")
    html = put(html, "scoring", scoring(), '<div tabindex="0" role="region" aria-labelledby="cap-hard-metrics"')
    p = html.index("<h4>1. 마이크 2개의 거울상 자리")
    end_p = html.index("</p>", p) + len("</p>")
    if "<!-- fig:mirror -->" not in html:
        html = html[:end_p] + "\n<!-- fig:mirror -->\n<!-- /fig:mirror -->" + html[end_p:]
    html = put(html, "mirror", mirror(), "")
    s = html.index('<section class="chapter-section" id="data-splits">')
    lead_end = html.index("</p>", s) + len("</p>")
    if "<!-- fig:data-flow -->" not in html:
        html = html[:lead_end] + "\n<!-- fig:data-flow -->\n<!-- /fig:data-flow -->" + html[lead_end:]
    html = put(html, "data-flow", data_flow(), "")
    html = put(html, "drop", drop(), "", replace_div_from='<div class="manim-studio"') if '<div class="manim-studio"' in html else put(html, "drop", drop(), "")
    html = put(html, "eval-sets", eval_sets(), '<div tabindex="0" role="region" aria-labelledby="cap-hard"')
    html = put(html, "chart", chart(), '<div tabindex="0" role="region" aria-labelledby="cap-hard-res"')
    html = put(html, "wer-chart", wer_chart(), '<div tabindex="0" role="region" aria-labelledby="cap-wer-res"')
    if "<!-- fig:lb-both -->" in html:
        html = put(html, "lb-both", lb_both(), "")
    html = put(html, "loss", loss_chart(), "<!-- ARCH:meeting -->")
    html = put(html, "val-curves", val_charts(), "<!-- ARCH:meeting -->")
    # the stage-1 model is drawn under the stage-1 systems (14.3), where its "4. Proposed" row is
    if "<!-- fig:carry -->" in html:
        a, b = html.index("<!-- fig:carry -->"), html.index("<!-- /fig:carry -->") + len("<!-- /fig:carry -->")
        if a < html.index('aria-labelledby="cap-s1-systems"'):
            html = html[:a].rstrip(" \n") + html[b:]
    s2 = html.index('aria-labelledby="cap-s1-systems"')
    tbl_end = html.index("</div>", html.index("</table>", s2)) + len("</div>")
    if "<!-- fig:carry -->" not in html:
        html = html[:tbl_end] + "\n<!-- fig:carry -->\n<!-- /fig:carry -->" + html[tbl_end:]
    html = put(html, "carry", carry(), "")
    # styles and script
    if "/* fig-css */" in html:
        a, b = html.index("/* fig-css */"), html.index("/* /fig-css */") + len("/* /fig-css */")
        html = html[:a] + "/* fig-css */" + CSS + CARRY_CSS + ARCH_UI_CSS + "/* /fig-css */" + html[b:]
    else:
        i = html.index("</style>")
        html = html[:i] + "/* fig-css */" + CSS + CARRY_CSS + ARCH_UI_CSS + "/* /fig-css */\n" + html[i:]
    js = "<!-- fig-js --><script>" + SCENE_JS + TIO_JS + MIR_JS + DROP_JS + ROOM_JS + "</script><!-- /fig-js -->"
    if "<!-- fig-js -->" in html:
        a, b = html.index("<!-- fig-js -->"), html.index("<!-- /fig-js -->") + len("<!-- /fig-js -->")
        html = html[:a] + js + html[b:]
    else:
        i = html.rindex("</body>")
        html = html[:i] + js + "\n" + html[i:]
    return html


def main(argv: list[str]) -> int:
    for page in argv:
        p = Path(page)
        p.write_text(inject(p.read_text(encoding="utf-8")), encoding="utf-8")
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
