"""통합 노트북 notebooks/vcsasr.ipynb를 만든다.

통합 노트북은 작업 하나를 고르면, 저장소에 있는 그 작업의 노트북(아래 NOTEBOOKS)을 내려받아
설정 셀(@param이 있는 첫 코드 셀)의 값만 바꿔 끼우고 모든 코드 셀을 같은 커널에서 차례로 실행한다.
학습·채점 코드는 각 노트북 그대로이므로 결과와 체크포인트 지문이 바뀌지 않는다.

각 노트북의 선택지(JOB, CONFIG 등)가 바뀌면 이 스크립트를 다시 돌린다:
    python3 notebooks/make_vcsasr_notebook.py
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (노트북, 설명, 작업을 고르는 변수). 변수가 None이면 고를 것 없이 노트북 전체를 돈다.
NOTEBOOKS = [
    ("datasets", "데이터셋 만들기 (학습 장면·검증셋·eval-hard)", "DATASET"),
    ("meeting", "회의 모델 학습·화자 구분 채점·전사(cpWER)", "CONFIG"),
    ("meeting_a100", "A100: meeting_h · C2 · C3 · meeting_x/m 학습, C2·C3 채점", "JOB"),
    ("demo", "웹페이지 16장 회의 데모 만들기 (demo.json)", None),
    ("sasr_a100", "SASR: 분리기 + 경량 전사 백본 3종 학습·채점", "JOB"),
    ("reproduce", "1단계: 채점기와 사전 측정 재현 (CPU)", None),
    ("train_template", "1단계: 제안 귀속 모델·Track A 학습", "CONFIG"),
    ("benchmark", "1단계: eval-t2 본 평가와 Track B", "SYSTEMS"),
    ("track_c", "1단계: Track C", "CONFIG"),
]

# 선택지 밖의 자주 쓰는 조합: (표시 이름, 노트북, 바꿀 값)
EXTRA_TASKS = [
    ("meeting / score + 전사(cpWER)", "meeting", {"CONFIG": "score", "RUN_ASR": True}),
    ("meeting / score + 공개 모델(Nemotron·MOSS)", "meeting", {"CONFIG": "score", "RUN_BASELINES": True}),
]

SHARED = ["STORAGE_BACKEND", "DRIVE_SECRET", "BRANCH", "COMMIT"]


def settings_cell(nb: dict) -> str | None:
    for c in nb["cells"]:
        if c["cell_type"] == "code" and "@param" in "".join(c["source"]):
            return "".join(c["source"])
    return None


def options(src: str, var: str) -> list[str]:
    m = re.search(rf"^{var}\b[^=\n]*=.*?# @param (\[.*\])\s*$", src, re.M)
    if not m:
        raise SystemExit(f"{var}의 선택지를 찾지 못했다")
    return [str(v) for v in ast.literal_eval(m.group(1))]


def tasks() -> list[tuple[str, str, dict]]:
    out: list[tuple[str, str, dict]] = []
    for name, _, var in NOTEBOOKS:
        nb = json.loads((HERE / f"{name}.ipynb").read_text(encoding="utf-8"))
        if var is None:
            out.append((name, name, {}))
            continue
        for v in options(settings_cell(nb) or "", var):
            out.append((f"{name} / {v}", name, {var: v}))
        if name == "meeting":
            out += [t for t in EXTRA_TASKS if t[1] == "meeting"]
    return out


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


RUNNER = r'''
import ast, json, re, subprocess
from pathlib import Path

LAUNCH_DIR = "/content/vcsasr-launcher"  # 노트북 파일만 받는 곳. 각 작업은 자기 저장소 폴더를 따로 받는다.


def git(*args: str) -> None:
    subprocess.run(["git", *args], check=True)


if not Path(LAUNCH_DIR, ".git").is_dir():
    git("clone", "--depth", "1", "-b", BRANCH, REPO_URL, LAUNCH_DIR)
git("-C", LAUNCH_DIR, "fetch", "--depth", "1", "origin", COMMIT or BRANCH)
git("-C", LAUNCH_DIR, "checkout", "-q", "FETCH_HEAD")


def _vcsasr_run() -> None:
    """고른 노트북을 실행한다. 함수 안에 두어, 실행하는 노트북의 변수가 이 셀의 변수를 덮지 않게 한다."""
    notebook, preset = TASKS[TASK]
    values = dict(preset)
    for key in SHARED:
        values.setdefault(key, globals()[key])
    for part in filter(None, (p.strip() for p in SET.replace("\n", ";").split(";"))):
        key, _, raw = part.partition("=")
        try:
            values[key.strip()] = ast.literal_eval(raw.strip())
        except (ValueError, SyntaxError):
            raise ValueError(f"SET의 '{part}': 값은 파이썬 값으로 씁니다. 예: CONFIG=\"score\"; RUN_ASR=True") from None

    nb = json.loads(Path(LAUNCH_DIR, "notebooks", f"{notebook}.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    at = next((i for i, s in enumerate(cells) if "@param" in s), None)
    if at is not None:
        src, unknown = cells[at], []
        for key, value in values.items():
            pattern = re.compile(rf"^{re.escape(key)}\b(\s*:[^=\n]*)?\s*=.*$", re.M)
            if not pattern.search(src):
                if key not in SHARED:
                    unknown.append(key)
                continue
            src = pattern.sub(lambda m: f"{key}{m.group(1) or ''} = {value!r}  # 통합 노트북에서 정함", src, count=1)
        if unknown:
            raise KeyError(f"{notebook}.ipynb의 설정 셀에 없는 이름: {unknown}")
        cells[at] = src
    elif values.keys() - set(SHARED):
        raise KeyError(f"{notebook}.ipynb에는 바꿀 설정이 없습니다")

    shown = {k: v for k, v in values.items() if k != "DRIVE_SECRET"}
    print(f"작업: {TASK}  →  notebooks/{notebook}.ipynb ({len(cells)}개 코드 셀) {shown}", flush=True)
    ip = get_ipython()
    for i, src in enumerate(cells, 1):
        print(f"\n━━━━━━━━ {notebook}.ipynb 코드 셀 {i}/{len(cells)} ━━━━━━━━", flush=True)
        exec(compile(ip.transform_cell(src), f"<{notebook}.ipynb 코드 셀 {i}>", "exec"), ip.user_ns)
    print(f"\n끝: {TASK}")


_vcsasr_run()
'''


def build() -> dict:
    ts = tasks()
    labels = [t[0] for t in ts]
    table = "\n".join(f"| `{name}` | {desc} | " + (f"`{var}`" if var else "–") + " |" for name, desc, var in NOTEBOOKS)
    head = f"""
# VC-SASR 통합 노트북

이 노트북 하나로 저장소의 모든 실험(데이터셋, 회의 모델, A100 모델, SASR, 1단계)을 돌립니다. **`TASK` 하나를 고르고 모두 실행**하면 됩니다.

`TASK`는 `노트북 / 작업` 꼴입니다. 고른 노트북을 저장소에서 받아, 설정 셀의 값만 바꾼 뒤 그 노트북의 코드 셀을 같은 순서로 실행합니다. 학습·채점 코드는 각 노트북 그대로라 결과는 그 노트북을 직접 돌린 것과 같습니다.

| 노트북 | 하는 일 | `TASK`의 `/` 뒤 |
|---|---|---|
{table}

- 작업마다 필요한 GPU와 자세한 설명은 각 노트북 첫 칸에 있습니다(`notebooks/<이름>.ipynb`).
- 고른 노트북의 다른 설정은 `SET`에 `이름=값`을 `;`로 이어 씁니다. 예: `ASR_SESSIONS=10; RUN_TRAIN=False`. 없는 이름이면 멈춥니다.
- 개인 Drive 백업(`STORAGE_BACKEND`, `DRIVE_SECRET`)과 `BRANCH` · `COMMIT`은 아래 값이 고른 노트북에 그대로 들어갑니다.
- **런타임 하나에 작업 하나**를 권합니다. 다른 작업으로 바꿀 때는 런타임을 다시 시작하세요(변수가 섞이지 않게).
- 끊기면 다시 모두 실행합니다. 각 노트북이 Drive 백업에서 이어 갑니다.
"""
    form = f"""
TASK = {labels[0]!r}  # @param {json.dumps(labels, ensure_ascii=False)}
# 고른 노트북의 다른 설정. 예: ASR_SESSIONS=10; RUN_TRAIN=False
SET = ""  # @param {{type:"string"}}
STORAGE_BACKEND = "drive_api"  # @param ["drive_api", "mounted_drive"]
DRIVE_SECRET = "DRIVE_AUTH"  # @param {{type:"string"}}
BRANCH = "main"  # @param {{type:"string"}}
COMMIT = ""  # @param {{type:"string"}}

REPO_URL = "https://github.com/hd1534/variable-channel-spatial-asr.git"
SHARED = {SHARED!r}
TASKS = {{
""" + "".join(f"    {label!r}: ({nb!r}, {preset!r}),\n" for label, nb, preset in ts) + "}\n"
    return {
        "cells": [md(head), md("## 1. 작업 고르기"), code(form), md("## 2. 실행"), code(RUNNER)],
        "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                     "kernelspec": {"display_name": "Python 3", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 0,
    }


if __name__ == "__main__":
    out = HERE / "vcsasr.ipynb"
    out.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(tasks())} tasks)")
