# 벤치마크 모델 목록 (2026-12-01, 2단계 행은 2026-12-03 갱신)

2단계 모델(meeting, C2·C3·C4)의 구조·검증 값·남은 일은 [overview.md](overview.md)에 모았다.

지금까지 만든 모델과 비교군을 벤치에 다시 올릴 수 있게 정리했다. 점수를 적을 때는 **관측 범위**(causal / full_audio)와 **평가셋**을 함께 적는다.

## 1. 한눈에

| 이름 | 종류 | 관측 | 학습 | `eval-t2` 실행 | `eval-hard`(2~6명, 60초) |
|---|---|---|---|---|---|
| `voice_only` | ECAPA + 온라인 군집 | causal | 없음 | 완료 | 안 됨 |
| `space_only` | SRP-PHAT + 온라인 군집 | causal | 없음 | 완료 | 안 됨 |
| `naive_fusion` | 위 둘의 고정 가중 합 | causal | 없음 | 완료 | 안 됨 |
| `proposed_carry` | TAC + GRU(상태 유지) + ECAPA + 게이트 | causal | 완료 | 완료 | 안 됨 |
| `proposed_reset` | 같은 구조, 청크마다 초기화 | causal | 완료 | 완료 | 안 됨 |
| `proposed_carry_nodrop` | 4채널 고정 학습 대조군 | causal | 완료 | 완료 | 안 됨 |
| `track_a` | 처음부터 학습한 Conformer | causal + full_audio | 완료 | **아직** | 안 됨 |
| `track_a_spatial` | Track A에서 Log-Mel 제외 | causal + full_audio | **16,100 / 20,000** | 아직 | 안 됨 |
| `track_c`, `track_c_mono` | Qwen3-ASR + 공간 어댑터 + LoRA | full_audio | **학습 전** | 아직 | 안 됨 |
| `meeting_b` / `meeting_b12` / `meeting_b_nolevel` / `meeting_h` (`_a`, `_c`) | 위치·목소리 토큰 + 화자 질의(어텐션, 약 1,088만). `nolevel`은 마이크 절대 크기를 뺀 버전. `b12`는 마이크 1·2개만 학습 | full_audio | b·b12·h 30,000걸음 완료, nolevel 22,650에서 이어 학습 중, `_a`·`_c` 안 돌림 | 안 됨 | `eval_hard.py model`, **아직** |
| `meeting_voice` | 위 구조에서 위치를 뺀 대조군 | full_audio | 20,200에서 이어 학습 중 | 안 됨 | `eval_hard.py model`, **아직** |
| `meeting_h_big` | `meeting_h`에서 이어 데이터·방·점 소음을 늘림 | full_audio | **학습 전** | 안 됨 | `eval_hard.py model`, 아직 |
| `c2` / `c3` | 화자 행마다 그 화자 말만 적는 Qwen3-ASR-1.7B(LoRA + 상태별 변환), C3는 행끼리 어텐션. 마이크 1개 | full_audio | 6,000걸음 완료 | 안 됨 | `JOB="eval"`, **아직** |
| `c4` | C2를 얼리고 마이크 쌍을 읽는 SpaceMix만 학습. 마이크 1~4개 | full_audio | **학습 전** | 안 됨 | `JOB="eval"`, 아직 |
| `offline-voice` | ECAPA + 전체 군집 | full_audio | 없음 | 직접 계산만 | `eval_hard.py` |
| `offline-space` | SRP-PHAT + 전체 군집 | full_audio | 없음 | 직접 계산만 | `eval_hard.py` |
| `offline-fusion` | 위 둘 같은 비중 | full_audio | 없음 | 안 함 | `eval_hard.py` |
| `nemotron` | Nemotron-3-Diarization + Qwen3-ASR | full_audio | 공개 모델 | 완료 | `meeting.ipynb` |
| `moss` | MOSS-Transcribe-Diarize | full_audio | 공개 모델 | 완료 | `meeting.ipynb` |
| `vibevoice` | VibeVoice-ASR | full_audio | 공개 모델 | 완료 | `meeting.ipynb` |

- **"안 됨"**: 모델이 20초(80칸) 격자에 묶여 있거나 60초용 연결이 없다.
- 주 조건·정지 조건을 빼면 `baselines/`의 사전 측정 베이스라인 2종은 단일 화자 `eval-dev`용이라 이 표에 넣지 않는다.

## 2. 우리 모델

저장 위치는 Drive 백업의 `runs/<이름>/`이고, 이 맥에는 `runs/exported-colab-results/runs/<이름>/`에 내려받았다(Git 제외). 모두 NVIDIA L4에서 학습했고 `commit`은 `summary.json`의 기록이다.

| 이름 | 설정 | 지문 | 최고 걸음 | `best.pt` SHA-256 앞 12자 | 커밋 |
|---|---|---|---|---|---|
| `voice_only` | [json](../configs/voice_only.json) | `74301b9e7240afcb` | — | — | `8069bd7` |
| `space_only` | [json](../configs/space_only.json) | `f23149c2a203be63` | — | — | `8069bd7` |
| `naive_fusion` | [json](../configs/naive_fusion.json) | `363c7f6b63d3e07b` | — | — | `8069bd7` |
| `proposed_carry` | [json](../configs/proposed_carry.json) | `0776073f4e8d6641` | 20,000 | `1252a3b2ebf0` | `8069bd7`, `d2a72a5` |
| `proposed_reset` | [json](../configs/proposed_reset.json) | `6f295fab25c08744` | 15,000 | `1c637e6c8384` | `8069bd7`, `d2a72a5` |
| `proposed_carry_nodrop` | [json](../configs/proposed_carry_nodrop.json) | `86aaa681cab5cbd9` | 13,000 | `587cd5ee111c` | `8069bd7`, `d2a72a5` |
| `track_a` | [json](../configs/track_a.json) | `df9a41ab36003534` | 2,000 | `d1d39f3605bc` | `d2a72a5` |
| `track_a_spatial` | [json](../configs/track_a_spatial.json) | `eee5cf214e2a4e22` | 미완 | `7adbf300db75` | — |

- 제안 모델의 변형은 `full`(학습한 게이트), `fixed_gate`(M별 고정 가중치), `learned_space`(공간 경로만)다. **대표값은 `fixed_gate`와 `full`을 함께 적는다.** 학습한 파라미터는 약 239만 개(공간 입력 20만, TAC 133만, GRU 79만, 게이트 3.5만 등)이고 ECAPA는 동결이다.
- `track_a`의 변형은 `full`(causal)과 `full_context`(full_audio)다.

### 본 평가 점수 (공식 채점기, Spk Acc, M = 4 / 3 / 2 / 1)

| 이름 | 주 조건 `eval-t2` | 정지 조건 `eval-t2-static` |
|---|---|---|
| `voice_only` | 0.812 / 0.812 / 0.812 / 0.812 | 0.850 / 0.850 / 0.850 / 0.848 |
| `space_only` | 0.869 / 0.840 / 0.800 / 0.659 | 0.954 / 0.950 / 0.935 / 0.659 |
| `naive_fusion` | 0.866 / 0.848 / 0.821 / 0.812 | 0.963 / 0.952 / 0.932 / 0.848 |
| `proposed_carry` `full` | 0.853 / 0.854 / 0.837 / 0.812 | 0.842 / 0.875 / 0.873 / 0.848 |
| `proposed_carry` `fixed_gate` | 0.885 / 0.891 / 0.880 / 0.812 | 0.881 / 0.889 / 0.901 / 0.848 |
| `proposed_reset` `full` | 0.879 / 0.855 / 0.842 / 0.812 | 0.928 / 0.912 / 0.919 / 0.848 |
| `proposed_reset` `fixed_gate` | 0.883 / 0.862 / 0.851 / 0.812 | 0.941 / 0.914 / 0.902 / 0.848 |
| `proposed_carry_nodrop` `full` | 0.862 / 0.841 / 0.792 / 0.812 | 0.884 / 0.874 / 0.836 / 0.848 |
| `proposed_carry_nodrop` `fixed_gate` | 0.887 / 0.880 / 0.857 / 0.812 | 0.857 / 0.884 / 0.865 / 0.848 |

cpWER는 [BENCHMARK.md](../BENCHMARK.md) §7.1–7.2에 있다.

### 본 평가가 아직 없는 모델 (검증 세트, 본 평가 점수와 섞지 않는다)

| 이름 | causal 전체 | causal M = 4 / 3 / 2 / 1 | full_audio M = 4 / 3 / 2 / 1 |
|---|---|---|---|
| `track_a` | 0.828 | 0.828 / 0.829 / 0.831 / 0.823 | 0.867 / 0.866 / 0.864 / 0.863 |
| `track_a_spatial` | 16,000걸음 시점 0.768 | — | — |

같은 검증의 `voice_only`는 0.811, `proposed_carry` `full`은 0.847이다.

### 전체 문맥 군집 (직접 계산, 공식 채점기 아님)

화자 2명이라고 알려 주고 저장된 임베딩을 구면 k-평균으로 묶은 값이다(창은 라벨 구간에 가깝게 0.5초 밀고 평활화).

| 이름 | 주 조건 M = 4 / 3 / 2 / 1 | 정지 조건 M = 4 / 3 / 2 / 1 |
|---|---|---|
| `offline-voice` | 0.777 / 0.777 / 0.777 / 0.776 | 0.983 / 0.983 / 0.983 / 0.983 |
| `offline-space` | 0.950 / 0.922 / 0.895 / 0.659 | 0.997 / 0.994 / 0.991 / 0.659 |

`eval_hard.py`의 같은 이름 시스템은 창과 군집을 새로 계산하므로 값이 정확히 같지는 않다. `offline-fusion`은 두 임베딩을 같은 비중으로 합친 것이고, 이 표에는 계산하지 않았다.

## 3. 공개 비교군

마이크 1개, 20초 전체를 듣는다. `eval-t2`에서는 말한 시간 상위 2명만 남긴다(`top2-duration-fold-v1`).

| 이름 | 모델 (리비전 앞 10자) | 어댑터 | Spk Acc 주 / 정지 | cpWER 주 / 정지 |
|---|---|---|---|---|
| `nemotron` | nvidia/Nemotron-3-Diarization (`f667ed73ae`) + Qwen3-ASR-1.7B | transformers@a6f5c867 | 0.983 / 0.991 | 0.178 / 0.028 |
| `moss` | OpenMOSS-Team/MOSS-Transcribe-Diarize (`10304d9267`) | MOSS-Transcribe-Diarize@79c675f0 | 0.979 / 0.985 | 0.164 / 0.058 |
| `vibevoice` | microsoft/VibeVoice-ASR (`d0c9efdb8d`) | VibeVoice@16fb2cb1 | 0.712 / 0.767 | 0.743 / 0.499 |

위 값은 M = 2~4와 짝지은 케이스의 것이다. 모델 카드 기준 Nemotron은 최대 8명까지 지원하고, MOSS는 최대 인원이 적혀 있지 않다.

## 4. 벤치에 다시 올리는 법

**`eval-t2` 두 벌 (기존 벤치)**: `notebooks/benchmark.ipynb`에서 `SYSTEMS`를 고르고 모두 실행한다. `all`은 우리 모델 8종과 공개 비교군 3종이다. 학습이 안 끝난 `track_a_spatial`은 건너뛴다. `DRIVE_AUTH`는 새로 인증한 파일 내용이어야 한다.

**`eval-hard`**: 세트를 먼저 만든다(실제 음성은 `test-clean` 필요).

```bash
python3 make_eval_hard.py --out data/eval-hard --librispeech-root <LibriSpeech/test-clean>
```

우리 전체 문맥 기준선은 시스템(`voice`, `space`, `fusion`)마다 한 줄이다.

```bash
python3 eval_hard.py cluster --set data/eval-hard-twin-noisy --system space --count auto --out runs/hard/space-twin-noisy.json
```

새 모델은 학습한 실행 폴더를 준다.

```bash
python3 eval_hard.py model --set data/eval-hard-twin-noisy --run runs/meeting_b --out runs/hard/meeting_b-twin-noisy.json
```

공개 비교군은 작업 파일을 만들고 `modern_asr.py diarize`로 추론한 뒤, 원본 구간을 채점한다. [meeting.ipynb](../notebooks/meeting.ipynb)가 세트 생성, 학습, 채점, 비교군(`RUN_BASELINES`)을 모두 한다. **Colab에서는 아직 돌려 보지 않았다.**

```bash
python3 eval_hard.py jobs --sets eval-hard-twin-noisy --backend moss --out runs/hard/moss-jobs.jsonl
```

```bash
python3 eval_hard.py segments --set data/eval-hard-twin-noisy --segments <native_segments.jsonl> --out runs/hard/moss-twin-noisy.json
```

Nemotron은 전사를 내지 않아 `eval_hard.py`에서는 cpWER가 비어 있다.

## 5. 새 모델을 추가할 때

1. `configs/<이름>.json`과 실행 지문을 이 문서의 표에 적는다.
2. 체크포인트 해시, 학습 데이터, 커밋을 적는다. 없으면 "—"로 두고 이유를 적는다.
3. 관측 범위와 평가셋을 적는다. `full_audio` 점수를 causal 표에 넣지 않는다.
4. 화자 수를 **알려 줬는지 추정했는지** 적는다.
5. 임계값과 설정은 검증 세트에서 고른다. 평가셋에서 비교한 값은 그 사실을 적는다.
