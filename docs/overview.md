# VC-SASR 전체 정리 (2026-12-03, HEAD `e1462f4`)

2~6명 회의에서 **누가 언제·어디서·무엇을** 말했는지 찾고, **마이크를 많이 쓰면(학습·추론) 도움이 되는지**, 모델이 위치를 실제로 쓰는지 보이는 프로젝트다.
이 문서는 한곳에서 전체를 보게 하는 요약이고, 자세한 내용은 7절의 문서로 잇는다.

- 숫자마다 출처를 붙인다. `runs/…`는 `runs/exported-colab-results/runs/…`(2026-12-02 export, Git 제외)를 줄인 것이다.
- **검증 세트**(dev-clean으로 만든 장면, 체크포인트 고르는 데 씀)와 **평가셋**(test-clean으로 만든 `eval-t2`, `eval-hard`)의 값은 섞지 않는다.
- 2단계 값은 모두 `full_audio`(녹음 전체를 봄)다. 공식 채점 범위(causal) 밖이라 참고 행이다(사용자 결정).

## 1. 현재 상황

| 구분 | 상태 |
|---|---|
| 1단계: 20초·2명·실시간(causal) | **끝남.** 계약 `spec.py`, 채점기 `evaluate.py`, 평가셋 `eval-t2`·`eval-t2-static`, 무학습 기준선, 제안 모델(TAC + ECAPA + GRU), Track A. 결과는 [BENCHMARK.md](../BENCHMARK.md) §7 |
| 2단계 화자 구분(meeting) | `meeting_b`, `meeting_b12`, `meeting_h`, `meeting_voice`, `meeting_b_nolevel` 모두 30,000걸음 끝 |
| 2단계 전사(C) | `c2`, `c3` 6,000걸음 끝. `c4`는 코드·설정 완료(`e1462f4`), 학습 전 |
| 본 학습 `meeting_h_big` | 아직 안 돌림(이 문서 다음 단계) |
| `eval-hard` 채점·전사·공개 비교군 2~6명 | meeting 4개(`b`, `b12`, `voice`, `nolevel`)와 학습 없는 군집 기준선만 채점(§5.3, L4 노트북 출력). `meeting_h`, 전사, 공개 비교군은 결과 없음. `eval-hard` 세트는 이 맥에 없다 |

돌고 있거나 돌릴 것(Colab, 사용자가 실행):

- L4: 끝남(2026-12-03).
- A100 `notebooks/meeting_a100.ipynb`: `c4_smoke` → `c4`(3,000걸음) → `JOB="big"` → `JOB="eval"`(C2·C3·C4 전사).
- **주의**: 노트북의 `BIG_FROM` 기본값은 `"meeting_b"`다(`meeting_a100.ipynb` 49행). `meeting_h_big`을 돌리려면 `BIG_FROM="meeting_h"`로 바꿔야 한다. 이어 받는 가중치는 설정 파일이 아니라 `--start-from runs/<BIG_FROM>/best.pt` 플래그로 들어간다(`meeting/train.py` 510행, 노트북 426행).

## 2. 모델별 구조

### 2.1 meeting (화자 구분, `meeting/`)

입력은 4채널 16 kHz, STFT 512 / hop 250, 토큰 0.125초(8프레임). 기본 크기 `d_model` 256 (`meeting/config.py`).

1. **위치 토큰**: 켜진 마이크의 순서쌍(최대 12개)마다 토큰 하나. PHAT 지연 무늬(57개 지연) + 두 마이크 좌표 차에 마이크 원래 값(40 mel 대역의 위상 차, 크기 차, 두 번째 마이크의 정규화한 절대 크기)을 종류별 MLP로 더한다. CLS를 붙여 쌍 어텐션 2층(`d_pair` 128) → 256으로 올림 → SRP 36방위(켜진 쌍 평균)를 더함 → 시간축 Space 층 3개. 마이크가 1개면 학습된 `no_space` 벡터 하나 (`meeting/model.py`).
2. **목소리 토큰**: ECAPA(192차, 1.5초 창 0.5초마다, 토큰에 보간) + log-mel을 더해 Voice 층 1개.
3. **합치기**: 시각마다 위치 + 목소리 + 기준 마이크 음량(`token_energy`)(+ meeting_h면 ASR 은닉)을 **더한 뒤** 시간축 Fusion 층 3개. 따로 된 토큰을 한 트랜스포머에 넣는 꼴이 아니다.
4. **디코더**: 화자 질의 8개, 교차 어텐션 4층. 질의마다 활동(시각별), 존재, 방위(36칸), 거리(8칸, 0.4~5 m 로그)를 낸다. 층마다 손실(deep supervision).
5. **손실** (`meeting/loss.py`, `train.py`): 헝가리안 짝 맞춤 뒤 존재 BCE + 활동 BCE·Dice, M≥2면 방위·거리 CE, 토큰 방위 CE, 프레임 임베딩 대조 손실.
6. **학습 때만 하는 일**: 마이크 수 1~4 무작위(`m_weights`), 목소리 가리기(구간 `voice_span_mask`, 전체 `voice_full_mask_prob`, M≥2이고 가리지 않는 세션 50% 제외), 마이크 원래 값을 종류별로 세션 전체에서 빼기(위상 0.3, 크기 차 0.5, 절대 크기 0.7), 쌍둥이(같은 사람 목소리를 다른 자리에서, M≥2만).

| 실행 | 기준(`meeting_b`)과 다른 점 | 파라미터 | 설정 |
|---|---|---|---|
| `meeting_b` | 주 모델. `twin_prob` 0.25, `similar_prob` 0.25, `voice_span_mask` 0.3, `voice_full_mask_prob` 0.15 | 10,879,371 | [meeting_b.json](../configs/meeting/meeting_b.json) |
| `meeting_b12` | 마이크 1·2개로만 학습(`m_weights` [1,1,0,0]) | 10,879,371 | [meeting_b12.json](../configs/meeting/meeting_b12.json) |
| `meeting_voice` | 위치 입력 없음(`use_space` false), 쌍둥이·목소리 가리기 없음 | (위치 모듈은 만들지만 안 씀) | [meeting_voice.json](../configs/meeting/meeting_voice.json) |
| `meeting_b_nolevel` | 쌍 토큰의 절대 크기 없음(`use_level` false). 기준 마이크 음량 `token_energy`는 남는다 | 10,857,227 | [meeting_b_nolevel.json](../configs/meeting/meeting_b_nolevel.json) |
| `meeting_h` | + 동결 Qwen3-ASR-1.7B 인코더 은닉(2·4·8·12·18·24층, 학습 가중치로 섞고 LayerNorm → Linear 1024→256, 0 초기화). 목소리와 함께 가려진다 | 11,143,825 | [meeting_h.json](../configs/meeting/meeting_h.json), `meeting/asr.py` |
| `meeting_h_big` | meeting_h 가중치에서 이어, train-other-500 추가, 방 2,400개 추가, 점 소음, 60,000걸음, lr 1.5e-4 | 11,143,825 | [meeting_h_big.json](../configs/meeting/meeting_h_big.json) |

파라미터 수는 코드로 모델을 만들어 센 값이고 `summary.json`의 `parameters`와 같다. `meeting_a`, `meeting_c`, `meeting_b_big`은 설정만 있고 이번 일정에서 돌리지 않는다.

### 2.2 C2·C3·C4 (화자별 전사, `trackc2/`)

| 모델 | 구조 | 학습 | 설정 |
|---|---|---|---|
| C2 | 회의의 화자마다 한 행. 모든 행이 같은 오디오(기준 마이크 1개)를 듣고 그 화자 말만 적는 Qwen3-ASR-1.7B. 화자 상태 4종(침묵 / 이 화자만 / 다른 화자만 / 둘 다, 0.125초)으로 인코더 마지막 6층 앞과 투영된 오디오 토큰에 scale·shift(FDDT). LoRA: 인코더 마지막 6층 q·v r=8, 디코더 7개 투영 r=16. 상태 분류 보조 손실 0.2 | 학습 1,770만 개(`summary.json` `trainable` 17,702,916), 6,000걸음, 마이크 1개 | [c2.json](../configs/trackc2/c2.json) |
| C3 | C2 + 마지막 6층의 2·4·6번째 뒤에서 같은 회의 행끼리 어텐션(`mix_layers`) | C2 `best.pt`에서 6,000걸음, 19,877,892개 | [c3.json](../configs/trackc2/c3.json) |
| C4 | C2를 얼리고 SpaceMix만 학습(1,515,776개). 화자 행이 토큰마다 마이크 쌍 토큰 13개(CLS + 12쌍, meeting_h의 쌍 인코더를 얼려 씀, 절대 크기는 가림 벡터)와 그 화자의 공간 서명을 읽는다. 서명은 공간 공분산을 화자 활동으로 최소제곱 분해해 구한다(혼자 말한 구간이 없어도 됨, 활동이 너무 비슷하면 "풀지 못함" 벡터). 마지막 6층의 1·4번째 앞, 0 초기화 잔차. **M=1이면 0을 더해 C2와 같다** | C2 `best.pt`에서 3,000걸음, M2:M3:M4 = 0.4:0.2:0.4, 검증 M=4 | [c4.json](../configs/trackc2/c4.json), 그림 [model-architecture.html](model-architecture.html) |
| C4_enroll | C4 + 목소리 자기 등록(행이 그 화자가 말하는 구간의 인코더 토큰을 읽음). M=1에서도 C2와 달라져 본 비교에는 안 씀 | 3,628,800개 | [c4_enroll.json](../configs/trackc2/c4_enroll.json) |

- 기준 마이크(Qwen이 듣는 채널): 켜진 마이크마다 0.125초 음량(dB)의 80백분위 − 20백분위가 가장 큰 것, 클리핑(|x|≥0.99 표본 0.1% 초과) 채널은 뺀다(`trackc2/space.py`). 평가 기본값 `--ref quality`, 예전처럼 가장 작은 번호는 `--ref first`.
- C2 학습·검증의 활동은 정답 활동이다. 학습 장면의 절반(`disturb_prob` 0.5)과 검증의 `disturbed` 값은 경계를 흔들고 조각을 지우고 구간을 바꾼 활동(`trackc2/scenes.py` `disturb`)을 쓴다.

### 2.3 학습 없는 비교군

| 이름 | 하는 일 | 코드 |
|---|---|---|
| GSS + 동결 Qwen3-ASR | 대역마다 cACGMM(화자 K + 잡음 1, EM 20회, 활동이 0인 곳은 그 화자 확률 0) → 턴마다 MVDR → 동결 Qwen3-ASR-1.7B → cpWER. 마이크 2개 이상. 활동은 학습한 meeting 실행(`--run`)이나 정답 | `gss.py`, `meeting_asr.py` |
| offline voice / space / fusion | ECAPA / SRP-PHAT / 둘 다 + 구면 k-평균(인원 추정 또는 알려 줌) | `eval_hard.py cluster` |
| 공개 비교군 | Nemotron-3-Diarization(+ Qwen3-ASR로 전사), MOSS-Transcribe-Diarize, VibeVoice-ASR. **모두 마이크 1개**(켜진 것 중 가장 작은 번호), 녹음 전체 | `modern_asr.py`, `mono_baselines.py` |

결정(2026-12-03): 백본은 Qwen 유지. MOSS는 2~6명 비교군으로만 쓰고, VibeVoice는 2단계에서 쓰지 않으며, DiCoW는 시간이 남으면 비교군.

1단계 모델(voice_only, space_only, naive_fusion, proposed_*, track_a*)의 구조는 [model-registry.md](model-registry.md)와 [BENCHMARK.md](../BENCHMARK.md) §4에 있다.

## 3. 사용한 데이터

| 무엇 | 내용 | 근거 |
|---|---|---|
| 음성 | LibriSpeech. 학습 train-clean-100 + train-clean-360(약 460시간), big은 train-other-500 추가. 검증 dev-clean. 평가 test-clean | `meeting/config.py`, `trackc2/config.py`, `meeting_h_big.json` |
| 화자 분리 | 학습·검증 화자가 test-clean 또는 eval-t2 화자와 겹치면 학습을 시작하지 않는다. 학습과 검증 화자도 겹치면 거부 | `meeting/train.py` 70~74행 |
| 배열 | 평면 4채널, 반경 5~12 cm, 각 간격을 다르게 한 비대칭 배열, 최대 쌍 간격 0.24 m | `spec.py`, `simulate.make_mic_array` |
| 방 은행(2단계) | pyroomacoustics 0.8.5(ISM) 고정. 방마다 자리 8개(방위 12° 이상 떨어짐, 0.5~3.5 m) × 이동용 사본 2개, RT60 0.15~0.8초, RIR 0.6초. 학습 800방 seed 11, 검증 64방 seed 12, big 추가 2,400방 seed 13 | `meeting/bank.py`, `meeting/train.py` 382~384행, `requirements.txt` |
| 방(1단계) | `simulate.py`, `training/rirbank`(rirbank_v2) | [BENCHMARK.md](../BENCHMARK.md) §1 |
| 잡음 | 확산 핑크 잡음(등방성, 마이크 위치에 맞춘 상관). big은 RIRS_NOISES `pointsource_noises`를 빈 자리에서 틂(장면의 40%, 화자 평균 대비 −20~0 dB) | `training/render.py`, `meeting/scenes.py`, `meeting/config.py` |
| 단어 시각 | Qwen3-ForcedAligner로 정렬한 `trackc/alignments/*.jsonl`(dev-clean, train-clean-100, train-clean-360). C 학습 장면이 턴을 단어 경계에서 자를 때 쓴다 | `trackc/align.py`, `runs/…/trackc/alignments/` |

## 4. 데이터 생성 방법

### 4.1 meeting 학습 장면 (`meeting/scenes.py` `draw`, 그때그때 만듦)

- 40초, 화자 2~6명, 방 하나와 자리를 무작위로. 각 턴은 새 발화를 읽는다(같은 녹음을 이어 쓰지 않음).
- 턴 1~`turn_max`초(`turn_max`는 세션마다 1.5~6초), 쉼 0.2~0.9초. 첫 바퀴는 모두 한 번씩, 그 뒤로는 덜 말한 사람이 더 자주 불린다.
- 겹침: 장면의 30%에서 턴의 50%가 앞 턴 끝 0.3~2.0초 전에 시작(동시에 최대 2명).
- 잡음 80%(SNR 3~25 dB), 이동 30%(턴마다 자리 사본 중 하나), 같은 성별 25%, 쌍둥이 25%(M≥2), 화자별 ±3 dB, 턴별 ±2 dB, 마이크별 ±0.5 dB, 세션 −26~−14 dBFS.
- 디지털 무음 조각(RMS < 1e-4)은 버리고 다시 읽는다(`SILENT_RMS`, `5fc7e91`).
- 활동 정답은 0.125초 토큰마다 마른 음성 음량 규칙(`token_activity`).

### 4.2 meeting 검증 세트 (`ValSessions`, 고정)

- dev-clean, 검증 은행 64방, 60초, 종류마다 60세션(화자 2~6명 고르게, SNR 5/10/20 dB), 이동 없음.
- 마스크 1000, 1010, 1100, 1110, 1111을 모두 돈다. 그래서 M=2는 n=120이다.
- 종류: `easy`, `twin`, `overlap`, `same_place`(두 사람이 한 자리), `twin_same_place`, 그리고 `followed`용 swap(턴마다 자리를 다시 뽑아 목소리와 자리가 어긋남).
- 체크포인트 선택 점수 = easy M1, easy M2, twin M2 Spk Acc의 평균(`selection_score`, 위치를 쓰는 모델만 twin 포함).

### 4.3 C 학습·검증 장면 (`trackc2/scenes.py`)

- meeting과 같은 `draw`에 단어 경계에서 자르는 읽기(`AlignedReader`)를 끼운다. 모든 화자가 한마디 이상 해야 한다.
- 40초, 2~6명, 겹침 장면 70%·겹치는 턴 80%·0.5~2.5초, 잡음 80%(3~25 dB), 쌍둥이·이동 없음.
- 검증 24세션(짝수 겹침 없음, 홀수 겹침). C2는 마이크 1개를 무작위로, C4는 `m_weights`대로.

### 4.4 1단계 평가셋 `eval-t2` (`make_eval_t2.py`, 커밋됨)

test-clean 화자 40명, 20초·2명, 200세션 × 마스크 6(1000, 0010, 1100, 1010, 1110, 1111) = 1,200케이스. 주 조건(이동 + 잡음)과 정지 조건(`eval-t2-static`) 두 벌. 자세한 규칙은 [BENCHMARK.md](../BENCHMARK.md) §1~2.

### 4.5 2단계 평가셋 `eval-hard` (`make_eval_hard.py`, Colab에서 만듦)

- test-clean, 60초, 2·3·4·5·6명 고르게, 기본 100세션, seed `20261032`(eval-t2 기본 seed + 1), 버전 3.
- 방·배열·자리·부르는 순서·잡음 크기는 seed로만 정해져 **세트 종류가 달라도 같다**(턴 수와 시각은 발화 길이에 따라 다름).
- 자리: 배열에서 0.5~3 m, 방위 20° 이상 떨어짐, 아무도 움직이지 않음. RT60은 낮음(0.15~0.30초)/높음(0.55~0.85초) 반반. 한 턴 = 한 발화 통째라 정답 전사가 정확하다.

| 세트 | 규칙 |
|---|---|
| `easy` | 서로 다른 사람 |
| `similar` | 모두 같은 성별, 첫 화자와 ECAPA 임베딩이 가장 가까운 사람들 |
| `twin` | 처음 두 화자가 같은 녹음 화자(다른 발화)를 다른 자리에서 |
| `together` | 처음 두 화자가 다른 사람인데 같은 자리 |
| `overlap` | `easy`의 사람·발화, 많은 턴이 앞 턴 끝나기 0.5~2.0초 전에 시작(최대 2명) |

- 세트마다 `clean`과 `noisy`(확산 핑크 5/10/20 dB) 두 벌, 마스크는 `spec.EVAL_MASKS` 6개.
- 채점 `eval_hard.py`(SCORING 2): Spk Acc는 0.25초 창의 화자를 최적 1:1 대응으로 맞힌 비율, cpWER, 인원을 맞힌 비율(`count`), DER.

## 5. 실측

### 5.1 meeting — 검증 세트 (dev-clean, `runs/<실행>/summary.json`의 `val`, 고른 문턱 적용)

Spk Acc, M = 1 / 2 / 3 / 4. 세션 60개(M=2는 120개)라 2~3%p 차이는 우연일 수 있다. 시드는 하나다.

| 실행 | 걸음(best) | easy | twin | overlap | 선택 점수 |
|---|---|---|---|---|---|
| meeting_b | 30,000 (26,000) | 0.874 / 0.956 / 0.988 / 0.994 | 0.769 / 0.956 / 0.983 / 0.989 | 0.782 / 0.887 / 0.928 / 0.938 | 0.929 |
| meeting_b12 | 30,000 (30,000) | 0.890 / 0.968 / 0.972 / 0.973 | 0.792 / 0.970 / 0.971 / 0.978 | 0.817 / 0.901 / 0.904 / 0.921 | 0.942 |
| meeting_h | 30,000 (28,000) | 0.893 / 0.970 / 0.988 / 0.994 | 0.802 / 0.956 / 0.990 / 0.992 | 0.836 / 0.908 / 0.923 / 0.932 | 0.940 |
| meeting_voice | 30,000 (30,000) | 0.938 (모든 M 같음) | 0.808 (모든 M 같음) | 0.863 (모든 M 같음) | 0.938 |
| meeting_b_nolevel | 30,000 (28,000) | 0.874 / 0.957 / 0.986 / 0.989 | 0.774 / 0.965 / 0.989 / 0.991 | 0.782 / 0.890 / 0.932 / 0.932 | 0.932 |

voice·nolevel 값은 L4 노트북 결과 셀 출력(2026-12-03)에서 옮겼다. `summary.json`은 아직 export하지 않았다.

방위 오차(easy, M = 2 / 3 / 4): meeting_b 52.3° / 5.4° / 2.7°, meeting_h 42.6° / 3.8° / 2.5°. M=2는 거울상 때문에 크다(`summary.json` `azimuth_mae_deg`).

제거 실험(`summary.json`의 `without`, easy M = 2 / 3 / 4):

| 뺀 것 | meeting_b | meeting_h |
|---|---|---|
| 없음 | 0.956 / 0.988 / 0.994 | 0.970 / 0.988 / 0.994 |
| 위치 전체(`space`) | 0.874 (M1 값) | 0.893 (M1 값) |
| 목소리(`voice`) | 0.904 / 0.980 / 0.989 | 0.894 / 0.976 / 0.988 |
| 위상 / 크기 차 / 절대 크기 하나씩 | ±0.01 안 | ±0.01 안 |
| 마이크 좌표를 서로 바꿈(`coordinates`) | 0.922 / 0.941 / 0.949 | 0.931 / 0.964 / 0.975 |
| ASR 은닉(`asr`) | — | 0.923 / 0.983 / 0.986 |

meeting_h의 섞기 가중치(`asr_mix`, 2·4·8·12·18·24층): 0.110 / 0.123 / 0.167 / **0.256** / 0.188 / 0.157.

목소리와 자리가 어긋난 장면(`followed`, meeting_b): 자리를 따른 비율 M1 0.446 → M4 0.879, 목소리를 따른 비율 0.781 → 0.461.

읽은 것:

- 마이크가 늘면 오른다(meeting_b·h). 위치를 다 빼면 M1 값으로 돌아가므로 오른 몫은 위치에서 온다.
- 위상·크기 차·절대 크기는 하나만 빼도 거의 그대로다(서로 대신함). 절대 크기는 없어도 된다(nolevel이 30,000걸음에서 b와 비슷, eval-hard에서도 같음).
- 좌표를 바꾸면 3~5%p 떨어진다. 모델이 좌표를 쓴다.
- 검증에서는 b12가 M2에서 b보다 약간 높지만, eval-hard에서는 같다(§5.3). "마이크를 많이 보고 배우면 적은 마이크에서도 낫다"는 가설은 지지되지 않는다(시드 하나, b12가 M2를 더 자주 봄).
- meeting_voice가 M1에서 b보다 높다(0.938 vs 0.874). 위치까지 배운 모델이 마이크 하나에서는 손해를 본다.
- `twin_same_place`에서 세션 전체 Spk Acc는 M4가 M1보다 약 6%p 높지만(meeting_b 0.695 → 0.757), 같은 자리의 두 사람만 본 `pair_acc`는 0.607 → 0.622로 같다. 오른 몫은 다른 자리에 앉은 나머지 화자(3~6명 회의)에서 나오며, 위치 경로에 다른 것이 샌 흔적은 없다. `same_place`(다른 목소리·같은 자리)의 `pair_acc`는 0.840 → 0.771로 내려간다.

### 5.2 C2·C3 — 검증 세트 (24세션, `runs/c2|c3/summary.json`의 `val`, best 걸음)

값은 **행마다의 WER을 모은 것**(행 글과 그 화자의 정답 말을 비교, 단어 오류 합 / 단어 합)이다. cpWER가 아니다.

| 실행 | best | 정답 활동 전체 / 겹침 없음 / 겹침 | 흔든 활동 전체 / 겹침 없음 / 겹침 |
|---|---|---|---|
| C2 | 4,500 | 0.305 / 0.156 / 0.412 | 0.296 / 0.147 / 0.404 |
| C3 | 5,500 | 0.305 / 0.146 / 0.420 | 0.293 / 0.147 / 0.400 |

- `best.pt`는 흔든 활동 값(`disturbed`)으로 고른다.
- C3와 C2는 차이가 없다. 24세션이라 ±0.01은 가르지 못한다. C2의 흔든 활동 값은 1,000걸음 0.465 → 1,500걸음 0.316 뒤로 0.296~0.316 사이에 머문다(`runs/c2/metrics.jsonl`의 `val` 줄). 더 학습해도 크게 나아지지 않을 것으로 본다.
- 같은 장면의 동결 Qwen 기준선은 아직 없다.

### 5.3 평가셋

- **1단계 `eval-t2`(공식 채점기, causal, 2명)**: 결과표는 [BENCHMARK.md](../BENCHMARK.md) §7과 [model-registry.md](model-registry.md) §2. 예: Spk Acc M = 4 / 3 / 2 / 1, space_only 주 조건 0.869 / 0.840 / 0.800 / 0.659, 정지 조건 0.954 / 0.950 / 0.935 / 0.659 (`runs/exported-colab-results/eval/space_only-qwen3-1.7b/<세트>/full/score.json`). 공개 비교군의 eval-t2 값은 `runs/exported-colab-results/mono_baselines/*/score.json`.
- **2단계 `eval-hard`** (L4 노트북 결과 셀 출력, 2026-12-03; `summary.json`의 `hard`로 export 예정). 10세트(easy·similar·twin·together·overlap × clean·noisy) 단순 평균, 세트마다 600세션(M=1·2 200개, M=3·4 100개). Spk Acc는 M = 4 / 3 / 2 / 1, 나머지는 M = 4 / 1.

| 시스템 | Spk Acc | DER | 겹침 DER(overlap 2세트) | 인원 맞힘 |
|---|---|---|---|---|
| meeting_b | 0.967 / 0.968 / 0.942 / 0.829 | 0.096 / 0.278 | 0.260 / 0.455 | 0.861 / 0.472 |
| meeting_b_nolevel | 0.969 / 0.963 / 0.939 / 0.837 | 0.094 / 0.268 | 0.279 / 0.468 | 0.871 / 0.492 |
| meeting_b12 | 0.956 / 0.953 / 0.946 / 0.863 | 0.114 / 0.236 | 0.352 / 0.433 | 0.806 / 0.562 |
| meeting_voice | 0.883 (모든 M) | 0.197 | 0.407 | 0.590 |
| 결합 군집(인원 추정) | 0.903 / 0.891 / 0.853 / 0.776 | — | — | 0.628 / 0.335 |
| SRP 군집(인원 추정) | 0.903 / 0.889 / 0.836 / 0.411 | — | — | 0.662 / 0.000 |
| ECAPA 군집(인원 추정) | 0.775 (모든 M) | — | — | 0.345 |

  - 마이크가 늘면 오른다. 같은 기준 마이크의 twin `1000` → `1111`: meeting_b clean 0.753 → 0.998, noisy 0.756 → 0.981. meeting_voice는 0.78.
  - M=1은 meeting_voice가 10세트 모두 1위. twin M=1은 모두 0.75~0.78로 못 푼다.
  - b12는 M=1에서 평균 3%p 높고 M=2에서 b와 같으며(0.946 vs 0.942) M=3·4에서 낮다(similar-noisy M4 0.935 vs 0.986). 검증의 "b12가 M2에서 약간 높다"는 평가셋에서 재현되지 않았다.
  - nolevel은 b와 거의 모든 칸에서 1%p 안팎.
  - 한계: `together`(두 사람이 같은 자리)에서 meeting_b는 M4(clean 0.910)가 M2(0.930)보다 낮고 voice(0.946)보다도 낮다. 인원 맞힘이 M=1에서 절반 아래.
  - 아직 없음: `meeting_h`, C 전사, GSS, 공개 비교군 2~6명.

## 6. 남은 일과 일정

마감: **12/7** 1차 버전, **12/10** 코드·숫자 동결, **12/11 23:59** 최종본을 과목 저장소(`LSH-Ajou/Speech-Recognition-Challenge-2026`)에 PR(형식은 아직 안내받지 않음).

| 순서 | 일 | 어디서 |
|---|---|---|
| 1 | ~~`meeting_voice`, `meeting_b_nolevel` 마무리~~ 끝남(eval-hard 채점 포함) | L4 `meeting.ipynb` |
| 2 | `c4_smoke` → `c4` 3,000걸음 | A100 `meeting_a100.ipynb` |
| 3 | `meeting_h_big` 60,000걸음(`JOB="big"`, **`BIG_FROM="meeting_h"`로 바꿔서**) | A100 |
| 4 | eval-hard 채점: L4 실행 4개는 끝남. `meeting_h`(·`_big`) 채점 남음(`CONFIG="score"`) | Colab |
| 5 | C2·C3·C4 전사(`JOB="eval"`), GSS + 동결 Qwen(`RUN_ASR`), 같은 장면의 동결 Qwen 기준선 | A100 |
| 6 | MOSS·Nemotron 2~6명(`RUN_BASELINES`) | Colab |
| 7 | 제출 페이지 9.1절 리더보드(표 9.1) 채우기(`docs/index.html`과 제출 HTML 바이트 동일) | 로컬 |
| 선택 | 고장 마이크 점검(`--fault noise|clip`), `c4_enroll`, DiCoW 비교 | 시간이 남으면 |

12/10 전에 끝나지 않은 실행은 끝난 걸음의 값으로 적고 그 사실을 밝힌다.

## 7. 다른 문서

- [progress.md](progress.md): 재서 알게 된 것, 정정, 결정
- [model-registry.md](model-registry.md): 모델 목록, 지문, 다시 돌리는 법
- [BENCHMARK.md](../BENCHMARK.md): 1단계 평가 설정과 결과
- [review-meeting-model.md](review-meeting-model.md): 외부 리뷰와 고친 버그
- [related-work.md](related-work.md): 선행 연구
- [personal-drive.md](personal-drive.md): 결과 백업·내려받기
- [model-architecture.html](model-architecture.html), [architecture.html](architecture.html): 구조 그림
- [index.html](index.html): 제출 페이지
