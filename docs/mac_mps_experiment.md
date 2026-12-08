# Mac mini (M4, MPS) 실험

Rust 탐색 트리 (`search.RustSearch`) 와 기기별 추론 정밀도 (MPS 기본 fp16) 를 Mac 에서 돌려 본다.
결과 (2026-12-08): MPS fp16 은 fp32 보다 5~9% 빠를 뿐이라, 맥에서는 탐색 평가를 **Core ML (Neural Engine)** 로 하기로 했다
(수당 약 4.5배 빠름, 아래 "결과"). 서빙 제한 시간은 Core ML 기준 1초 (`engine.AI.think_time`).
모델은 새로 학습한 15블록 × 192채널 ResNet (아래 `NEW_MODEL`, 약 1,000만 파라미터). 정밀도 작업의 목적은 이 큰 모델의 추론 시간을 줄이는 것이다.

- (a) 수당 시간: 새 모델 fp32 / fp16 × VCT 0 / 4, 크기 비교용으로 sep_20815 (10 × 128) fp16 VCT 4 한 줄 (Rust 트리, 탐색 1,600회)
- (b) Rapfi 기력 40, 200판: 새 모델 + VCT 4 + fp16 + Rust 트리, 탐색 1,600회, 오프닝은 Windows PC 의 기준 대결과 같게

비교 기준 (Windows PC, RTX 5070, fp32, Python 트리, 같은 오프닝, 모델 sep_20815): 125승 72패 3무 (62.5%), `docs/difficulty_levels.md` 의 상+ 줄.

## 추론 정밀도

`model.pick_dtype`: CUDA bf16 / MPS fp16 / CPU fp32. 환경 변수 `OMOK_DTYPE` (`fp32` / `fp16` / `bf16`) 로 바꾼다.
`engine.AI` 가 모델을 그 정밀도로 바꾼다 (`model.set_precision`: 입력은 자동 변환, 출력은 float32).
fp16 은 범위가 좁아서 출력에 inf / nan 이 나오면 그 판만 fp32 사본으로 다시 계산하고 처음 한 번 경고를 찍는다
(`bench_search.py` 는 다시 계산한 판 수도 찍는다).

Windows PC 의 CPU 에서 잰 fp32 대비 차이 (`check_precision.py`, 실제 대국 국면, 묶음 8).

15 × 192 (model-scale-up 세션의 1단계 ep06 가중치 = 학습 중간, 국면 1,000개):

| 정밀도 | 정책 1순위 일치 | 상위 30 수 겹침 | 승률 차이 평균 / 99% / 최대 | inf/nan |
|---|---|---|---|---|
| fp16 | 100.00% | 99.95% | 0.02 / 0.23 / 0.55 %p | 0 |
| bf16 | 99.20% | 99.56% | 0.20 / 1.19 / 2.66 %p | 0 |

sep_20815 (10 × 128, 국면 2,000개):

| 정밀도 | 정책 1순위 일치 | 상위 30 수 겹침 | 승률 차이 평균 / 99% / 최대 | inf/nan |
|---|---|---|---|---|
| fp16 | 99.70% | 99.90% | 0.06 / 0.43 / 0.87 %p | 0 |
| bf16 | 98.05% | 99.07% | 0.46 / 3.18 / 5.97 %p | 0 |

fp16 이 bf16 보다 fp32 에 훨씬 가깝다 (가수부가 길다). 중간 활성값의 절댓값 최대는 15 × 192 가 221, sep_20815 가 148 로
fp16 한계 (65504) 보다 한참 작다. MPS 에서도 같은지는 아래 0 단계에서 확인한다.

## Core ML 백엔드 (맥 기본)

`coreml_backend.py`: 탐색의 묶음 평가 (`RustSearch.evaluate`) 를 Core ML (mlprogram, fp16) 로 돌린다. 그 밖의 평가
(루트 후보 순위 등 한 판씩 부르는 것) 는 그대로 torch (MPS fp16).

- `OMOK_BACKEND` = `auto` (기본: 맥 + coremltools 면 coreml) / `coreml` (못 쓰면 오류) / `torch`. Python 트리 (`OMOK_SEARCH=python`) 는 torch 만.
  `OMOK_DTYPE` 은 torch 쪽에만 적용된다 → MPS 정밀도끼리 비교할 때는 `OMOK_BACKEND=torch` 를 같이 준다.
- `OMOK_COREML_UNITS` = `ALL` (기본) / `ANE` / `GPU` / `CPU`. ALL 과 ANE 는 같은 속도 (Core ML 이 Neural Engine 에 올림).
- 묶음 크기 1 ~ 8 고정 모양 모델 8개. 처음 한 번 변환해서 `~/Library/Caches/omok-ai/coreml/<가중치 해시>-ct<버전>/` 에 둔다
  (15 x 192: 변환 약 15초, 150 MB. 다음부터 불러오기 약 2.6초) → 서버는 시작할 때 불러 둔다.
- 출력에 inf / nan 이 나온 묶음은 torch 로 다시 계산한다 (`bench_search.py` 가 묶음 수를 찍음. 측정 중에는 0).
- coremltools 9.0 은 torch 2.7 까지만 시험했다고 안내하지만, torch 2.15 에서 변환 / 정확도를 아래처럼 확인했다.

## 결과 (2026-12-08, M4 Mac mini)

수당 시간 (`bench_search.py`, Rust 트리, 탐색 1,600회를 다 쓴 국면만, 실제 대국 국면 60개 중 33~37개):

| 모델 | VCT | MPS fp32 | MPS fp16 | Core ML (Neural Engine) |
|---|---|---|---|---|
| 15 x 192 | 0 | 2,790 ms | 2,547 ms | 497 ms |
| 15 x 192 | 4 | 2,923 ms | 2,705 ms | 599 ms |
| sep_20815 (10 x 128) | 4 | 1,419 ms | 1,342 ms | 323 ms |

- 평가 한 번 (묶음 평균 6.7): 15 x 192 MPS fp32 13.2 ms / fp16 12.1 ms / Core ML 2.1 ms.
  Core ML 이면 Rust 트리가 탐색 시간의 약 22% (sep_20815 는 약 47%) 로 다음 병목이다.
- 1초 제한 (`high_plus`, 시간을 다 쓴 국면): Core ML 탐색 중앙값 약 2,780회, MPS fp16 약 580회.
- forward 만 (묶음 8, 판당): 15 x 192 MPS fp16 1.66 ms, Core ML GPU 1.25 ms, CPU 2.31 ms, Neural Engine 0.30 ms.

정확도 (`check_precision.py`, fp32 대비, 국면 2,000개, 묶음 8):

| 모델 | 방식 | 정책 1순위 일치 | 상위 30 수 겹침 | 승률 차이 평균 / 99% / 최대 | inf/nan |
|---|---|---|---|---|---|
| 15 x 192 | MPS fp16 | 99.85% | 99.93% | 0.02 / 0.20 / 0.51 %p | 0 |
| 15 x 192 | Core ML | 99.70% | 99.91% | 0.03 / 0.15 / 0.26 %p | 0 |
| sep_20815 | MPS fp16 | 99.70% | 99.87% | 0.06 / 0.41 / 0.80 %p | 0 |
| sep_20815 | Core ML | 99.70% | 99.88% | 0.04 / 0.33 / 0.66 %p | 0 |

탐색이 고른 수 (15 x 192, VCT 4, 1,600회, 국면 60개, MPS fp32 기준): MPS fp16 59개 같음, Core ML 58개 같음.
다른 수는 방문 비율이 비슷한 후보끼리 갈린 것. 승리 수순 증명은 fp32 1,570회 / fp16 1,562회 / Core ML 1,602회처럼
부동소수점 차이로 몇십 회 앞뒤로 흔들린다 (1,600회 제한에서 Core ML 만 못 찾은 국면이 3,000회 제한에서는 1,602회에 찾음).

## 준비

### 1. 도구 (한 번만)

```bash
xcode-select --install                                              # C 컴파일러 / 링커
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y   # Rust (omok_rules 빌드)
curl -LsSf https://astral.sh/uv/install.sh | sh                     # uv
source "$HOME/.cargo/env"
```

### 2. 코드

이 브랜치를 커밋 / 푸시한 뒤 Mac 에서 받는다.

```bash
cd /path/to/repo        # ← Mac 의 저장소 폴더로 바꾼다
git fetch
git switch feature/rust-mcts-vct
```

### 3. git 에 없는 파일 복사

Windows PC 에서 Mac 저장소의 같은 상대 경로로 복사한다 (폴더째).

| Windows PC | Mac (저장소 기준) | 크기 |
|---|---|---|
| 새 15 × 192 모델의 export 폴더 (`model_structure.json`, `model_weights.pt`) — 경로는 학습이 끝나면 정해진다 | `scratch/ft_models/<새 모델 폴더>/` | 약 40 MB |
| `B:\Projects\Omok\scratch\ft_models\20261208_133803_ep15\` (sep_20815, 크기 비교용) | `scratch/ft_models/20261208_133803_ep15/` | 12 MB |
| `B:\Projects\Omok\scratch\rapfi_arena\ft8_s40_200games.jsonl` | `scratch/rapfi_arena/ft8_s40_200games.jsonl` | 100 KB |
| `B:\Projects\Omok\scratch\rapfi-engine\` 중 `pbrain-rapfi-macos-apple-silicon`, `config.toml`, `model210901.bin`, `mix9svq*.bin.lz4` 4개 | `scratch/rapfi-engine/` | 약 40 MB |

- `arena_rapfi.py` 는 `--rapfi` 를 안 주면 `scratch/rapfi-engine/pbrain-rapfi-macos-apple-silicon` 을 쓴다 (Mac 용 실행 파일).
  `config.toml` 과 망 파일이 실행 파일과 같은 폴더에 있어야 한다.
- 오프닝 파일 `ft8_s40_200games.jsonl` 은 (a) 의 측정 국면으로도 쓴다.

복사한 실행 파일 풀기:

```bash
chmod +x scratch/rapfi-engine/pbrain-rapfi-macos-apple-silicon
xattr -dr com.apple.quarantine scratch/rapfi-engine                 # "확인되지 않은 개발자" 차단 해제
```

### 4. Python 환경 (`omok_rules` wheel 빌드 포함)

`train/` 의 `uv sync` 가 `omok_rules` 를 path 의존성으로 maturin 빌드한다 (Rust 필요, 처음 몇 분). torch 는 macOS 용 PyPI 빌드 (MPS) 가 깔린다.

```bash
cd train
uv sync
uv run python -c "import torch, omok_rules; print('mps', torch.backends.mps.is_available(), omok_rules.Mcts)"
```

`omok_rules` 의 Rust 소스를 고친 뒤에는 `uv sync --reinstall-package omok-rules` 로 다시 빌드한다.
wheel 파일만 따로 만들 때 (예: 서버 배포): `cd omok_rules/python && uvx maturin@1.16.0 build --release`
→ `omok_rules/target/wheels/omok_rules-0.1.0-cp39-abi3-macosx_*_arm64.whl`.

## 실행 (train 폴더에서)

공통 경로:

```bash
NEW_MODEL="../scratch/ft_models/NEW_MODEL_DIR"     # ← 15 x 192 모델 폴더 이름으로 바꾼다 (학습이 끝나면 정해짐)
SEP_MODEL=../scratch/ft_models/20261208_133803_ep15    # sep_20815 (10 x 128)
GAMES=../scratch/rapfi_arena/ft8_s40_200games.jsonl
mkdir -p ../scratch/mac
```

### 0. 정밀도 확인 (1분 이내)

```bash
uv run python check_precision.py --model $NEW_MODEL --games $GAMES --device mps --dtype fp16 | tee ../scratch/mac/precision_fp16.log
uv run python check_precision.py --model $NEW_MODEL --games $GAMES --device mps --backend coreml | tee ../scratch/mac/precision_coreml.log
```

inf/nan 이 0 이고 정책 1순위 일치가 99% 안팎이면 (CPU 결과와 비슷하면) 진행한다.

### (a) 수당 시간 (국면 60개 × 5가지 + Core ML, 합쳐 20~30분)

```bash
for d in fp32 fp16; do for v in 0 4; do
  OMOK_BACKEND=torch OMOK_DTYPE=$d uv run python bench_search.py --model $NEW_MODEL --games $GAMES --vct-depth $v --positions 60 \
    | tee ../scratch/mac/bench_new_${d}_vct${v}.log
done; done
OMOK_BACKEND=torch OMOK_DTYPE=fp16 uv run python bench_search.py --model $SEP_MODEL --games $GAMES --vct-depth 4 --positions 60 \
  | tee ../scratch/mac/bench_sep_fp16_vct4.log
for v in 0 4; do
  uv run python bench_search.py --model $NEW_MODEL --games $GAMES --vct-depth $v --positions 60 | tee ../scratch/mac/bench_new_coreml_vct${v}.log
done
grep -h "^모델\|^\[\|^평가" ../scratch/mac/bench_*.log
```

출력: 수당 시간 (전체 / 1,600회를 다 쓴 국면), 그중 신경망 평가 / Rust 트리 / 탐색 밖 (루트 VCT 등), 평가 묶음 크기와 한 번 시간.

### (b) Rapfi 기력 40, 200판

```bash
uv run python arena_rapfi.py --model $NEW_MODEL --level high --vct-depth 4 --sims 1600 --strength 40 \
  --openings-from $GAMES --workers 4 --out ../scratch/mac/arena_coreml_vct4_s40.jsonl | tee ../scratch/mac/arena_coreml_vct4_s40.log
```

- 시작 줄에 `coreml ALL fp16, RustSearch` 가 찍히는지 본다. 기보 첫 줄 config 에도 `backend` / `dtype` / `search` 가 남는다.
- worker 마다 Core ML 모델을 따로 불러 Neural Engine 을 나눠 쓴다 (동시 판 수만큼 느려질 수 있음. 아직 재지 않음).
- `--workers 4`: M4 (성능 코어 4 + 효율 코어 6) 기준. Rapfi 는 1초/수 시간 제한이라 코어가 모자라면 Rapfi 가 약해진다.
  Windows 기준 대결은 24코어에서 `--workers 10` 이었다. 시간 제한과 동시 판 수가 달라 엄밀한 비교는 아니다.
- 예상 시간: 판당 약 40수 중 AI 20수 × (a 의 수당 시간, 4판이 GPU 를 나눠 써서 그보다 느림) + Rapfi 20수 × 1초.
  AI 수당 1초면 200판 / 4판 동시 ≈ 2~3시간. 15 × 192 는 sep_20815 보다 추론이 느리니 (a) 결과를 보고 판단한다.
- 중간에 끊겨도 기보 jsonl 에 끝난 판까지 남는다. 오류 난 판은 `error` / `traceback` 과 함께 기록된다.
