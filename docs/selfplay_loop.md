# 자가대국 루프 (재라벨링 + Rapfi 증류)

> 코드: `train/loop.py` (전체), `selfplay.py` / `label.py` / `loopdata.py` / `train_loop.py` (단계별), `teacher.py` (Rapfi 분석)
> 작성: 2026-12-09, Mac mini M4 에서 작은 규모로 한 바퀴를 끝까지 돌려 확인했다. 기력이 실제로 오르는지는 아직 재지 않았다 (6절).

---

## 1. 왜 하는가

지금까지는 "기보에서 둔 수" 와 "그 판의 승패" 만 배웠다. 15 × 192 모델이 1단계에서 6에폭에 가치 loss 가 바닥을 찍은 것처럼,
망을 키워도 정답이 그대로면 더 오르지 않는다. 이 루프는 정답 자체를 더 좋은 것으로 바꾼다.

| 정답 | 예전 | 루프 |
|---|---|---|
| 정책 | 그 국면에서 둔 수 | AI 탐색의 방문 분포 (재라벨링) + Rapfi 상위 수 (증류) |
| 가치 | 그 판의 승패 | 승패 + AI 탐색의 승률 + Rapfi 평가값 → 승률 |

작은 시험 (115판, 4,975 국면) 에서 지금 모델 (bigep6_15) 과 Rapfi 가 어긋나는 정도:
- 모델 1순위 수가 Rapfi 1순위와 같은 비율 약 50%
- 모델 승률과 Rapfi 승률의 차이 (절댓값 평균) 약 0.20
- 강제 승패가 아닌 국면에서 AI 탐색 승률과 Rapfi 승률의 차이 평균 0.16 (상관 0.73)

---

## 2. 한 바퀴

| 단계 | 스크립트 | 하는 일 | 출력 (`run/iterNNN/`) |
|---|---|---|---|
| gen | `selfplay.py` | 최고 모델로 자가대국 70% + AI 대 Rapfi 30%. 수마다 방문 분포 / 승률을 남긴다 | `games.jsonl` |
| label | `label.py` | 국면마다 Rapfi 평가값과 상위 3수 (노드 10만) | `labeled.jsonl` |
| data | `loopdata.py` | 학습용 npz (정답 재료를 따로 저장) | `data.npz` |
| train | `train_loop.py` | 최고 모델에서 이어서 학습 (최근 8바퀴 + 예전 Rapfi 자가대국 데이터 30%) | `cand/` |
| gate | `arena.py` | 새 모델 대 최고 모델, 균형 오프닝 100개 × 2판, 탐색 800회. 점수율 50% 이상이면 최고 모델을 바꾼다 | `gate.jsonl` |

정한 것과 이유
- **탐색 횟수 섞기**: 수마다 25% 확률로 1,200회, 아니면 200회. 1,200회 탐색한 수만 정책 정답으로 쓴다. 나머지는 판을 빨리 끝내 승패 정답을 늘린다.
- **Rapfi 대국**: Rapfi 는 기력 100, 수당 노드 20만. 오프닝 하나로 흑백 두 판. Rapfi 차례의 국면도 25% 는 AI 가 탐색만 해서 방문 분포를 남긴다.
- **오프닝**: 모델 확률로 뽑은 4 ~ 8수 중 모델이 본 흑 승률이 30 ~ 70% 인 것. 범위를 안 걸면 자가대국의 흑 승이 26 : 7 로 쏠렸다 (건 뒤 18 : 9).
- **다양성**: 오프닝 뒤 8수 동안 온도 0.8. 탐색 트리에 무작위 잡음은 넣지 않는다 (Rust 트리를 고쳐야 한다). 모델이 안 보던 수는 Rapfi 상위 수가 정책 정답에 넣어 준다.
- **정답 섞는 비율** (`train_loop.py`): 정책 = 탐색 0.5 : Rapfi 0.5, 가치 = 승패 0.3 : 탐색 0.2 : Rapfi 0.5. 재료가 없는 국면은 있는 것만으로 평균한다.
- **Rapfi 평가 → 승률**: sigmoid(평가 / 200), 강제 승패 (±M) 는 1 / 0. 상위 수의 가중치는 exp((승률 − 1순위 승률) / 0.1).
- **검증에서 진 모델**: 버리고, 다음 바퀴는 다시 최고 모델에서 더 많은 데이터로 학습한다.

---

## 3. 쓰는 법 (train 폴더에서)

```bash
uv run python loop.py --run ../scratch/loop/run1 --init ../scratch/big_model/bigep6_15 --iters 4
uv run python loop.py --run ../scratch/loop/run1 --iters 4      # 이어서 4바퀴 더
```

- 상태는 `run/state.json` (최고 모델, 다음 바퀴, 바퀴별 기록). 바퀴가 끝날 때마다 요약 표를 찍는다.
- 도중에 끊겨도 다시 실행하면 끊긴 단계부터 한다. gen 이 끊기면 그때까지의 기보를 `games_prevN.jsonl` 로 남겨 같이 쓴다. label 은 붙인 판 다음부터 한다.
- 멈추려면 run 폴더에 `STOP` 파일을 만든다 (지금 단계가 끝난 뒤 멈춤).
- `--seed-games 기보.jsonl ...`: 이미 있는 기보 (Rapfi 와의 대결 기보 등) 를 이번 실행의 첫 바퀴에 같이 라벨링해서 넣는다.
- 자주 바꿀 만한 것: `--gen-minutes 60`, `--rapfi-ratio 0.3`, `--label-nodes 100000`, `--reuse 4`, `--lr 2e-4`, `--gate-sims 800`, `--gate-openings 100`, `--gate-score 0.5`.
  정답 비율은 `--train-args "--v-r 0.7 --v-z 0.2 --v-q 0.1"` 처럼 넘긴다.
- 최고 모델을 서버에 쓰려면 `state.json` 의 `best` 폴더 (`model_structure.json` + `model_weights.pt`) 를 그대로 쓴다.

단계만 따로

```bash
uv run python selfplay.py --model M --minutes 60 --workers 4 --out games.jsonl
uv run python selfplay.py --model M --relabel 예전기보.jsonl --full-prob 1 --out relabeled.jsonl   # 예전 기보를 지금 모델로 다시 탐색
uv run python label.py games.jsonl --out labeled.jsonl
uv run python loopdata.py labeled.jsonl --out data.npz
uv run python train_loop.py --init M --data data.npz --anchor ../dataset/rapfi_s100_o16_bg_v1.npz --out cand
```

`label.py` 는 `arena.py` / `arena_rapfi.py` 의 기보도 받는다 (예: Rapfi 기력 100 에 진 판들). 그 기보에는 방문 분포가 없으므로 Rapfi 재료만 붙는다.
방문 분포까지 붙이려면 `selfplay.py --relabel` 을 먼저 돌리고 그 출력을 `label.py` 에 넣는다.

---

## 4. 잰 값 (Mac mini M4, bigep6_15)

| 단계 | 설정 | 속도 |
|---|---|---|
| gen | 4판 동시, Core ML | 분당 약 830 국면 (시간당 약 5만). 8판 동시도 같았다 (Neural Engine 이 4 에서 포화) |
| label | Rapfi 8개, 노드 20만, 상위 3수 | 분당 약 700 국면. 실패 0 / 115판 |
| label (Rapfi 1개) | 노드 10만 | 국면당 약 190 ms (20만의 절반쯤) |
| train | MPS fp32, 묶음 256 | step 당 1.27초 (초당 약 200 국면). autocast fp16, channels_last 는 빨라지지 않았다 |

기본 설정의 한 바퀴 예상 (잰 값으로 계산한 것. 한 바퀴를 통째로 재지는 않았다)
- gen 60분 → 약 5만 국면
- label: 노드 10만, Rapfi 10개로 30 ~ 40분
- train: 약 1,060 step × 1.27초 = 약 22분
- gate: 200판 × 탐색 800회, 약 20분
- 합쳐서 2시간 15분 ~ 2시간 30분. 하룻밤 (8시간) 에 3바퀴쯤.

---

## 5. 데이터 형식

기보 (`games.jsonl`, 한 줄 = 한 판). `arena_rapfi.py` 의 기보와 같은 키에 `plies` 를 더했다.

```
{"k", "kind": "self" | "rapfi" | "relabel", "ai_black", "winner": 1 | -1 | 0, "moves", "opening_plies",
 "plies": [오프닝 뒤 수마다 {"why", "full", "v": {칸: 방문 횟수} | null, "q": 둘 차례 쪽 승률 | null}]}
```

- `why`: `search` 탐색 / `win` 5목 / `block` 상대 사 막기 / `vcf`, `vct` 강제 승리 수순 / `rapfi` Rapfi 가 둔 수 (탐색 안 함)
- 규칙으로 정해진 수는 `v` 가 그 수 하나, 강제 승리면 `q` = 1. 탐색이 확정 패배로 끝나면 `v` 는 없고 `q` = 0.
- `labeled.jsonl` 은 여기에 `"rapfi": [국면마다 [[칸, 평가 문자열], ...]]` 를 더한 것.

npz (`loopdata.py`): `boards` (+1 = 둘 차례) / `black` / `game` / `z`, `q`, `r` (없으면 nan) / `m_*` (탐색 방문 분포, CSR) / `r_*` (Rapfi 상위 수, CSR).
예전 형식 npz 는 `loopdata.load_old` 가 같은 모양으로 읽는다 (둔 수 → `r_*`, 승패 → `z`).

---

## 6. 아직 모르는 것 / 주의할 점

- **기력이 오르는지는 재지 않았다.** 확인한 것은 한 바퀴가 끝까지 도는 것과, 4,975 국면 중 3,935개로 132 step 학습했을 때 학습에 안 쓴 28판 (1,040 국면) 에서
  정책 loss 1.64 → 1.47, 가치 loss 0.67 → 0.48, Rapfi 승률과의 차이 0.200 → 0.187, 승패 맞춤 72.9% → 74.5% 로 움직인 것까지다.
  판단은 실제로 몇 바퀴 돌린 뒤 `balanced6_100.jsonl` 로 bigep6_15 와 맞대결 (탐색 2,000회) 해서 한다.
- **검증 맞대결은 거칠다.** 200판의 오차는 ±7%p 정도라, 기준 50% 는 "뚜렷이 나빠진 모델을 거르는" 정도다. 같은 100개 오프닝을 매번 쓰는 것도 감안한다.
- **Rapfi 평가 → 승률 배율.** Rapfi 내부 값인 200 을 썼다. 시험 기보에서 실제 결과에 가장 잘 맞는 배율은 433 이었다
  (강제 승패가 아닌 1,711 국면. 두는 쪽이 Rapfi 가 아니라 탐색 횟수를 줄인 AI 라서 평가만큼 결과가 안 갈린다).
  Rapfi 가 강제 승패로 본 국면 2,606개는 실제 결과와 99.0% 같았다. 배율은 `loopdata.py --eval-scale` 로 바꾼다.
- **Rapfi 가 천장이다.** 가치 정답의 절반이 Rapfi 평가라, Rapfi 에 가까워질수록 이 재료의 이득은 줄어든다. 그때는 `--v-r` 을 낮춘다.
- **Core ML 캐시.** 새 모델마다 변환본 150 MB 가 `~/Library/Caches/omok-ai/coreml` 에 생긴다. 검증에서 진 모델과 밀려난 최고 모델의 것은 `loop.py` 가 지운다.
- **Windows 에서는 돌려 보지 않았다.** 코드는 기기를 가리지 않게 썼지만 (CUDA 면 bf16 autocast), 확인은 Mac 에서만 했다.
- **gen 과 label 을 동시에 돌리지 않는다.** gen 은 CPU 를 한 코어쯤만 쓰므로 (나머지는 Neural Engine 대기) 겹치면 한 바퀴가 30분쯤 줄 수 있다.
