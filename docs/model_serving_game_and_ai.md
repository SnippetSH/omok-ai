# model_serving: 게임 규칙 처리 & AI 수 선택 방식

> 출처: `ref/model_serving/blom_ai` (읽기 전용 참고 코드)
> 대상 파일: `ai/ai_predict.py`, `utils/preprocessing.py`, `utils/prohibited_move.py`

---

## 0. 보드 표현

- 15×15 2차원 리스트, `board[y][x]` 순서로 접근 (행 = y, 열 = x)
- 값: `1` = 흑, `-1` = 백, `0` = 빈칸
- 사용자 색을 `turn`(1 또는 -1)이라 하면 AI는 항상 **`-turn`** 색으로 둔다.

---

## 1. 게임 규칙 처리

한 턴 = **사용자 한 수 + AI 한 수** (단, AI 선공의 첫 턴은 AI 한 수만).

### 1.1 선공/후공

| 사용자 색 | 진행 |
|---|---|
| 흑 (`1`) | 사용자가 빈 판에 선공, AI는 백으로 응수 |
| 백 (`-1`) | 빈 판에서 AI가 흑으로 선공 → 이후 사용자 수 + AI 응수 반복 |

다음 경우는 잘못된 진행으로 거부한다.
- 사용자가 백인데 빈 판에 직접 두려 함
- 사용자가 흑인데 AI 선공을 요청함
- 판이 비어 있지 않은데 AI 선공을 요청함

### 1.2 착수 검증

```python
# 판 범위
if not (0 <= x < 15 and 0 <= y < 15):
    reject()

# 이미 돌이 있는 자리
if board[y][x] != 0:
    reject("Position already occupied")
```

### 1.3 수 적용 & AI 응수

```python
board[y][x] = turn                     # 사용자 수 반영 (AI 선공 턴이면 생략)

temperature, epsilon = preprocess(difficulty)
x, y = predict(model, board, [], temperature, epsilon)
previous_predict = [(x, y)]

# AI가 흑(= 사용자가 백)일 때만 금수 검사
if turn == -1:
    while True:
        if handle_prohibited_move(board, x, y):
            # 금수면 지금까지 나온 후보들을 제외하고 다시 예측
            x, y = predict(model, board, previous_predict, temperature, epsilon)
            previous_predict.append((x, y))
        else:
            break

board[y][x] = -turn                    # AI 수 반영
```

### 1.4 금수 판정 (`utils/prohibited_move.py`)

외부 네이티브 라이브러리 `server_ai` (`TEAM-BLOM/blom-logic-lib` wheel) 사용.

```python
import server_ai as sa

def handle_prohibited_move(board, position_x, position_y) -> bool:
    input_board = [0] * 225
    for i in range(15):
        for j in range(15):
            input_board[i * 15 + j] = board[i][j]   # 1차원 평탄화 (row-major)

    input_board[position_y * 15 + position_x] = 1   # 후보 위치에 흑돌을 가정
    obj_board = sa.init_board(input_board)
    obj_check = sa.init_check(obj_board, position_x, position_y)

    return sa.check_33(obj_check) or sa.check_44(obj_check)
```

- 흑 기준 **3-3, 4-4만** 금수로 본다. **장목(6목 이상)은 검사하지 않는다.**
- 후보 위치를 항상 `1`(흑)로 놓고 검사 → AI가 흑일 때만 의미가 있음.

### 1.5 규칙상 빠진 부분 (구현 시 주의)
- **승패(5목) 판정 없음** — 게임 종료를 판단하지 않는다.
- **사용자 수의 금수 검사 없음** (사용자가 흑이어도 3-3/4-4/장목 허용).
- 금수 재예측 루프에 상한이 없음 → 이론상 무한 루프 가능.
- 판이 꽉 찬 경우(무승부) 처리 없음.

---

## 2. AI 수 선택 방식 (`ai/ai_predict.py`)

```python
def predict(model, board, previous, temp, epsil) -> (x, y)
```
- `previous`: 제외할 후보 좌표 목록 (금수 재예측용)

### 2.1 오프닝 규칙 (모델 호출 전)

```python
target_x, target_y = 첫 번째 흑돌 위치 (없으면 (0, 0))
black_cnt = 흑돌 수
white_cnt = 백돌 수

# 흑 1개, 백 0개 → AI가 백으로 두 번째 수
if black_cnt == 1 and white_cnt == 0:
    move = [(-1,-1),(0,-1),(1,-1),(-1,0),(1,0),(-1,1),(0,1),(1,1)]
    r = np.random.randint(0, 8)
    if (target_x, target_y) == (7, 7):
        return 7 + move[r][0], 7 + move[r][1]   # 중앙 흑의 8방향 중 랜덤 인접칸
    else:
        return 7, 7                             # 흑이 중앙이 아니면 중앙 차지

# 빈 판 → AI 흑 첫 수는 무조건 중앙
if black_cnt == 0 and white_cnt == 0:
    return 7, 7
```

### 2.2 모델 추론

```python
input_board = np.expand_dims(board, axis=(0, -1)).astype(np.float32)  # (1, 15, 15, 1)
output = model.predict(input_board, verbose=0).squeeze().reshape((15, 15))

nonzero = np.count_nonzero(board)
if nonzero > 15:
    output = apply_temperature(output, temperature=temp)
```

- 모델 입력은 **원본 보드 그대로** (`1`/`-1`/`0`). 둘 차례가 흑인지 백인지 정규화(색 반전)하지 않는다.
- 출력: 225칸 점수 → 15×15 맵.

```python
def apply_temperature(logits, temperature):
    scaled = logits / temperature
    exp = np.exp(scaled)
    return exp / np.sum(exp)       # softmax(logits / T)
```
- 돌이 **16개 이상**일 때만 적용. T가 작을수록 분포가 뾰족해져 최선수에 집중.

### 2.3 근접 가중치 마스크

```python
def binary_mask(board):
    mask = board != 0
    A = binary_dilation(mask, structure=np.ones((3, 3))).astype(int)   # 거리 1
    B = binary_dilation(mask, structure=np.ones((5, 5))).astype(int)   # 거리 2
    B[(A == 1) & (B == 1)] = 2
    return B        # 2: 돌과 인접(1칸), 1: 2칸 이내, 0: 그 밖

A = binary_mask(np.array(board))
output[A == 2] += 1e-3
output[A == 1] += 1e-4
```
- 기존 돌 근처에 아주 작은 보너스 → 모델 점수가 비슷할 때 **돌 근처를 우선**하는 타이브레이커 역할.

### 2.4 빈칸만 남기기 & 가장자리 감점

```python
output[board != 0] = 0                 # remove_nonzero: 이미 돌 있는 칸 제거
mod = output.copy()

if nonzero < 5:          # 극초반: 중앙 5×5(인덱스 5~9) 밖 감점
    mod[[0,1,2,3,4,10,11,12,13,14], :] -= 1e-7
    mod[:, [0,1,2,3,4,10,11,12,13,14]] -= 1e-7
elif nonzero < 10:       # 초반: 0~2, 10~12 행/열 감점
    mod[[0,1,2,10,11,12], :] -= 1e-7
    mod[:, [0,1,2,10,11,12]] -= 1e-7
elif nonzero < 21:       # 중반 초입: 0, 12 행/열만 미세 감점
    mod[[0,12], :] -= 1e-9
    mod[:, [0,12]] -= 1e-9

for x, y in previous:    # 금수 등으로 배제된 후보 제거
    if x >= 0 and y >= 0:
        mod[y][x] = 0
```
- 감점 인덱스가 좌우 비대칭(13, 14 는 nonzero<10 구간에서 빠짐)인 점은 원본 그대로.
- 제거된 칸을 `0`으로 두므로, 모든 빈칸 점수가 0 이하가 되는 극단적 상황에선 돌이 있는 칸이 다시 뽑힐 여지가 있음.

### 2.5 최종 선택: ε-greedy + top-k

```python
def epsilon_greedy(probs, epsilon):
    if np.random.rand() < epsilon:
        return top_k_sampling(probs)                         # 탐험
    return np.unravel_index(np.argmax(probs), probs.shape)   # 최선수

def top_k_sampling(probs, k=3):
    flat = probs.flatten()
    top_k = np.argpartition(flat, -k)[-k:]
    return np.unravel_index(np.random.choice(top_k), probs.shape)  # 상위 3개 중 균등 랜덤

y, x = epsilon_greedy(mod, epsilon=epsil)
return x, y
```

### 2.6 난이도 → (temperature, epsilon) (`utils/preprocessing.py`)

| difficulty | temperature | epsilon |
|---|---|---|
| < 20 | 0.5 | 0.15 |
| 20 – 39 | 0.3 | 0.12 |
| 40 – 59 | 0.3 | 0.10 |
| 60 – 79 | 0.2 | 0.10 |
| 80 – 99 | 0.1 | 0.10 |
| 100 – 119 | 0.1 | 0.08 |
| 120 – 159 | 0.08 | 0.08 |
| 160 – 179 | 0.06 | 0.06 |
| ≥ 180 | 0.05 | 0.05 |

- 난이도가 바꾸는 것은 **랜덤성뿐**이다 (모델은 동일).
- 실질적인 약화 요인은 **epsilon** (5~15% 확률로 상위 3수 중 랜덤).
- temperature는 softmax 단조성 때문에 argmax 결과를 바꾸지 않고, top-k 후보 집합도 바꾸지 않는다. 즉 **현재 로직에서 temperature는 최종 선택에 거의 영향이 없다** (작은 보너스/감점과의 상대 크기만 달라짐).

### 2.7 전체 흐름 요약

```
board ─┬─ 빈 판? ───────────────────────────────► (7,7)
       ├─ 흑1·백0? ─ 흑이 중앙? ─ 예 ─► 중앙 인접 8칸 중 랜덤
       │                        └ 아니오 ─► (7,7)
       └─ 그 외
            model.predict → 15×15 점수
            → (돌 16개 이상) softmax(T)
            → 근접 보너스 (+1e-3 / +1e-4)
            → 돌 있는 칸 0
            → 초반 가장자리 감점
            → previous 후보 0
            → ε 확률: 상위3 랜덤 / 1-ε: argmax
            → (x, y)
       AI가 흑이면 3-3/4-4 검사 → 금수면 previous 에 추가 후 재예측
```
