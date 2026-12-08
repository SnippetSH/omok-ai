# omok_rules

렌주 규칙 기반 오목 판정 라이브러리 (Rust). `ref/omok_rules` 원본의 판정 버그를 고친 재구현.

## 규칙

- 보드: 15×15, 흑 `1` / 백 `-1` / 빈칸 `0`, 1차원 인덱스 = `y * 15 + x`
- 판정 함수는 `(x, y)` 에 **이미 돌이 놓여 있다**고 가정 (빈칸이면 에러)
- 승리: 흑은 정확히 5목, 백은 5목 이상
- 흑 금수: 장목(6목 이상), 4-4(한 줄 4-4 포함), 3-3. 단 5목을 만드는 수는 금수보다 우선
- 사: 한 수 더 두면 정확히 5목이 되는 형태 (`_XXXX_` 열린 사는 사 1개)
- 삼: 한 수 더 두면 열린 사가 되는 형태 (모양만 봄)
- **거짓 금수 미적용**: 열린 사를 만드는 그 한 수가 금수여도 삼으로 센다
- 판 가장자리는 막힌 것으로 취급

## 구성

| 폴더 | 내용 |
|---|---|
| `core/` | 순수 Rust 판정 로직 + 테스트 (`omok-rules-core`) |
| `python/` | pyo3 바인딩, maturin 으로 wheel 빌드 (모듈명 `omok_rules`) |
| `wasm/` | wasm-bindgen 바인딩 (브라우저용) |

## 테스트

```powershell
cd omok_rules
cargo test            # debug 빌드: VCT 방어 응수 최적화를 매번 전수 검사와 대조하는 debug_assert 포함
cargo test --release
```

`core/src/reference/` 는 증분식 판 이전의 구현을 그대로 둔 것이다 (테스트와 `reference` 기능에서만 컴파일).
`equiv_tests.rs` 가 무작위 판에서 새 구현과 결과 (금수 / 승리 칸 / VCF / VCT 수순) 가 같은지 비교한다.
실제 탐색이 부른 호출 기록으로 비교 / 시간 측정:

```powershell
cargo run --release -p omok-rules-core --features reference --example bench_calls -- <호출 기록 파일>
```

호출 기록은 `scratch/rust_mcts/dump_calls.py` 로 만든다 (한 줄 = `kind attacker max_depth max_nodes vcf_depth where board`).

## Python wheel

abi3(안정 ABI, `abi3-py39`) 로 빌드하므로 wheel 하나가 CPython 3.9 ~ 3.14 이상에서 모두 동작한다.
(free-threaded 빌드 `3.14t` 는 abi3 미지원)

`train/` 은 이 폴더를 path 의존성으로 설치한다. `python/pyproject.toml` 의 `tool.uv.cache-keys` 에 Rust 소스를 넣어 두어서
소스를 고친 뒤 `uv sync --reinstall-package omok-rules` 하면 다시 빌드된다 (예전에는 캐시된 빌드가 그대로 깔렸다).

```powershell
cd omok_rules\python
uvx maturin@1.16.0 build --release
```

결과: `omok_rules/target/wheels/omok_rules-0.1.0-cp39-abi3-<platform>.whl`
리눅스 서버용 wheel 은 리눅스(또는 `maturin build --zig` / manylinux 컨테이너)에서 빌드해야 한다.

```python
import omok_rules as r

board = [[0] * 15 for _ in range(15)]   # board[y][x], 또는 길이 225 의 1차원 리스트
board[7][7] = r.BLACK
r.check_win(board, 7, 7)        # 승리 여부
r.is_forbidden(board, 7, 7)     # 흑 금수 여부 (장목 / 4-4 / 3-3, 5목 우선)
r.check_33(board, 7, 7); r.check_44(board, 7, 7); r.check_overline(board, 7, 7)
r.forbidden_points(board)       # 흑이 두면 금수인 빈칸 전체 [(x, y), ...] (탐색용: 판을 한 번만 넘김)

r.win_points(board, r.BLACK)    # 흑이 한 수에 이기는 칸 [(x, y), ...]
r.find_vcf(board, r.WHITE)      # 백 차례 VCF 수순 [(x, y), ...] (짝수 = 공격, 홀수 = 강제 방어) 또는 None
```

## 탐색용 판 (`core/src/pos.rs`, `core/src/line.rs`)

VCF / VCT / MCTS 는 증분식 판 `Pos` 위에서 돈다.

- 5칸 구간 572개마다 흑 / 백 돌 수를 들고 다니며 돌을 놓고 뗄 때 그 칸을 지나는 구간 (최대 20개) 만 고친다.
  "상대 돌 없이 내 돌이 k 개인 구간" 비트셋 (k = 2, 3, 4) 과 칸별 "4개 구간" 수를 함께 고쳐서,
  5목 자리 / 사 후보 / 위협 후보를 판 전체를 훑지 않고 구한다.
- 구간 번호가 예전 구현의 판 훑기 순서 (방향 → y → x) 와 같아서 후보 순서, 노드 수 세기, 찾는 수순이 예전과 똑같다.
- 금수 판정은 그 칸을 지나는 네 줄에서 ±9칸만 떼어 낸 19칸 배열로 한다 (`line.rs`, 판 복사 없음).
  탐색 중에는 가장자리 9칸을 벽으로 두른 판을 같이 들고 다녀 범위 검사 없이 줄을 떼어 낸다.

## VCF (`core/src/vcf.rs`)

연속 사(四)로 이기는 수순 탐색. 흑 공격자는 금수를 두지 않고(흑 4-4 로 끝나는 수순 불가),
흑 방어자가 금수 자리를 막아야 하면 공격 성공으로 본다. 방어자가 막으면서 반격 사를 만들면 공격자는
그 자리를 막으면서 사를 이어 가야 한다. 후보 수는 "5칸 구간에 내 돌 3개 + 빈칸 2개" 인 곳만 본다.

## VCT (`core/src/vct.rs`)

사 또는 삼급 위협을 이어 이기는 수순 탐색. `find_vct(board, attacker, max_depth=4, max_nodes=100_000, vcf_depth=12)`.

- 위협은 모양이 아니라 결과로 본다: 사 = 5목 자리가 생김, 삼급 위협 = 한 번 더 두면 VCF 가 있음.
- 삼급 위협에 대한 방어 응수: 어떤 방어든 공격자의 VCF 수순 S 를 깨야 하므로, 판의 모든 빈칸에 방어자 돌을 놓고
  S 를 다시 두어 봐서 깨지는 칸만 응수로 본다 (S 의 칸 차지, 반격 사, 방어 돌이 수순 중 강제 차단과 이어져 사가 되는 경우 포함).
  방어자에게 VCF 가 있으면 위협은 실패. 방어자 VCF 는 깊이 20 (끝까지) 으로 찾고, 깊이나 노드 제한에 걸려 "없음" 을
  확인하지 못하면 (모름) 있는 것으로 보고 위협을 실패로 친다. 그래서 제한은 VCT 를 놓치는 쪽으로만 작용하고 거짓 승리를 만들지 않는다.
- `max_depth` = 공격자의 자유 위협 수 (상대 사를 막는 강제 수는 세지 않음, 0 = VCF 만). 깊이 0 부터 하나씩 늘려 찾는다 (반복 심화).
  `max_nodes` 는 VCT 노드와 내부 VCF 노드의 합. 같은 판에서 실패한 결과는 해시로 기억해 다시 찾지 않는다.
- 응수 후보를 빈칸마다 S 를 다시 두어 보는 대신, S 를 방어 돌 없이 한 번 다시 두면서 "방어 돌이 놓이면 판정이 바뀔 수 있는 칸"
  (S 의 칸, 공격자 승리 칸과 그 구간, 흑 금수 판정이 보는 줄, 방어자의 막는 수 주변 3개 구간 등) 만 모으고 그 칸만 실제로 다시 둔다.
  나머지 칸은 방어 돌 없을 때와 결과가 같다 (방어자의 사가 되는 칸만 따로 확인). 결과는 전수 검사와 같다.
- `verify_vct_move(board, attacker, x, y, max_depth=4, max_nodes=100_000, vcf_depth=12)`: 루트 안전장치.
  그 수가 사면 강제 응수 뒤 다음 수로 이어 가고, 삼급 위협이면 응수 후보를 줄이지 않고 방어자가 둘 수 있는 모든 칸에 두어 본 뒤
  공격자에게 다시 VCT 가 있어야 True. 응수 추리기 (위 두 항목) 의 구현 실수를 잡는다. 엔진은 루트 VCT 수를 두기 전에 부른다.

## MCTS (`core/src/mcts.rs`, Python `omok_rules.Mcts`)

`train/search.py` 의 PUCT 탐색 (MCTS-Solver, 트리 안 VCF / VCT, 가상 패배 묶음, 상대 승리 수순 칸 후보 추가) 을 옮긴 것.
신경망은 부르는 쪽이 평가한다 (`train/search.py` 의 `RustSearch`).

```python
t = r.Mcts(board, to_move, vct_depth=4)      # 설정값 이름은 search.Search 의 상수와 같음
while 탐색할 동안:
    boards, sides = t.select(8)              # 평가할 잎: 판마다 225 바이트 (int8 실제 색), 둘 차례
    sims += t.feed(evals)                    # 판마다 float32 226 개 = 정책 logit 225 + 가치 (-1 ~ 1), 둘 차례 기준
t.root_stats(); t.loss_lengths()             # 수 고르기 (온도 / margin / 확정 패배 시 버티는 수) 는 Python 이 한다
```

모델 구조나 입력 인코딩이 바뀌어도 "판 → logit 225 + 가치" 형식만 맞으면 Rust 쪽은 그대로다.

## WASM

`wasm-bindgen` 버전은 CLI 와 정확히 맞아야 한다 (현재 `=0.2.130`).

```powershell
cd omok_rules
cargo build --release --target wasm32-unknown-unknown -p omok-rules-wasm
<wasm-bindgen 0.2.130> --target web --out-dir <출력 폴더> target\wasm32-unknown-unknown\release\omok_rules_wasm.wasm
```
