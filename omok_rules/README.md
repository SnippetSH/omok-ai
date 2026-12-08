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
cargo test
```

## Python wheel

abi3(안정 ABI, `abi3-py39`) 로 빌드하므로 wheel 하나가 CPython 3.9 ~ 3.14 이상에서 모두 동작한다.
(free-threaded 빌드 `3.14t` 는 abi3 미지원)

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

## VCF (`core/src/vcf.rs`)

연속 사(四)로 이기는 수순 탐색. 흑 공격자는 금수를 두지 않고(흑 4-4 로 끝나는 수순 불가),
흑 방어자가 금수 자리를 막아야 하면 공격 성공으로 본다. 방어자가 막으면서 반격 사를 만들면 공격자는
그 자리를 막으면서 사를 이어 가야 한다. 후보 수는 "5칸 구간에 내 돌 3개 + 빈칸 2개" 인 곳만 본다.

## VCT (`core/src/vct.rs`)

사 또는 삼급 위협을 이어 이기는 수순 탐색. `find_vct(board, attacker, max_depth=4, max_nodes=100_000, vcf_depth=12)`.

- 위협은 모양이 아니라 결과로 본다: 사 = 5목 자리가 생김, 삼급 위협 = 한 번 더 두면 VCF 가 있음.
- 삼급 위협에 대한 방어 응수: 어떤 방어든 공격자의 VCF 수순 S 를 깨야 하므로, 판의 모든 빈칸에 방어자 돌을 놓고
  S 를 다시 두어 봐서 깨지는 칸만 응수로 본다 (S 의 칸 차지, 반격 사, 방어 돌이 수순 중 강제 차단과 이어져 사가 되는 경우 포함).
  방어자에게 VCF 가 있으면 위협은 실패. 남은 근사: 제한 안에서 못 찾는 긴 방어자 VCF 가 있으면 거짓 승리가 될 수 있다.
- `max_depth` = 공격자의 자유 위협 수 (상대 사를 막는 강제 수는 세지 않음, 0 = VCF 만). 깊이 0 부터 하나씩 늘려 찾는다 (반복 심화).
  `max_nodes` 는 VCT 노드와 내부 VCF 노드의 합. 같은 판에서 실패한 결과는 해시로 기억해 다시 찾지 않는다.

## WASM

`wasm-bindgen` 버전은 CLI 와 정확히 맞아야 한다 (현재 `=0.2.130`).

```powershell
cd omok_rules
cargo build --release --target wasm32-unknown-unknown -p omok-rules-wasm
<wasm-bindgen 0.2.130> --target web --out-dir <출력 폴더> target\wasm32-unknown-unknown\release\omok_rules_wasm.wasm
```
