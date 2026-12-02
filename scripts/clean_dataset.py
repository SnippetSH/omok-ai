"""레거시 데이터셋(dataset/merged_dataset_1.npz)을 정리한다.

입력 형식 (확인된 사항)
- inputs : (N, 15, 15) int8, board[y][x]. 항상 "둘 차례인 쪽 = +1, 상대 = -1" 로 정규화돼 있음
- outputs: (N, 15, 15) int8, 정답 수 위치 1 (일부 샘플은 전부 0)

처리
1. 샘플 제거: 정답 없음 / 빈 판 / 정답 칸이 이미 차 있음 / 이미 5목이 있는 판 /
   흑 차례(흑백 돌 수가 같은 판)인데 정답이 렌주 금수인 경우
2. 같은 판끼리 묶어서 정답을 확률 분포(정답 수별 횟수)로 합침

출력 (np.savez_compressed, allow_pickle 없이 로드 가능)
- boards       : (M, 15, 15) int8      고유 보드 (+1 = 둘 차례)
- policy_ptr   : (M+1,) int64          보드 i 의 정답은 policy_pos/count[ptr[i]:ptr[i+1]]
- policy_pos   : (K,) uint8            정답 칸 (y*15 + x)
- policy_count : (K,) int32            그 칸이 정답이었던 횟수
- n_samples    : (M,) int32            보드 i 에 합쳐진 샘플 수 (= count 합)
- stone_diff   : (M,) int16            (+1 돌 수) - (-1 돌 수). 정상 대국이면 0(흑 차례) 또는 -1(백 차례)
- n_stones     : (M,) int16            놓인 돌 수

사용
    uv run --with numpy --with omok_rules/target/wheels/<wheel> python scripts/clean_dataset.py \
        dataset/merged_dataset_1.npz dataset/merged_dataset_1_clean.npz

학습 시에는 dense_policy() 로 (B, 225) 확률 분포를 만든다.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

SIZE = 15
CELLS = SIZE * SIZE


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def has_five(boards: np.ndarray, color: int) -> np.ndarray:
    """(B, 15, 15) 보드마다 color 의 5목(이상)이 있는지"""
    m = boards == color
    out = np.zeros(len(boards), bool)
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        h, w = SIZE - 4 * abs(dy), SIZE - 4 * dx
        acc = None
        for k in range(5):
            y0 = (0 if dy >= 0 else 4) + k * dy
            sl = m[:, y0:y0 + h, k * dx:k * dx + w]
            acc = sl if acc is None else acc & sl
        out |= acc.any((1, 2))
    return out


def board_hash(flat: np.ndarray) -> np.ndarray:
    """(B, 225) int8 → int64 해시 (정렬/그룹핑용, 이후 실제 값으로 검증)"""
    w = np.random.default_rng(20241202).integers(1, 2**62, size=CELLS, dtype=np.int64)
    out = np.empty(len(flat), np.int64)
    for s in range(0, len(flat), 500_000):
        out[s:s + 500_000] = ((flat[s:s + 500_000].astype(np.int64) + 1) * w).sum(1)
    return out


def black_forbidden_mask(flat: np.ndarray, target: np.ndarray, black_to_move: np.ndarray) -> np.ndarray:
    """흑 차례 샘플 중 정답 수가 렌주 금수인 것"""
    import omok_rules as rules

    bad = np.zeros(len(flat), bool)
    for i in np.flatnonzero(black_to_move):
        b = flat[i].tolist()          # 흑 차례 → +1 = 흑 (omok_rules 와 같은 표기)
        t = int(target[i])
        b[t] = 1
        if rules.is_forbidden(b, t % SIZE, t // SIZE):
            bad[i] = True
    return bad


def dense_policy(data, idx: np.ndarray) -> np.ndarray:
    """정리된 npz(data)에서 보드 idx 들의 정답 확률 분포 (len(idx), 225) float32"""
    ptr, pos, cnt = data["policy_ptr"], data["policy_pos"], data["policy_count"]
    out = np.zeros((len(idx), CELLS), np.float32)
    for r, i in enumerate(idx):
        a, b = ptr[i], ptr[i + 1]
        out[r, pos[a:b]] = cnt[a:b]
    out /= out.sum(1, keepdims=True)
    return out


def clean(src: Path, dst: Path) -> None:
    log(f"load {src}")
    with np.load(src, allow_pickle=False) as d:
        X = d["inputs"].reshape(-1, CELLS)
        Y = d["outputs"].reshape(-1, CELLS)
    n = len(X)
    log(f"samples: {n:,}")

    ycnt = Y.sum(1, dtype=np.int32)
    target = Y.argmax(1)
    n_stones = (X != 0).sum(1, dtype=np.int16)
    stone_diff = (X == 1).sum(1, dtype=np.int16) - (X == -1).sum(1, dtype=np.int16)
    del Y

    keep = np.ones(n, bool)

    def drop(mask: np.ndarray, reason: str) -> None:
        nonlocal keep
        k = int((keep & mask).sum())
        keep &= ~mask
        log(f"drop {k:>10,}  {reason}")

    drop(ycnt != 1, "정답 없음 (또는 정답이 1개가 아님)")
    drop(n_stones == 0, "빈 판")
    drop(X[np.arange(n), target] != 0, "정답 칸에 이미 돌이 있음")

    five = np.zeros(n, bool)
    for s in range(0, n, 1_000_000):
        B = X[s:s + 1_000_000].reshape(-1, SIZE, SIZE)
        five[s:s + 1_000_000] = has_five(B, 1) | has_five(B, -1)
    drop(five, "이미 5목이 있는 판")

    log("렌주 금수 검사 (흑 차례 샘플)")
    drop(black_forbidden_mask(X, target, keep & (stone_diff == 0)), "흑 차례인데 정답이 렌주 금수")

    idx = np.flatnonzero(keep)
    log(f"남은 샘플: {len(idx):,}")

    # 같은 판끼리 묶기
    h = board_hash(X[idx])
    order = np.argsort(h, kind="stable")
    idx, h = idx[order], h[order]
    starts = np.flatnonzero(np.r_[True, h[1:] != h[:-1]])
    group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(idx)]))
    rep = idx[starts]
    if not np.array_equal(X[idx], X[rep[group]]):
        raise RuntimeError("해시 충돌 발견: 다른 보드가 같은 그룹에 묶였음")
    m = len(starts)
    log(f"고유 보드: {m:,}")

    # (보드, 정답 칸) 별 횟수 → CSR
    key = group.astype(np.int64) * CELLS + target[idx]
    ukey, ucnt = np.unique(key, return_counts=True)
    g = ukey // CELLS
    policy_pos = (ukey % CELLS).astype(np.uint8)
    policy_count = ucnt.astype(np.int32)
    policy_ptr = np.zeros(m + 1, np.int64)
    np.add.at(policy_ptr, g + 1, 1)
    policy_ptr = np.cumsum(policy_ptr)
    n_samples = np.bincount(group, minlength=m).astype(np.int32)

    moves_per_board = np.diff(policy_ptr)
    top_share = np.maximum.reduceat(policy_count, policy_ptr[:-1]) / n_samples
    log(f"보드당 서로 다른 정답 수: 1개 {int((moves_per_board == 1).sum()):,} / 2개 이상 {int((moves_per_board > 1).sum()):,} (최대 {moves_per_board.max()})")
    log(f"보드당 샘플 수: 1개 {int((n_samples == 1).sum()):,} / 2개 이상 {int((n_samples > 1).sum()):,} (최대 {n_samples.max():,})")
    log(f"최다 정답 비율 평균 {top_share.mean():.3f}")
    sd = stone_diff[rep]
    log("stone_diff 분포 (고유 보드): " + ", ".join(f"{v:+d}: {c:,}" for v, c in zip(*np.unique(np.clip(sd, -5, 5), return_counts=True))) + "  (±5 는 ±5 이상 포함)")

    dst.parent.mkdir(parents=True, exist_ok=True)
    log(f"save {dst}")
    np.savez_compressed(
        dst,
        boards=X[rep].reshape(-1, SIZE, SIZE),
        policy_ptr=policy_ptr,
        policy_pos=policy_pos,
        policy_count=policy_count,
        n_samples=n_samples,
        stone_diff=sd,
        n_stones=n_stones[rep],
    )
    log(f"done ({dst.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔에서 한글 로그 깨짐 방지
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    clean(Path(sys.argv[1]), Path(sys.argv[2]))
