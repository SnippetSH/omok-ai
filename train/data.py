"""omok_dataset_v2.npz 로더 (scripts/build_dataset.py 출력 형식, v1 도 읽음).

정답은 CSR 형식(policy_ptr / policy_pos / policy_count)으로 저장돼 있어
배치마다 (B, 225) 확률 분포로 펼친다. 데이터 전체를 GPU 에 올려 두고 GPU 에서 배치를 만든다.
가치 정답: value_win / value_loss (보드별 둘 차례인 쪽 승/패 수). v1 파일에는 없어서 0/0 (= 가치 정답 없음).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

SIZE = 15
CELLS = SIZE * SIZE
SOURCE_NAMES = {0: "legacy", 1: "renju", 2: "standard", 3: "freestyle15", 4: "rapfi"}  # 4 = scripts/build_rapfi_dataset.py


@dataclass
class OmokData:
    boards: torch.Tensor      # (M, 15, 15) int8
    source: torch.Tensor      # (M,) int8
    normal: torch.Tensor      # (M,) bool  stone_diff ∈ {0, -1}
    black: torch.Tensor       # (M,) bool  흑 차례 (stone_diff == 0)
    value_win: torch.Tensor   # (M,) float32  둘 차례인 쪽이 이긴 샘플 수
    value_loss: torch.Tensor  # (M,) float32  진 샘플 수 (둘 다 0 이면 가치 정답 없음)
    game_id: torch.Tensor     # (M,) int64  Gomocup 최소 대국 id, 레거시 -1
    ptr: torch.Tensor         # (M+1,) int64
    pos: torch.Tensor         # (K,) int64
    weight: torch.Tensor      # (K,) float32  정답 칸 횟수 (이긴 쪽 가중치 반영)

    @property
    def device(self) -> torch.device:
        return self.boards.device

    def __len__(self) -> int:
        return len(self.boards)

    def policy(self, idx: torch.Tensor) -> torch.Tensor:
        """보드 idx 들의 정답 분포 (B, 225), 각 행 합 = 1"""
        start, end = self.ptr[idx], self.ptr[idx + 1]
        n = end - start
        row = torch.repeat_interleave(torch.arange(len(idx), device=self.device), n)
        offset = torch.arange(int(n.sum()), device=self.device) - torch.repeat_interleave(n.cumsum(0) - n, n)
        entry = torch.repeat_interleave(start, n) + offset
        y = torch.zeros(len(idx), CELLS, device=self.device)
        y.index_put_((row, self.pos[entry]), self.weight[entry], accumulate=True)
        return y / y.sum(1, keepdim=True)

    def value(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(승률 정답 win / (win + loss), 정답 있음 mask) — 정답 없는 보드의 승률은 0"""
        w, l = self.value_win[idx], self.value_loss[idx]
        n = w + l
        return w / n.clamp(min=1), n > 0


def load(path: str, device: torch.device, sources: list[int] | None = None,
         normal_only: bool = False, winner_weight: float = 1.0, limit: int | None = None) -> OmokData:
    """winner_weight: Gomocup 에서 이긴 쪽이 둔 수에 곱할 가중치 (1.0 = 구분 없음)
    normal_only: stone_diff ∈ {0,-1} 인 판만 (그 외는 흑/백 차례를 알 수 없음)"""
    with np.load(path, allow_pickle=False) as d:
        boards, source, stone_diff = d["boards"], d["source"], d["stone_diff"]
        ptr, pos, cnt, win = d["policy_ptr"], d["policy_pos"], d["policy_count"], d["policy_win"]
        has_value = "value_win" in d.files
        v_win = d["value_win"] if has_value else np.zeros(len(boards), np.int32)
        v_loss = d["value_loss"] if has_value else np.zeros(len(boards), np.int32)
        game_id = d["game_id"] if has_value else np.full(len(boards), -1, np.int32)
    if not has_value:
        print(f"{path}: 가치 정답(value_win/value_loss/game_id) 없음 → 가치 학습 없음, 보드 단위 무작위 분할")

    keep = np.ones(len(boards), bool)
    if sources is not None:
        keep &= np.isin(source, sources)
    if normal_only:
        colored = np.isin(stone_diff, (0, -1))
        drop = keep & ~colored
        print("흑/백 차례를 알 수 없는 판 (stone_diff ∉ {0,-1}) 제외: " + ", ".join(
            f"{name} {int((drop & (source == code)).sum()):,}/{int((keep & (source == code)).sum()):,}"
            for code, name in SOURCE_NAMES.items()))
        keep &= colored
    idx = np.flatnonzero(keep)
    if limit is not None and limit < len(idx):
        idx = np.sort(np.random.default_rng(0).choice(idx, limit, replace=False))

    # 선택한 보드의 CSR 다시 만들기
    n = ptr[idx + 1] - ptr[idx]
    entry = np.repeat(ptr[idx], n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    new_ptr = np.zeros(len(idx) + 1, np.int64)
    new_ptr[1:] = np.cumsum(n)
    w = cnt[entry].astype(np.float32) + (winner_weight - 1.0) * win[entry].astype(np.float32)

    t = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a)).to(device, dt)
    return OmokData(
        boards=t(boards[idx]),
        source=t(source[idx]),
        normal=t(np.isin(stone_diff[idx], (0, -1))),
        black=t(stone_diff[idx] == 0),
        value_win=t(v_win[idx], torch.float32),
        value_loss=t(v_loss[idx], torch.float32),
        game_id=t(game_id[idx], torch.int64),
        ptr=t(new_ptr),
        pos=t(pos[entry], torch.int64),
        weight=t(w),
    )


def split(ds: OmokData, val_ratio: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(train idx, val idx). Gomocup 보드는 대국(game_id) 단위로 나눔 (한 대국의 판은 같은 쪽),
    레거시(game_id -1)는 보드 단위 무작위. seed 로 고정"""
    rng = np.random.default_rng(seed)
    gid = ds.game_id.cpu().numpy()
    games = np.unique(gid[gid >= 0])
    val_games = rng.permutation(games)[:int(len(games) * val_ratio)]
    legacy = np.flatnonzero(gid < 0)
    val_legacy = rng.permutation(legacy)[:int(len(legacy) * val_ratio)]
    is_val = np.isin(gid, val_games)
    is_val[val_legacy] = True
    to = lambda a: torch.from_numpy(rng.permutation(a)).to(ds.device)
    return to(np.flatnonzero(~is_val)), to(np.flatnonzero(is_val))


def augment(boards: torch.Tensor, policy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """배치 전체에 8가지 대칭(회전 4 × 좌우반전 2) 중 하나를 샘플마다 무작위로 적용"""
    b = boards.float()
    p = policy.view(-1, SIZE, SIZE)
    k = torch.randint(0, 8, (len(b),), device=b.device)
    out_b, out_p = torch.empty_like(b), torch.empty_like(p)
    for s in range(8):
        m = k == s
        if not m.any():
            continue
        bb, pp = b[m], p[m]
        if s >= 4:
            bb, pp = bb.flip(-1), pp.flip(-1)
        out_b[m] = torch.rot90(bb, s % 4, (-2, -1))
        out_p[m] = torch.rot90(pp, s % 4, (-2, -1))
    return out_b, out_p.reshape(-1, CELLS)
