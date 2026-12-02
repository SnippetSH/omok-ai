"""omok_dataset_v1.npz 로더 (scripts/build_dataset.py 출력 형식).

정답은 CSR 형식(policy_ptr / policy_pos / policy_count)으로 저장돼 있어
배치마다 (B, 225) 확률 분포로 펼친다. 데이터 전체를 GPU 에 올려 두고 GPU 에서 배치를 만든다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

SIZE = 15
CELLS = SIZE * SIZE
SOURCE_NAMES = {0: "legacy", 1: "renju", 2: "standard", 3: "freestyle15"}


@dataclass
class OmokData:
    boards: torch.Tensor      # (M, 15, 15) int8
    source: torch.Tensor      # (M,) int8
    normal: torch.Tensor      # (M,) bool  stone_diff ∈ {0, -1}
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


def load(path: str, device: torch.device, sources: list[int] | None = None,
         normal_only: bool = False, winner_weight: float = 1.0, limit: int | None = None) -> OmokData:
    """winner_weight: Gomocup 에서 이긴 쪽이 둔 수에 곱할 가중치 (1.0 = 구분 없음)"""
    with np.load(path, allow_pickle=False) as d:
        boards, source, stone_diff = d["boards"], d["source"], d["stone_diff"]
        ptr, pos, cnt, win = d["policy_ptr"], d["policy_pos"], d["policy_count"], d["policy_win"]

    keep = np.ones(len(boards), bool)
    if sources is not None:
        keep &= np.isin(source, sources)
    if normal_only:
        keep &= np.isin(stone_diff, (0, -1))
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
        ptr=t(new_ptr),
        pos=t(pos[entry], torch.int64),
        weight=t(w),
    )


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
