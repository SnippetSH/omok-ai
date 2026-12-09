"""루프 데이터셋: 라벨이 붙은 기보 (label.py 출력) → npz, 그리고 학습용 로더 (loop.py 의 3단계).

국면마다 정답 재료를 따로 저장하고, 섞는 비율은 학습할 때 정한다 (train_loop.py).
  가치 재료 (둘 차례인 쪽 승률, 없으면 nan)
    z  그 판의 실제 결과 (승 1 / 패 0 / 무 0.5)
    q  AI 탐색의 승률 (많이 탐색한 수, 또는 규칙으로 확정된 승리 1.0)
    r  Rapfi 평가 → 승률 (teacher.winrate)
  정책 재료 (CSR: 국면 i 의 항목은 ptr[i] ~ ptr[i+1])
    m_*  AI 탐색의 방문 분포 (많이 탐색한 수만. 규칙으로 정해진 수는 그 수 하나)
    r_*  Rapfi 상위 수. 가중치 = exp((승률 - 1순위 승률) / --rapfi-tau) 를 합 1 로 맞춘 것. 우리 규칙으로 흑 금수인 수는 뺀다

npz 키: boards (M, 225) int8 (+1 = 둘 차례) / black (M,) / game (M,) 판 번호 / ply / kind (0 self, 1 rapfi 대국, 2 그 외)
        z, q, r (M,) float32 / m_ptr, m_pos, m_w / r_ptr, r_pos, r_w, r_wr (Rapfi 가 본 그 수의 승률)

로더는 예전 형식 (scripts/build_dataset.py, build_rapfi_dataset.py 의 npz) 도 같은 모양으로 읽는다 (load_old):
둔 수 분포를 r_* 자리에, 승패 비율을 z 에 넣는다. 루프 데이터가 적을 때 같이 섞어 모델이 예전에 배운 것을 잊지 않게 한다.

사용 (train 폴더에서)
    uv run python loopdata.py ../scratch/loop/labeled.jsonl --out ../scratch/loop/data.npz
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

N = 15
CELLS = N * N
KINDS = {"self": 0, "rapfi": 1}


def build(paths: list[str], out: Path, rapfi_tau: float, eval_scale: float, game_base: int = 0) -> dict:
    import omok_rules as rules
    from teacher import winrate

    boards, black, game, ply, kind, z, q, r = [], [], [], [], [], [], [], []
    m_ptr, m_pos, m_w, r_ptr, r_pos, r_w, r_wr = [0], [], [], [0], [], [], []
    stats = {"games": 0, "cut_forbidden": 0, "rapfi_forbidden_dropped": 0}
    gid = game_base
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            g = json.loads(line)
            if "moves" not in g or g.get("winner") is None:
                continue
            moves, n_open, winner = g["moves"], g["opening_plies"], g["winner"]
            plies, labels = g.get("plies") or [], g.get("rapfi") or []
            b = [0] * CELLS
            first = len(boards)
            ok = True
            for i, mv in enumerate(moves):
                mover = 1 if i % 2 == 0 else -1
                j = i - n_open
                if j >= 0:
                    boards.append([v * mover for v in b])
                    black.append(mover == 1)
                    game.append(gid)
                    ply.append(i)
                    kind.append(KINDS.get(g.get("kind"), 2))
                    z.append(0.5 if winner == 0 else float(winner == mover))
                    s = plies[j] if j < len(plies) else None
                    use = s is not None and s.get("full") and s.get("v")
                    q.append(s["q"] if s is not None and s.get("full") and s.get("q") is not None else math.nan)
                    if use:
                        total = sum(s["v"].values())
                        for c, n in s["v"].items():
                            m_pos.append(int(c))
                            m_w.append(n / total)
                    m_ptr.append(len(m_pos))
                    cands = labels[j] if j < len(labels) and labels[j] else []
                    wrs = [winrate(ev, eval_scale) for _, ev in cands]
                    r.append(wrs[0] if wrs else math.nan)
                    keep = []
                    for (c, _), wr in zip(cands, wrs):
                        if b[c] != 0:
                            continue
                        if mover == 1:  # Rapfi 는 거짓 금수를 구분해서, 우리 규칙으로는 금수인 수를 추천할 수 있다
                            b[c] = 1
                            bad = rules.is_forbidden(b, c % N, c // N)
                            b[c] = 0
                            if bad:
                                stats["rapfi_forbidden_dropped"] += 1
                                continue
                        keep.append((c, wr))
                    if keep:
                        w = [math.exp((wr - wrs[0]) / rapfi_tau) for _, wr in keep]
                        for (c, wr), wi in zip(keep, w):
                            r_pos.append(c)
                            r_w.append(wi / sum(w))
                            r_wr.append(wr)
                    r_ptr.append(len(r_pos))
                b[mv] = mover
                if mover == 1 and not rules.check_win(b, mv % N, mv // N) and rules.is_forbidden(b, mv % N, mv // N):
                    ok = False  # 흑이 우리 규칙으로 금수를 둠 (Rapfi 흑): 여기서 끊고, 이 판의 결과는 정답으로 쓰지 않는다
                    break
            if not ok:
                stats["cut_forbidden"] += 1
                for t in range(first, len(boards)):
                    z[t] = math.nan
            stats["games"] += 1
            gid += 1
    f32 = lambda a: np.asarray(a, np.float32)
    arrays = dict(boards=np.asarray(boards, np.int8).reshape(-1, CELLS), black=np.asarray(black, bool),
                  game=np.asarray(game, np.int32), ply=np.asarray(ply, np.int16), kind=np.asarray(kind, np.int8),
                  z=f32(z), q=f32(q), r=f32(r),
                  m_ptr=np.asarray(m_ptr, np.int64), m_pos=np.asarray(m_pos, np.uint8), m_w=f32(m_w),
                  r_ptr=np.asarray(r_ptr, np.int64), r_pos=np.asarray(r_pos, np.uint8), r_w=f32(r_w), r_wr=f32(r_wr))
    m = len(arrays["boards"])
    stats.update(positions=m, with_z=int(np.isfinite(arrays["z"]).sum()), with_q=int(np.isfinite(arrays["q"]).sum()),
                 with_r=int(np.isfinite(arrays["r"]).sum()), with_mcts_policy=int((np.diff(arrays["m_ptr"]) > 0).sum()),
                 with_rapfi_policy=int((np.diff(arrays["r_ptr"]) > 0).sum()),
                 rapfi_tau=rapfi_tau, eval_scale=eval_scale, sources=[str(s) for s in paths])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, meta=np.asarray(json.dumps(stats, ensure_ascii=False)), **arrays)
    return stats


@dataclass
class LoopData:
    boards: torch.Tensor  # (M, 15, 15) int8
    black: torch.Tensor   # (M,) bool
    game: torch.Tensor    # (M,) int64
    z: torch.Tensor       # (M,) float32, nan = 없음
    q: torch.Tensor
    r: torch.Tensor
    m_ptr: torch.Tensor
    m_pos: torch.Tensor
    m_w: torch.Tensor
    r_ptr: torch.Tensor
    r_pos: torch.Tensor
    r_w: torch.Tensor

    @property
    def device(self) -> torch.device:
        return self.boards.device

    def __len__(self) -> int:
        return len(self.boards)

    def _dense(self, ptr: torch.Tensor, pos: torch.Tensor, w: torch.Tensor, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """CSR → (B, 225) 분포 (합 1), 항목이 있는지 (B,)"""
        start, n = ptr[idx], ptr[idx + 1] - ptr[idx]
        y = torch.zeros(len(idx), CELLS, device=self.device)
        total = int(n.sum())
        if total:
            row = torch.repeat_interleave(torch.arange(len(idx), device=self.device), n)
            entry = torch.repeat_interleave(start, n) + torch.arange(total, device=self.device) - torch.repeat_interleave(n.cumsum(0) - n, n)
            y.index_put_((row, pos[entry]), w[entry], accumulate=True)
        s = y.sum(1, keepdim=True)
        return y / s.clamp(min=1e-12), n > 0

    def policy(self, idx: torch.Tensor, w_mcts: float, w_rapfi: float) -> tuple[torch.Tensor, torch.Tensor]:
        """정책 정답 (B, 225) 과 정답이 있는지 (B,). 두 재료가 다 있으면 w_mcts : w_rapfi 로 섞고, 하나만 있으면 그것만"""
        pm, hm = self._dense(self.m_ptr, self.m_pos, self.m_w, idx)
        pr, hr = self._dense(self.r_ptr, self.r_pos, self.r_w, idx)
        a, b = w_mcts * hm.float(), w_rapfi * hr.float()
        y = (a[:, None] * pm + b[:, None] * pr) / (a + b).clamp(min=1e-12)[:, None]
        return y, (a + b) > 0

    def value(self, idx: torch.Tensor, w_z: float, w_q: float, w_r: float) -> tuple[torch.Tensor, torch.Tensor]:
        """가치 정답 (있는 재료만의 가중 평균) 과 정답이 있는지"""
        num = torch.zeros(len(idx), device=self.device)
        den = torch.zeros(len(idx), device=self.device)
        for w, t in ((w_z, self.z), (w_q, self.q), (w_r, self.r)):
            v = t[idx]
            ok = torch.isfinite(v)
            num += w * torch.where(ok, v, torch.zeros_like(v))
            den += w * ok.float()
        return num / den.clamp(min=1e-12), den > 0


def _to(device: torch.device, **arrays) -> LoopData:
    t = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a)).to(device, dt)
    return LoopData(boards=t(arrays["boards"].reshape(-1, N, N), torch.int8), black=t(arrays["black"], torch.bool),
                    game=t(arrays["game"], torch.int64),
                    **{k: t(arrays[k], torch.float32) for k in ("z", "q", "r", "m_w", "r_w")},
                    **{k: t(arrays[k], torch.int64) for k in ("m_ptr", "m_pos", "r_ptr", "r_pos")})


def load(paths: list[str], device: torch.device) -> LoopData:
    """루프 npz 여러 개를 이어 붙여 읽는다 (판 번호는 파일마다 겹치지 않게 다시 매긴다)"""
    parts = []
    base = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as d:
            a = {k: d[k] for k in d.files if k != "meta"}
        a["game"] = a["game"].astype(np.int64) - (a["game"].min() if len(a["game"]) else 0) + base
        base = int(a["game"].max()) + 1 if len(a["game"]) else base
        parts.append(a)
    cat = {k: np.concatenate([p[k] for p in parts]) for k in ("boards", "black", "game", "z", "q", "r", "m_pos", "m_w", "r_pos", "r_w")}
    for name in ("m_ptr", "r_ptr"):
        offs = np.cumsum([0] + [p[name][-1] for p in parts[:-1]])
        cat[name] = np.concatenate([parts[0][name]] + [p[name][1:] + o for p, o in zip(parts[1:], offs[1:])])
    return _to(device, **cat)


def load_old(path: str, device: torch.device, limit: int | None = None, seed: int = 0) -> LoopData:
    """예전 형식 npz (data.py 가 읽는 것) 를 같은 모양으로: 둔 수 분포 → r_*, 승패 비율 → z. 흑백 차례를 모르는 판은 뺀다"""
    with np.load(path, allow_pickle=False) as d:
        boards, diff = d["boards"], d["stone_diff"]
        ptr, pos, cnt = d["policy_ptr"], d["policy_pos"], d["policy_count"]
        win, loss, gid = d["value_win"].astype(np.float32), d["value_loss"].astype(np.float32), d["game_id"]
    idx = np.flatnonzero(np.isin(diff, (0, -1)))
    if limit is not None and limit < len(idx):
        idx = np.sort(np.random.default_rng(seed).choice(idx, limit, replace=False))
    n = ptr[idx + 1] - ptr[idx]
    entry = np.repeat(ptr[idx], n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    new_ptr = np.zeros(len(idx) + 1, np.int64)
    new_ptr[1:] = np.cumsum(n)
    total = win[idx] + loss[idx]
    nan = np.full(len(idx), np.nan, np.float32)
    return _to(device, boards=boards[idx], black=diff[idx] == 0, game=gid[idx],
               z=np.where(total > 0, win[idx] / np.maximum(total, 1), np.nan).astype(np.float32), q=nan, r=nan,
               m_ptr=np.zeros(len(idx) + 1, np.int64), m_pos=np.zeros(0, np.int64), m_w=np.zeros(0, np.float32),
               r_ptr=new_ptr, r_pos=pos[entry], r_w=cnt[entry].astype(np.float32))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("labeled", nargs="+", help="label.py 가 만든 jsonl (라벨 없는 기보도 되지만 Rapfi 재료가 빈다)")
    p.add_argument("--out", required=True)
    p.add_argument("--rapfi-tau", type=float, default=0.1, help="Rapfi 상위 수 가중치의 온도 (승률 단위. 작을수록 1순위에 몰린다)")
    p.add_argument("--eval-scale", type=float, default=200.0, help="Rapfi 평가 → 승률 배율 (teacher.EVAL_SCALE)")
    args = p.parse_args()
    s = build(args.labeled, Path(args.out), args.rapfi_tau, args.eval_scale)
    print(f"{s['games']}판, 국면 {s['positions']:,}개 → {args.out}")
    print(f"  가치 재료: 결과 {s['with_z']:,} / AI 탐색 {s['with_q']:,} / Rapfi {s['with_r']:,}")
    print(f"  정책 재료: AI 탐색 {s['with_mcts_policy']:,} / Rapfi {s['with_rapfi_policy']:,}")
    print(f"  흑 금수로 끊은 판 {s['cut_forbidden']}, 금수라 뺀 Rapfi 추천 수 {s['rapfi_forbidden_dropped']}")


if __name__ == "__main__":
    main()
