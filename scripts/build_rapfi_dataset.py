"""Rapfi 자가 대국 기보(jsonl)를 omok_dataset_v2 와 같은 형식의 npz 로 바꾼다.

입력: train/arena_rapfi.py --selfplay 가 남긴 jsonl (첫 줄 = 설정, 이후 한 줄 = 한 판: moves / winner / opening_plies)

대국을 다루는 방식은 build_dataset.py 의 Gomocup 처리와 같다 (game_samples 를 그대로 쓴다)
- 오프닝으로 깔아 둔 수는 정답으로 쓰지 않는다
- 흑이 (우리 규칙으로) 금수를 두면 그 수와 이후 수를 버리고 그 대국은 결과 없음 (Rapfi 는 거짓 금수를 구분해서 드물게 걸린다)
- 무승부(판이 다 참)는 결과 없음 → 그 판들은 수 정답만 있고 승패 정답은 없다

출력: build_dataset.py 와 같은 키. source = 4 (rapfi).
game_id 는 --game-id-base 부터 매긴다 (기존 데이터의 Gomocup 대국 id 와 겹치지 않게 — 합쳐서 대국 단위로 나눌 수 있다).

사용 (train 폴더에서 — omok_rules 가 깔린 환경)
    uv run python ..\\scripts\\build_rapfi_dataset.py ..\\dataset\\rapfi_selfplay_v1.npz ..\\dataset\\rapfi_selfplay
    (입력은 jsonl 파일 또는 jsonl 이 든 폴더, 여러 개 가능)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from build_dataset import CELLS, SIZE, game_samples, group, log

RAPFI = 4  # source 코드 (train/data.py 의 SOURCE_NAMES)


def build(dst: Path, inputs: list[Path], game_id_base: int) -> None:
    import omok_rules as rules

    files = [f for p in inputs for f in (sorted(p.glob("*.jsonl")) if p.is_dir() else [p])]
    boards, pos, win, loss, gids = [], [], [], [], []
    stats = Counter()
    game_id = game_id_base
    for f in files:
        before = len(pos)
        for line in f.read_text(encoding="utf-8").splitlines()[1:]:
            r = json.loads(line)
            if "moves" not in r:
                continue
            n = r["opening_plies"]
            # game_samples 는 생각 시간이 0 인 앞쪽 수를 오프닝으로 본다 (psq 형식) → 오프닝 수만 0 으로 표시
            moves = [(m % SIZE, m // SIZE, 0 if i < n else 1) for i, m in enumerate(r["moves"])]
            for b, p, w, l in game_samples(moves, "rapfi", {n}, rules, stats):
                boards.append(b)
                pos.append(p)
                win.append(w)
                loss.append(l)
                gids.append(game_id)
            game_id += 1
        log(f"{f.name}: 샘플 {len(pos) - before:,}")
    log("stats: " + ", ".join(f"{k}={v:,}" for k, v in sorted(stats.items())))

    win, loss = np.array(win, np.int32), np.array(loss, np.int32)
    log(f"샘플 {len(pos):,}  승 {int(win.sum()):,}  패 {int(loss.sum()):,}  결과 없음 {len(pos) - int(win.sum()) - int(loss.sum()):,}")
    b, s, ptr, ppos, cnt, pwin, v_win, v_loss, gid = group(
        np.array(boards, np.int8), np.array(pos, np.int64), win, loss,
        np.full(len(pos), RAPFI, np.int8), np.array(gids, np.int32))

    np.savez_compressed(
        dst,
        boards=b.reshape(-1, SIZE, SIZE), source=s,
        policy_ptr=ptr, policy_pos=ppos, policy_count=cnt, policy_win=pwin,
        value_win=v_win, value_loss=v_loss, game_id=gid,
        n_samples=np.add.reduceat(cnt, ptr[:-1]).astype(np.int32),
        stone_diff=((b == 1).sum(1) - (b == -1).sum(1)).astype(np.int16),
        n_stones=(b != 0).sum(1).astype(np.int16),
    )
    log(f"done: 보드 {len(b):,} (승/패 있는 보드 {int(((v_win + v_loss) > 0).sum()):,}), "
        f"대국 {game_id - game_id_base:,} → {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("dst")
    ap.add_argument("inputs", nargs="+", help="jsonl 파일 또는 폴더")
    ap.add_argument("--game-id-base", type=int, default=1_000_000)
    a = ap.parse_args()
    build(Path(a.dst), [Path(p) for p in a.inputs], a.game_id_base)
