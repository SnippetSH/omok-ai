"""정리된 레거시 데이터셋 + Gomocup 기보(zip)를 합쳐 학습용 데이터셋을 만든다.

입력
- 레거시: scripts/clean_dataset.py 결과 (dataset/merged_dataset_1_clean.npz)
- Gomocup: gomocupYYYYresults.zip (압축 해제 없이 직접 읽음)
  - 15x15 대회만 사용: Renju, Standard1/2, Freestyle15_1/2
  - psq 형식: 1행 헤더, 이후 "x,y,ms" (1부터 시작하는 좌표), 그 뒤 엔진 이름 등
  - 대회가 주는 오프닝 수(처음 몇 수)는 정답으로 쓰지 않음
  - 흑이 (omok_rules 기준) 금수를 두는 순간 그 수와 이후 수를 모두 버림
    (그 뒤의 판은 우리 규칙에서 나올 수 없는 판이므로). Standard / Freestyle 은 금수가 없어서 자주 걸리고,
    Renju 도 우리 규칙이 거짓 금수를 적용하지 않기 때문에 드물게 걸린다.
  - 둘 차례인 쪽이 (omok_rules 기준) 바로 이기는 칸이 있는데 딴 데 두면 그 수와 이후 수를 모두 버림.
    직전 수가 자기 승리점 없이 그 승리점을 하나도 막지 않은 수였다면 그 샘플도 버림.
    주로 Standard(양쪽 모두 정확히 5목)의 백 장목 — 우리 규칙에서는 백 승리로 끝난 판이다.
  - 위 두 경우 모두 그 대국은 승자 없음(결과 없음)으로 둔다.

출력 (np.savez_compressed)
- boards       : (M, 15, 15) int8   +1 = 둘 차례
- source       : (M,) int8          0 레거시, 1 Gomocup Renju, 2 Gomocup Standard, 3 Gomocup Freestyle15
- policy_ptr   : (M+1,) int64       보드 i 의 정답 = policy_*[ptr[i]:ptr[i+1]]
- policy_pos   : (K,) uint8         정답 칸 (y*15 + x)
- policy_count : (K,) int32         그 칸이 정답이었던 횟수
- policy_win   : (K,) int32         그중 이긴 쪽이 둔 횟수 (레거시는 알 수 없어 0)
- value_win    : (M,) int32         이 판 샘플 중 둘 차례인 쪽이 결국 이긴 수 (= policy_win 의 보드별 합)
- value_loss   : (M,) int32         둘 차례인 쪽이 결국 진 수. 결과 없음 = n_samples - value_win - value_loss
                                    (레거시는 결과를 몰라 0/0, 위에서 끊긴 대국은 승자 없음 → 결과 없음)
- game_id      : (M,) int32         Gomocup: 이 판이 나온 대국 id 중 가장 작은 값 (zip 전체에서 고유), 레거시 -1
                                    → 학습/검증을 대국 단위로 나눌 때 사용
- n_samples, stone_diff, n_stones : (M,)
같은 판이라도 source 가 다르면 별도 보드로 둔다 (출처별 비중 조절용).

사용
    uv run --with numpy --with <omok_rules wheel> python scripts/build_dataset.py \
        dataset/merged_dataset_1_clean.npz dataset/omok_dataset_v2.npz dataset/gomocup2025results.zip dataset/gomocup2026results.zip
"""
from __future__ import annotations

import sys
import time
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np

SIZE = 15
CELLS = SIZE * SIZE

SOURCES = {"legacy": 0, "renju": 1, "standard": 2, "freestyle15": 3}
CATEGORY = {  # Gomocup 폴더 → (source, openings 파일)
    "Renju": ("renju", "openings_renju15_piskvork.txt"),
    "Standard1": ("standard", "openings_standard15_piskvork.txt"),
    "Standard2": ("standard", "openings_standard15_piskvork.txt"),
    "Freestyle15_1": ("freestyle15", "openings_freestyle15_piskvork.txt"),
    "Freestyle15_2": ("freestyle15", "openings_freestyle15_piskvork.txt"),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_psq(text: str) -> tuple[int, list[tuple[int, int, int]]]:
    lines = text.splitlines()
    size = int(lines[0].split()[1].rstrip(",").split("x")[0])
    moves = []
    for ln in lines[1:]:
        p = ln.split(",")
        if len(p) != 3 or not all(q.strip().isdigit() for q in p):
            break
        moves.append((int(p[0]) - 1, int(p[1]) - 1, int(p[2])))
    return size, moves


def opening_lengths(zf: zipfile.ZipFile, name: str) -> set[int]:
    for info in zf.infolist():
        if PurePosixPath(info.filename).name == name:
            text = zf.read(info).decode("latin-1")
            return {ln.count(",") // 2 + 1 for ln in text.splitlines() if ln.strip()}
    return set()


def game_samples(moves, source: str, open_lens: set[int], rules, stats: Counter):
    """한 대국 → [(보드(+1=둘 차례) 225 list, 정답 칸, 둔 쪽이 이겼는지, 둔 쪽이 졌는지)]"""
    lead = 0
    while lead < len(moves) and moves[lead][2] == 0:
        lead += 1
    fits = [l for l in open_lens if l <= lead]
    n_open = max(fits) if fits else lead

    board = [0] * CELLS  # 실제 색 표기: 흑 1, 백 -1
    out = []  # (normalized board, pos, mover)
    winner = 0
    prev_ignored = False  # 직전 샘플이 (자기 승리점 없이) 상대 승리점을 막지 않은 수인지
    for i, (x, y, _) in enumerate(moves):
        if not (0 <= x < SIZE and 0 <= y < SIZE) or board[y * SIZE + x] != 0:
            stats["bad_move"] += 1
            return []
        mover = 1 if i % 2 == 0 else -1
        p = y * SIZE + x
        # 우리 규칙으로 바로 이기는 칸이 있는데 딴 데 둠 → 우리 규칙이면 여기서 끝난 대국 (주로 Standard 의 백 장목).
        # 직전 수가 그 위협을 방치한 수였다면 그 라벨도 틀리므로 같이 버린다.
        own = {b * SIZE + a for a, b in rules.win_points(board, mover)}
        if own and p not in own:
            stats["cut_at_missed_win"] += 1
            out.pop() if prev_ignored else None
            break
        opp = set() if own else {b * SIZE + a for a, b in rules.win_points(board, -mover)}
        prev_ignored = i >= n_open and bool(opp) and p not in opp
        if i >= n_open:
            out.append(([v * mover for v in board], p, mover))
        board[p] = mover
        # Renju 대국도 검사: 우리 규칙은 거짓 금수를 적용하지 않아 공식 렌주보다 금수가 약간 넓다
        if mover == 1 and rules.is_forbidden(board, x, y):
            stats["cut_at_black_forbidden"] += 1
            out.pop() if i >= n_open else None
            break
        if rules.check_win(board, x, y):
            winner = mover
            break
    stats["games"] += 1
    stats["win_black" if winner == 1 else "win_white" if winner == -1 else "no_winner"] += 1
    return [(b, p, int(m == winner), int(winner != 0 and m != winner)) for b, p, m in out]


def load_gomocup(zips: list[Path]):
    import omok_rules as rules

    boards, pos, win, loss, src, gids = [], [], [], [], [], []
    stats = Counter()
    game_id = 0
    for zpath in zips:
        with zipfile.ZipFile(zpath) as zf:
            opens = {cat: opening_lengths(zf, f) for cat, (_, f) in CATEGORY.items()}
            for info in zf.infolist():
                parts = PurePosixPath(info.filename).parts
                if len(parts) < 2 or parts[-2] not in CATEGORY or not parts[-1].endswith(".psq"):
                    continue
                cat = parts[-2]
                source = CATEGORY[cat][0]
                size, moves = parse_psq(zf.read(info).decode("latin-1"))
                if size != SIZE:
                    stats["skip_size"] += 1
                    continue
                for b, p, w, l in game_samples(moves, source, opens[cat], rules, stats):
                    boards.append(b)
                    pos.append(p)
                    win.append(w)
                    loss.append(l)
                    src.append(SOURCES[source])
                    gids.append(game_id)
                game_id += 1
        log(f"{zpath.name}: 누적 샘플 {len(pos):,}")
    log("gomocup stats: " + ", ".join(f"{k}={v:,}" for k, v in sorted(stats.items())))
    win, loss, src = np.array(win, np.int32), np.array(loss, np.int32), np.array(src, np.int8)
    for name, code in SOURCES.items():
        s = src == code
        if s.any():
            w, l = int(win[s].sum()), int(loss[s].sum())
            log(f"{name:12} 샘플 {int(s.sum()):>10,}  승 {w:>9,}  패 {l:>9,}  결과 없음 {int(s.sum()) - w - l:>9,}")
    return np.array(boards, np.int8), np.array(pos, np.int64), win, loss, src, np.array(gids, np.int32)


def group(boards: np.ndarray, pos: np.ndarray, win: np.ndarray, loss: np.ndarray, src: np.ndarray, gids: np.ndarray):
    """(source, 보드) 단위로 묶어 CSR 정답 + 보드별 승/패 수 + 최소 대국 id 를 만든다"""
    w = np.random.default_rng(20241202).integers(1, 2**62, size=CELLS + 1, dtype=np.int64)
    feat = np.concatenate([boards.astype(np.int64) + 1, src[:, None].astype(np.int64)], 1)
    h = (feat * w).sum(1)
    order = np.argsort(h, kind="stable")
    h = h[order]
    starts = np.flatnonzero(np.r_[True, h[1:] != h[:-1]])
    gid = np.empty(len(h), np.int64)
    gid[order] = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(h)]))
    rep = order[starts]
    if not (np.array_equal(boards, boards[rep[gid]]) and np.array_equal(src, src[rep[gid]])):
        raise RuntimeError("해시 충돌")
    m = len(starts)
    key = gid * CELLS + pos
    ukey, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    wins = np.bincount(inv, weights=win, minlength=len(ukey)).astype(np.int32)
    g = ukey // CELLS
    ptr = np.zeros(m + 1, np.int64)
    np.add.at(ptr, g + 1, 1)
    v_win = np.bincount(gid, weights=win, minlength=m).astype(np.int32)
    v_loss = np.bincount(gid, weights=loss, minlength=m).astype(np.int32)
    game_id = np.full(m, np.iinfo(np.int32).max, np.int32)
    np.minimum.at(game_id, gid, gids)
    return (boards[rep], src[rep], np.cumsum(ptr), (ukey % CELLS).astype(np.uint8), cnt.astype(np.int32), wins,
            v_win, v_loss, game_id)


def build(legacy_path: Path, dst: Path, zips: list[Path]) -> None:
    gb, gp, gw, gl, gs, gg = load_gomocup(zips)
    log(f"gomocup 샘플: {len(gp):,}  대국 {len(np.unique(gg)):,}")
    b2, s2, ptr2, pos2, cnt2, win2, vw2, vl2, gid2 = group(gb, gp, gw, gl, gs, gg)
    log(f"gomocup 고유 (source, 보드): {len(b2):,}")

    log(f"load {legacy_path}")
    with np.load(legacy_path, allow_pickle=False) as d:
        b1 = d["boards"].reshape(-1, CELLS)
        ptr1, pos1, cnt1 = d["policy_ptr"], d["policy_pos"], d["policy_count"]

    boards = np.concatenate([b1, b2])
    source = np.concatenate([np.zeros(len(b1), np.int8), s2])
    policy_ptr = np.concatenate([ptr1, ptr2[1:] + ptr1[-1]])
    policy_pos = np.concatenate([pos1, pos2])
    policy_count = np.concatenate([cnt1, cnt2])
    policy_win = np.concatenate([np.zeros(len(cnt1), np.int32), win2])
    value_win = np.concatenate([np.zeros(len(b1), np.int32), vw2])
    value_loss = np.concatenate([np.zeros(len(b1), np.int32), vl2])
    game_id = np.concatenate([np.full(len(b1), -1, np.int32), gid2])
    n_samples = np.add.reduceat(policy_count, policy_ptr[:-1]).astype(np.int32)
    stone_diff = ((boards == 1).sum(1) - (boards == -1).sum(1)).astype(np.int16)
    n_stones = (boards != 0).sum(1).astype(np.int16)

    for name, code in SOURCES.items():
        s = source == code
        log(f"{name:12} 보드 {int(s.sum()):>10,}  샘플 {int(n_samples[s].sum()):>10,}  "
            f"stone_diff∈{{0,-1}} {float(np.isin(stone_diff[s], (0, -1)).mean()) if s.any() else 0:.3f}  "
            f"승/패 있는 보드 {int(((value_win + value_loss)[s] > 0).sum()):>9,}")

    log(f"save {dst}")
    np.savez_compressed(
        dst,
        boards=boards.reshape(-1, SIZE, SIZE),
        source=source,
        policy_ptr=policy_ptr,
        policy_pos=policy_pos,
        policy_count=policy_count,
        policy_win=policy_win,
        value_win=value_win,
        value_loss=value_loss,
        game_id=game_id,
        n_samples=n_samples,
        stone_diff=stone_diff,
        n_stones=n_stones,
    )
    log(f"done: 보드 {len(boards):,} ({dst.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    build(Path(sys.argv[1]), Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]])
