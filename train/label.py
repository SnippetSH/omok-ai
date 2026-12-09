"""기보의 국면마다 Rapfi 의 평가값과 상위 후보 수를 붙인다 (loop.py 의 2단계, Rapfi 증류용 라벨).

입력: selfplay.py / arena.py / arena_rapfi.py 가 남긴 기보 jsonl (moves / winner / opening_plies 가 있는 줄).
출력: 같은 줄에 "rapfi" 를 더한 jsonl.
  "rapfi": [오프닝 뒤 국면마다 [[칸, 평가 문자열], ...]]  (순위 순, 둘 차례인 쪽 기준. teacher.py)
  끝난 판의 마지막 수까지 (= 수를 둔 국면 전부) 붙인다.

- Rapfi 프로세스를 --workers 개 띄우고 한 판씩 맡긴다 (한 판의 국면은 차례로 물어서 Rapfi 의 탐색 기록이 이어진다).
- 탐색량은 노드 수로 고정한다 (--nodes). 동시에 여러 개를 돌려도 라벨이 같게 나온다.
- 이미 출력 파일에 있는 판 (같은 줄 번호) 은 건너뛴다 → 도중에 끊겨도 다시 돌리면 이어서 한다.
- 끝에 Rapfi 승률과 실제 대국 결과가 얼마나 맞는지 찍는다 (평가 → 승률 배율 200 이 맞는지 확인용).

사용 (train 폴더에서)
    uv run python label.py ../scratch/loop/games.jsonl --out ../scratch/loop/labeled.jsonl --workers 8
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

from arena_rapfi import RAPFI_DIR, RAPFI_EXE
from teacher import EVAL_SCALE, Teacher, winrate

_teacher: Teacher | None = None
_cfg: dict = {}


def start() -> None:
    global _teacher
    if _teacher is not None:
        try:
            _teacher.p.kill()
        except Exception:
            pass
    _teacher = Teacher(Path(_cfg["rapfi"]), _cfg["nodes"], _cfg["nbest"])


def init_worker(cfg: dict) -> None:
    global _cfg
    _cfg = cfg
    start()


def label_game(task: tuple[int, dict]) -> tuple[int, dict]:
    n, r = task
    moves = r["moves"]
    for attempt in range(2):
        try:
            _teacher.new_game()
            r["rapfi"] = [[[m, ev] for m, ev in _teacher.analyze(moves[:i])[0]] for i in range(r["opening_plies"], len(moves))]
            return n, r
        except Exception as e:  # Rapfi 가 멈추거나 죽으면 새로 띄워 한 번 더
            err = f"{type(e).__name__}: {e}"
            start()
    return n, {"error": err, "k": r.get("k")}


def fit_scale(evals: list[float], wins: list[float]) -> float:
    """승패 (1 / 0) 를 sigmoid(평가 / 배율) 로 가장 잘 맞추는 배율 (로그 가능도 최대, 삼분 탐색)"""
    def nll(scale: float) -> float:
        total = 0.0
        for e, w in zip(evals, wins):
            p = min(max(1 / (1 + math.exp(-max(-30, min(30, e / scale)))), 1e-6), 1 - 1e-6)
            total -= w * math.log(p) + (1 - w) * math.log(1 - p)
        return total
    lo, hi = 20.0, 3000.0
    for _ in range(60):
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        lo, hi = (lo, b) if nll(a) < nll(b) else (a, hi)
    return (lo + hi) / 2


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("games", nargs="+", help="기보 jsonl (여러 개면 이어 붙인다)")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8, help="Rapfi 프로세스 수 (CPU 코어 수 이하로)")
    p.add_argument("--nodes", type=int, default=200_000, help="국면당 Rapfi 탐색 노드 수")
    p.add_argument("--nbest", type=int, default=3, help="국면당 상위 몇 수까지 받을지")
    p.add_argument("--rapfi", default=None)
    args = p.parse_args()

    exe = Path(args.rapfi) if args.rapfi else RAPFI_DIR / RAPFI_EXE.get(sys.platform, RAPFI_EXE["linux"])
    if not exe.exists():
        sys.exit(f"Rapfi 실행 파일이 없습니다: {exe}")
    cfg = {"rapfi": str(exe.resolve()), "nodes": args.nodes, "nbest": args.nbest, "eval_scale": EVAL_SCALE}
    games, header = [], None
    for path in args.games:
        for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # 생성이 도중에 끊겨 잘린 마지막 줄
                continue
            if i == 0 and "config" in r:
                header = header or r
            elif "moves" in r and r.get("winner") is not None and len(r["moves"]) > r["opening_plies"]:
                games.append(r)
    out = Path(args.out)
    done: list[dict] = []
    if out.exists():  # 이어서 하기: 이미 붙인 판은 그대로 둔다
        done = [json.loads(s) for s in out.read_text(encoding="utf-8").splitlines()[1:]]
        done = [r for r in done if "rapfi" in r]
    todo = list(enumerate(games))[len(done):]
    positions = sum(len(r["moves"]) - r["opening_plies"] for _, r in todo)
    print(f"기보 {len(games)}판 (이미 붙인 판 {len(done)}), 붙일 국면 {positions:,}개, Rapfi {args.workers}개 × 노드 {args.nodes:,}, "
          f"상위 {args.nbest}수", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    t0, n_pos, failed = time.time(), 0, 0
    with out.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"config": (header or {}).get("config"), "label": cfg}, ensure_ascii=False) + "\n")
        for r in done:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if todo:
            with mp.Pool(args.workers, initializer=init_worker, initargs=(cfg,)) as pool:
                # imap (순서 유지): 출력의 줄 순서가 입력과 같아야 이어서 하기가 맞는다
                for k, (n, r) in enumerate(pool.imap(label_game, todo, chunksize=1)):
                    if "error" in r:
                        failed += 1
                        print(f"  {n + 1}번째 판 실패: {r['error']}", flush=True)
                        if failed > 20:
                            sys.exit("오류가 너무 많아 멈춥니다")
                        r = dict(games[n], rapfi=None)  # 자리를 지키되 라벨 없음 (데이터셋에서는 Rapfi 라벨 없는 판)
                    else:
                        n_pos += len(r["rapfi"])
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                    done.append(r)
                    if (k + 1) % 50 == 0:
                        mins = (time.time() - t0) / 60
                        print(f"{k + 1}/{len(todo)}판, 국면 {n_pos:,} (분당 {n_pos / mins:,.0f})", flush=True)
    mins = (time.time() - t0) / 60
    print(f"\n붙인 국면 {n_pos:,}개, {mins:.1f}분" + (f", 분당 {n_pos / mins:,.0f}개" if n_pos else "") + f", 실패한 판 {failed}")

    # Rapfi 승률과 실제 결과 비교 (무승부 판 제외, 강제 승패로 본 국면은 따로)
    evals, wins, mate_n, mate_hit = [], [], 0, 0
    for r in done:
        if not r.get("rapfi") or r["winner"] == 0:
            continue
        for j, cands in enumerate(r["rapfi"]):
            mover = 1 if (r["opening_plies"] + j) % 2 == 0 else -1
            won = float(mover == r["winner"])
            ev = str(cands[0][1])
            if "M" in ev:
                mate_n += 1
                mate_hit += (winrate(ev) == won)
            else:
                evals.append(float(ev))
                wins.append(won)
    if evals:
        brier = sum((winrate(e) - w) ** 2 for e, w in zip(evals, wins)) / len(evals)
        acc = sum((e > 0) == (w > 0.5) for e, w in zip(evals, wins)) / len(evals)
        print(f"Rapfi 평가 대 실제 결과 (강제 승패 아닌 국면 {len(evals):,}개): 이긴 쪽 맞춤 {acc * 100:.1f}%, "
              f"오차 제곱 평균 {brier:.3f} (배율 {EVAL_SCALE:g}), 결과에 가장 잘 맞는 배율 {fit_scale(evals, wins):.0f}")
    if mate_n:
        print(f"Rapfi 가 강제 승패로 본 국면 {mate_n:,}개: 실제 결과와 같음 {mate_hit / mate_n * 100:.1f}%")
    print(f"출력: {out}")


if __name__ == "__main__":
    main()
