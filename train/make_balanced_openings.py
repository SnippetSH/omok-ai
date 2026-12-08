"""모델끼리 / Rapfi 와 비교할 때 쓸 흑백 균형 오프닝을 만든다.

오프닝 4수 + 온도 0 대결은 렌주의 흑 유리 때문에 거의 흑이 이겨서 (sep15 vs 15x192 100판 중 흑 93승) 실력 차이가 안 보인다.
그래서 Rapfi (기력 100) 평가가 0 에 가까운 국면만 골라 쓴다.

1. 후보: 첫 수 중앙, 그 뒤 --plies 수까지 모델 정책에서 뽑는다. 흑 수는 상위 --top-black 수에서 균등하게 (흑이 덜 날카롭게),
   백 수는 상위 --top-white 수에서 확률대로. 정책대로만 두면 6수 만에 흑 필승이 40% 라서 이렇게 기울인다.
   8가지 대칭으로 같은 판은 하나만
2. 평가: Rapfi 기력 100 (마지막 MESSAGE 의 Eval, 둘 차례 기준 → 흑 기준으로 바꿈). 필승 (Eval 에 M) 은 버림.
   먼저 --prescreen-ms 로 전부 보고 |Eval| <= --prescreen-max 인 것만 --rapfi-ms 로 다시 평가한다.
   Rapfi 의 승률 환산은 대략 sigmoid(Eval / 200) (Eval 100 ≈ 62%, 200 ≈ 73%)
3. 고르기: 모델 가치 (둘 차례 승률, 탐색 없이) 가 --value-band 안인 것 중 |Eval| 이 작은 순으로 --count 개

출력 jsonl: 첫 줄 {"config": ...}, 그 뒤 {"k", "moves", "opening_plies", "rapfi_eval_black", "value_black": {모델: 흑 승률}}.
arena_rapfi.py --openings-from / arena.py --openings-from 으로 그대로 쓴다.

사용 (train 폴더에서)
    uv run python make_balanced_openings.py --model <정책 모델> --value-models <모델> <모델> --out ../scratch/openings/balanced6_100.jsonl
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import re
import sys
import time
from pathlib import Path

from arena_rapfi import RAPFI_DIR, RAPFI_EXE, MOVE_RE, Rapfi
from engine import AI, BLACK, Game, N

EVAL_RE = re.compile(r"\| Eval (\S+) \|")


def canonical(moves: list[int]) -> tuple:
    """8가지 대칭 중 가장 작은 (흑 돌 집합, 백 돌 집합)"""
    keys = []
    for t in range(8):
        pts = []
        for m in moves:
            x, y = m % N, m // N
            if t & 1:
                x = N - 1 - x
            if t & 2:
                y = N - 1 - y
            if t & 4:
                x, y = y, x
            pts.append(y * N + x)
        keys.append((tuple(sorted(pts[0::2])), tuple(sorted(pts[1::2]))))
    return min(keys)


def candidates(ai: AI, plies: int, top_black: int, top_white: int, n: int, seed: int) -> list[list[int]]:
    rng, seen, out = random.Random(seed), set(), []
    misses = 0  # 연속으로 이미 있는 판이 나온 횟수. 첫 수가 중앙이라 대칭을 빼면 가짓수가 생각보다 적어서, 많이 쌓이면 그만 뽑는다
    tries = 0
    while len(out) < n and misses < 500 and tries < n * 4:
        tries += 1
        if tries % 1000 == 0:
            print(f"  후보 뽑는 중: {tries}번 시도, {len(out)}개", flush=True)
        g = Game()
        g.play(7 * N + 7)
        while len(g.moves) < plies and g.winner is None:
            ranked, p = ai.legal_by_model(g)
            if g.to_move == BLACK:
                g.play(rng.choice(ranked[:top_black]))
            else:
                cand = ranked[:top_white]
                g.play(rng.choices(cand, weights=[p[i] for i in cand])[0])
        if g.winner is not None:
            continue
        key = canonical(g.moves)
        if key in seen:
            misses += 1
            continue
        misses = 0
        seen.add(key)
        out.append(list(g.moves))
    return out


class RapfiEval(Rapfi):
    def evaluate(self, moves: list[int]) -> str | None:
        """둘 차례 기준 마지막 Eval 문자열 (예: "-273", "+M9")"""
        mine = len(moves) % 2
        rows = [f"{m % N},{m // N},{1 if i % 2 == mine else 2}" for i, m in enumerate(moves)]
        self.new_game()
        self.send("\n".join(["BOARD", *rows, "DONE"]))
        last = [None]

        def accept(line: str):
            m = EVAL_RE.search(line)
            if m:
                last[0] = m[1]
            return MOVE_RE.match(line)
        self.read(accept)
        self.settle()
        return last[0]


_rapfi: RapfiEval | None = None


def init_worker(exe: str, ms: int) -> None:
    global _rapfi
    _rapfi = RapfiEval(Path(exe), ms, strength=100)


def rapfi_eval(task: tuple[int, list[int]]) -> tuple[int, str | None]:
    i, moves = task
    return i, _rapfi.evaluate(moves)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="후보를 뽑을 정책 모델")
    ap.add_argument("--value-models", nargs="*", default=[], help="가치로 걸러 낼 모델들 (기본: --model)")
    ap.add_argument("--plies", type=int, default=6)
    ap.add_argument("--top-black", type=int, default=15)
    ap.add_argument("--top-white", type=int, default=6)
    ap.add_argument("--prescreen-ms", type=int, default=300)
    ap.add_argument("--prescreen-max", type=int, default=150)
    ap.add_argument("--candidates", type=int, default=600)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--rapfi-ms", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--value-band", type=float, nargs=2, default=[0.3, 0.7], help="흑 승률이 이 안이어야 함 (모델마다)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0 = time.perf_counter()
    gen = AI(Path(a.model))
    cands = candidates(gen, a.plies, a.top_black, a.top_white, a.candidates, a.seed)
    print(f"후보 {len(cands)}개 ({a.plies}수, 흑 상위 {a.top_black} 균등 / 백 상위 {a.top_white}, 대칭 중복 제거) "
          f"{time.perf_counter() - t0:.0f}s", flush=True)

    vals: dict[str, list[float]] = {}
    for d in a.value_models or [a.model]:
        ai = gen if Path(d) == Path(a.model) else AI(Path(d))
        out = []
        for mv in cands:
            g = Game()
            for m in mv:
                g.play(m)
            v = ai.evaluate(g)[1]
            out.append(v if g.to_move == BLACK else 1 - v)
        vals[ai.name] = out

    exe = RAPFI_DIR / RAPFI_EXE[sys.platform]
    lo, hi = a.value_band
    in_band = [i for i in range(len(cands)) if all(lo <= v[i] <= hi for v in vals.values())]
    print(f"모델 가치 범위 통과 {len(in_band)}개", flush=True)

    def run(ms: int, idx: list[int]) -> dict[int, str | None]:
        out: dict[int, str | None] = {}
        with mp.get_context("spawn").Pool(a.workers, initializer=init_worker, initargs=(str(exe), ms)) as pool:
            for i, e in pool.imap_unordered(rapfi_eval, [(i, cands[i]) for i in idx]):
                out[i] = e
        return out

    def black_eval(i: int, e: str | None) -> int | None:
        return None if e is None or "M" in e else int(e) * (1 if len(cands[i]) % 2 == 0 else -1)

    pre = run(a.prescreen_ms, in_band)
    short = [i for i, e in pre.items() if (b := black_eval(i, e)) is not None and abs(b) <= a.prescreen_max]
    print(f"1차 Rapfi {a.prescreen_ms} ms: 필승 / 평가 없음 {sum(black_eval(i, e) is None for i, e in pre.items())}개, "
          f"|Eval| <= {a.prescreen_max} {len(short)}개 {time.perf_counter() - t0:.0f}s", flush=True)
    evals = run(a.rapfi_ms, short)
    print(f"2차 Rapfi {a.rapfi_ms} ms 끝 {time.perf_counter() - t0:.0f}s", flush=True)

    rows = []
    for i, e in evals.items():
        black = black_eval(i, e)
        if black is not None:
            rows.append((abs(black), cands[i], black, {name: v[i] for name, v in vals.items()}))
    rows.sort(key=lambda r: r[0])
    picked = rows[:a.count]
    cfg = {"generator": "make_balanced_openings.py", "model": a.model, "value_models": list(vals), "plies": a.plies,
           "top_black": a.top_black, "top_white": a.top_white, "candidates": len(cands), "rapfi_ms": a.rapfi_ms,
           "prescreen_ms": a.prescreen_ms, "prescreen_max": a.prescreen_max, "rapfi_strength": 100,
           "value_band": a.value_band, "seed": a.seed, "eval": "Rapfi Eval, 흑 기준 (+ = 흑 유리)"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"config": cfg}, ensure_ascii=False) + "\n")
        for k, (_, mv, black, vb) in enumerate(picked):
            f.write(json.dumps({"k": k, "moves": mv, "opening_plies": len(mv), "rapfi_eval_black": black,
                                "value_black": {n: round(x, 4) for n, x in vb.items()}}, ensure_ascii=False) + "\n")
    print(f"2차에서 필승 / 평가 없음 {len(evals) - len(rows)}개, 남은 {len(rows)}개 → {len(picked)}개 저장: {a.out}")
    if picked:
        es = [r[2] for r in picked]
        print(f"고른 오프닝의 Rapfi Eval (흑 기준): 최소 {min(es)} / 최대 {max(es)}, |Eval| 최대 {picked[-1][0]}")
        for name in vals:
            v = [r[3][name] for r in picked]
            print(f"  {name} 흑 승률: 평균 {sum(v) / len(v):.3f}, 최소 {min(v):.3f}, 최대 {max(v):.3f}")


if __name__ == "__main__":
    main()
