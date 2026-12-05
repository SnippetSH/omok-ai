"""두 설정의 AI 를 맞붙여 실력을 비교한다 (창 없음).

기본: 같은 모델로 A = 탐색(MCTS) 사용, B = 탐색 없이 예전 방식(규칙 엔진 + 모델 수).
- 오프닝: 첫 수는 중앙, 이후 --opening-plies 수까지 모델 확률로 무작위로 둔다 (같은 판만 반복하지 않게).
  오프닝 하나로 두 판을 둔다 (A 흑 / A 백) → 오프닝의 유불리가 한쪽에 쏠리지 않는다.
- 오프닝 뒤에는 양쪽 모두 온도 0 (항상 최선이라고 본 수).
- --sims 를 주면 탐색을 시간 대신 횟수로 제한한다 (GPU 를 다른 작업이 쓰고 있어도 결과가 같게).

사용 (train 폴더에서)
    uv run python arena.py --model models/20261203_222538 --openings 10 --time 0.5
    uv run python arena.py --model models/A --model-b models/B --b-mcts      # 모델끼리 비교 (둘 다 탐색)
    uv run python arena.py --model models/A --model-b models/B --no-mcts     # 모델끼리 비교 (둘 다 탐색 없음)
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

from engine import AI, BLACK, WHITE, Game, N, latest_export


def make_opening(ai: AI, plies: int, rng: random.Random) -> list[int]:
    """중앙 + 모델 확률(상위 8수)로 뽑은 수들"""
    g = Game()
    g.play(7 * N + 7)
    while len(g.moves) < plies:
        ranked, p = ai.legal_by_model(g)
        top = ranked[:8]
        g.play(rng.choices(top, weights=[p[i] for i in top])[0])
        if g.winner is not None:  # 오프닝에서 끝나는 일은 없지만 혹시 모르니 다시
            return make_opening(ai, plies, rng)
    return g.moves


def play(black: AI, white: AI, opening: list[int], spent: dict) -> tuple[int, int]:
    """한 판. 반환: (승자 1 / -1 / 0, 총 수)"""
    g = Game()
    for m in opening:
        g.play(m)
    while g.winner is None:
        ai = black if g.to_move == BLACK else white
        t = time.perf_counter()
        m = ai.choose(g)
        s = spent.setdefault(id(ai), [0, 0.0])
        s[0] += 1
        s[1] += time.perf_counter() - t
        g.play(m)
    return g.winner, len(g.moves)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None, help="A 의 export 폴더 (기본: models/ 의 최신)")
    p.add_argument("--model-b", default=None, help="B 의 export 폴더 (기본: A 와 같음)")
    p.add_argument("--b-mcts", action="store_true", help="B 도 탐색 사용 (기본: B 는 탐색 없음)")
    p.add_argument("--no-mcts", action="store_true", help="A 도 탐색 없음 (둘 다 규칙 엔진 + 모델 수 — 모델끼리 비교)")
    p.add_argument("--openings", type=int, default=10, help="오프닝 수 (판 수 = 오프닝 × 2)")
    p.add_argument("--opening-plies", type=int, default=4, help="오프닝으로 미리 두는 수")
    p.add_argument("--time", type=float, default=0.5, help="탐색 시간 (초/수)")
    p.add_argument("--sims", type=int, default=None, help="탐색 횟수/수 (주면 시간 대신 이것으로 제한)")
    p.add_argument("--temperature", type=float, default=0.0, help="오프닝 뒤 양쪽의 온도 (기본 0 = 항상 최선이라고 본 수)")
    p.add_argument("--vcf-depth", type=int, default=20, help="양쪽이 VCF 를 공격 수 몇 개까지 볼지 (20 = 끝까지, 0 = 안 봄)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    dir_a = Path(args.model) if args.model else latest_export(Path(__file__).parent / "models")
    a, b = AI(dir_a), AI(Path(args.model_b) if args.model_b else dir_a)
    a.use_mcts = a.use_mcts and not args.no_mcts
    b.use_mcts = args.b_mcts and b.search is not None
    for ai in (a, b):
        ai.temperature = args.temperature
        ai.vcf_depth = args.vcf_depth
        ai.think_time = args.time if args.sims is None else 600.0
        ai.max_sims = args.sims or ai.max_sims
    limit = f"{args.sims}회/수" if args.sims else f"{args.time}초/수"
    desc = lambda ai: f"{ai.name} ({'탐색 ' + limit if ai.use_mcts else '탐색 없음'})"
    print(f"A = {desc(a)}\nB = {desc(b)}\n오프닝 {args.openings}개 × 2판, 오프닝 {args.opening_plies}수, "
          f"온도 {args.temperature:g}, VCF 깊이 {args.vcf_depth}, device {a.device.type}")

    rng = random.Random(args.seed)
    score = {"A": 0, "B": 0, "무": 0}
    by_color = {("A", BLACK): 0, ("A", WHITE): 0, ("B", BLACK): 0, ("B", WHITE): 0}
    spent: dict = {}
    for k in range(args.openings):
        opening = make_opening(a, args.opening_plies, rng)
        for black, white in ((a, b), (b, a)):
            winner, n = play(black, white, opening, spent)
            who = "무" if winner == 0 else "A" if (winner == BLACK) == (black is a) else "B"
            score[who] += 1
            if who != "무":
                by_color[(who, winner)] += 1
            print(f"오프닝 {k + 1:2} {'A흑 B백' if black is a else 'B흑 A백'}: {'무승부' if winner == 0 else who + ' 승'} "
                  f"({n}수)   누적 A {score['A']} : B {score['B']} (무 {score['무']})", flush=True)

    games = args.openings * 2
    print(f"\n결과: A {score['A']}승 / B {score['B']}승 / 무 {score['무']}  (총 {games}판, A 승률 {score['A'] / games * 100:.0f}%)")
    print(f"  A: 흑으로 {by_color[('A', BLACK)]}승, 백으로 {by_color[('A', WHITE)]}승   "
          f"B: 흑으로 {by_color[('B', BLACK)]}승, 백으로 {by_color[('B', WHITE)]}승")
    for name, ai in (("A", a), ("B", b)):
        n, t = spent.get(id(ai), (0, 0.0))
        print(f"  {name} 수당 평균 {t / max(n, 1) * 1e3:.0f} ms ({n}수)")


if __name__ == "__main__":
    main()
