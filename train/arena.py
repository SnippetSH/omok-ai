"""두 설정의 AI 를 맞붙여 실력을 비교한다 (창 없음).

기본: 같은 모델로 A = 탐색(MCTS) 사용, B = 탐색 없이 예전 방식(규칙 엔진 + 모델 수).
- 오프닝: 첫 수는 중앙, 이후 --opening-plies 수까지 모델 확률로 무작위로 둔다 (같은 판만 반복하지 않게).
  오프닝 하나로 두 판을 둔다 (A 흑 / A 백) → 오프닝의 유불리가 한쪽에 쏠리지 않는다.
- 오프닝 뒤에는 양쪽 모두 온도 0 (항상 최선이라고 본 수).
- --sims 를 주면 탐색을 시간 대신 횟수로 제한한다 (GPU 를 다른 작업이 쓰고 있어도 결과가 같게).
- --workers 2 이상: 오프닝마다 (두 판) 작업 프로세스에 나눠 동시에 둔다. 시간 제한이면 장치를 나눠 써서 약해지므로 --sims 와 같이 쓴다.
- --openings-from: 정해 둔 오프닝 (make_balanced_openings.py 의 균형 오프닝 등) 으로 둔다.
- 기보: --out (기본 scratch/arena/날짜_시각.jsonl). 첫 줄 config, 그 뒤 판마다 오프닝 번호 / 흑백 / 승자 / 전체 수순 / 수당 시간.
  판이 끝나는 대로 한 줄씩 쓰므로 중간에 끊겨도 끝난 판까지 남는다.

사용 (train 폴더에서)
    uv run python arena.py --model models/20261203_222538 --openings 10 --time 0.5
    uv run python arena.py --model models/A --model-b models/B --b-mcts      # 모델끼리 비교 (둘 다 탐색)
    uv run python arena.py --model models/A --model-b models/B --no-mcts     # 모델끼리 비교 (둘 다 탐색 없음)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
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


def play(black: AI, white: AI, opening: list[int], spent: dict) -> tuple[int, list[int]]:
    """한 판. 반환: (승자 1 / -1 / 0, 전체 수순)"""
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
    return g.winner, list(g.moves)


def make_ais(args: argparse.Namespace) -> tuple[AI, AI]:
    a, b = AI(Path(args.model)), AI(Path(args.model_b))
    a.use_mcts = a.use_mcts and not args.no_mcts
    b.use_mcts = args.b_mcts and b.search is not None
    for ai in (a, b):
        ai.temperature = args.temperature
        ai.vcf_depth = args.vcf_depth
        ai.vct_depth = args.vct_depth
        ai.think_time = args.time if args.sims is None else 600.0
        ai.max_sims = args.sims or ai.max_sims
    return a, b


_ais: tuple[AI, AI] | None = None  # 작업 프로세스 (또는 --workers 1 이면 이 프로세스) 의 A, B


def init_worker(args: argparse.Namespace, servers: tuple | None = None) -> None:
    """servers: 공유 추론 서버 (remote_eval) 를 쓸 때 ((A 요청 큐, A 응답 큐 목록), (B 요청 큐, B 응답 큐 목록), 남은 번호 큐)"""
    global _ais
    if servers is None:
        _ais = make_ais(args)
        return
    import os

    import remote_eval
    import torch
    os.environ["OMOK_DEVICE"] = "cpu"  # 이 워커는 CUDA 를 쓰지 않는다 (평가는 서버가)
    torch.set_num_threads(1)
    _ais = make_ais(args)
    (req_a, resp_a), (req_b, resp_b), slots = servers
    cid = slots.get()
    remote_eval.attach(_ais[0], (cid, req_a, resp_a[cid]))
    remote_eval.attach(_ais[1], (cid, req_b, resp_b[cid]))


def play_opening(task: tuple[int, list[int]]) -> tuple[int, list[tuple[bool, int, list[int], dict]], dict]:
    """오프닝 하나로 두 판 (A 흑 / A 백).
    반환: (오프닝 번호, [(A 가 흑인지, 승자, 전체 수순, 그 판의 {"A"/"B": [수, 초]})], 두 판 합친 {"A"/"B": [수, 초]})"""
    k, opening = task
    a, b = _ais
    spent: dict = {}
    games = []
    for black, white in ((a, b), (b, a)):
        one: dict = {}
        winner, moves = play(black, white, opening, one)
        games.append((black is a, winner, moves, {"A": one.get(id(a), [0, 0.0]), "B": one.get(id(b), [0, 0.0])}))
        for key, (n, t) in one.items():
            s = spent.setdefault(key, [0, 0.0])
            s[0] += n
            s[1] += t
    return k, games, {"A": spent.get(id(a), [0, 0.0]), "B": spent.get(id(b), [0, 0.0])}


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
    p.add_argument("--vct-depth", type=int, default=0, help="양쪽의 VCT 깊이 (자유 위협 수, 0 = 끔. 4 = high_plus 와 같음)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=1, help="동시에 두는 오프닝 수 (2 이상이면 --sims 를 같이 줄 것)")
    p.add_argument("--openings-from", default=None,
                   help="오프닝 jsonl (make_balanced_openings.py / arena_rapfi.py 출력). 주면 --openings / --opening-plies 대신 이것")
    p.add_argument("--out", default=None, help="기보를 남길 jsonl 파일 (기본: scratch/arena/날짜_시각.jsonl)")
    p.add_argument("--eval-server", choices=("auto", "on", "off"), default="auto",
                   help="--workers 2 이상일 때 워커들의 신경망 평가를 모델마다 GPU 프로세스 하나에 모아 묶어서 계산 "
                        "(remote_eval.py). auto = CUDA 가 있으면 켬")
    args = p.parse_args()

    dir_a = Path(args.model) if args.model else latest_export(Path(__file__).parent / "models")
    args.model, args.model_b = str(dir_a), str(Path(args.model_b) if args.model_b else dir_a)
    a, b = make_ais(args)
    limit = f"{args.sims}회/수" if args.sims else f"{args.time}초/수"
    desc = lambda ai: f"{ai.name} ({'탐색 ' + limit if ai.use_mcts else '탐색 없음'})"
    src = f"오프닝 파일 {args.openings_from}" if args.openings_from else f"오프닝 {args.openings}개 × 2판, 오프닝 {args.opening_plies}수"
    print(f"A = {desc(a)}\nB = {desc(b)}\n{src}, "
          f"온도 {args.temperature:g}, VCF 깊이 {args.vcf_depth}, VCT 깊이 {args.vct_depth}, A {a.backend} / B {b.backend}")

    if args.openings_from:
        seen: dict[int, list[int]] = {}
        for line in Path(args.openings_from).read_text(encoding="utf-8").splitlines()[1:]:
            r = json.loads(line)
            if "moves" in r:
                seen.setdefault(r["k"], r["moves"][:r["opening_plies"]])
        openings = sorted(seen.items())
        print(f"오프닝 {len(openings)}개 × 2판 (오프닝 {min(len(m) for _, m in openings)}~{max(len(m) for _, m in openings)}수)")
    else:
        rng = random.Random(args.seed)
        openings = [(k, make_opening(a, args.opening_plies, rng)) for k in range(args.openings)]
    out = Path(args.out) if args.out else Path(__file__).parent.parent / "scratch" / "arena" / time.strftime("%Y%m%d_%H%M%S.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.open("w", encoding="utf-8")
    cfg = {"a": args.model, "b": args.model_b, "a_name": a.name, "b_name": b.name, "a_mcts": a.use_mcts, "b_mcts": b.use_mcts,
           "a_backend": a.backend, "b_backend": b.backend, "time": args.time, "sims": args.sims,
           "temperature": args.temperature, "vcf_depth": args.vcf_depth, "vct_depth": args.vct_depth,
           "openings_from": args.openings_from, "openings": len(openings), "seed": args.seed, "workers": args.workers}
    log.write(json.dumps({"config": cfg}, ensure_ascii=False) + "\n")
    print(f"기보: {out}")
    score = {"A": 0, "B": 0, "무": 0}
    by_color = {("A", BLACK): 0, ("A", WHITE): 0, ("B", BLACK): 0, ("B", WHITE): 0}
    total = {"A": [0, 0.0], "B": [0, 0.0]}

    opening_of = dict(openings)

    def record(k: int, games: list[tuple[bool, int, list[int], dict]], spent: dict) -> None:
        for a_black, winner, moves, one in games:
            who = "무" if winner == 0 else "A" if (winner == BLACK) == a_black else "B"
            score[who] += 1
            if who != "무":
                by_color[(who, winner)] += 1
            print(f"오프닝 {k + 1:2} {'A흑 B백' if a_black else 'B흑 A백'}: {'무승부' if winner == 0 else who + ' 승'} "
                  f"({len(moves)}수)   누적 A {score['A']} : B {score['B']} (무 {score['무']})", flush=True)
            log.write(json.dumps({"k": k, "a_black": a_black, "black": a.name if a_black else b.name,
                                  "white": b.name if a_black else a.name, "winner": winner,
                                  "winner_side": {"A": "A", "B": "B", "무": "draw"}[who],
                                  "opening_plies": len(opening_of[k]), "moves": moves,
                                  "spent": {"A": [one["A"][0], round(one["A"][1], 3)], "B": [one["B"][0], round(one["B"][1], 3)]}},
                                 ensure_ascii=False) + "\n")
            log.flush()
        for name in total:
            total[name][0] += spent[name][0]
            total[name][1] += spent[name][1]

    if args.workers > 1:
        if args.sims is None:
            print("주의: 여러 판을 동시에 두면서 시간으로 제한하면 장치를 나눠 써서 약해집니다 (--sims 권장)")
        ctx = mp.get_context("spawn")
        servers, server_args = [], None
        if args.eval_server == "on" or (args.eval_server == "auto" and sys.platform != "darwin" and a.device.type == "cuda"):
            import remote_eval
            servers = [remote_eval.EvalServer(m, clients=args.workers, ctx=ctx) for m in (args.model, args.model_b)]
            slots = ctx.Queue()
            for i in range(args.workers):
                slots.put(i)
            server_args = ((servers[0].req_q, servers[0].resp_qs), (servers[1].req_q, servers[1].resp_qs), slots)
            print("공유 추론 서버 사용 (모델마다 하나)", flush=True)
        with ctx.Pool(args.workers, initializer=init_worker, initargs=(args, server_args)) as pool:
            for k, games, spent in pool.imap_unordered(play_opening, openings):
                record(k, games, spent)
        for name, s in zip("AB", (srv.close() for srv in servers)):
            if s.get("batches"):
                print(f"공유 추론 서버 {name}: 묶음 {s['batches']:,}번, 평균 {s['boards'] / s['batches']:.1f}판, "
                      f"GPU 계산 시간 비율 {s['busy'] / max(s['seconds'], 1e-9) * 100:.0f}%", flush=True)
    else:
        global _ais
        _ais = (a, b)
        for task in openings:
            record(*play_opening(task))

    log.close()
    games = len(openings) * 2
    print(f"\n결과: A {score['A']}승 / B {score['B']}승 / 무 {score['무']}  (총 {games}판, A 승률 {score['A'] / games * 100:.0f}%)")
    print(f"  A: 흑으로 {by_color[('A', BLACK)]}승, 백으로 {by_color[('A', WHITE)]}승   "
          f"B: 흑으로 {by_color[('B', BLACK)]}승, 백으로 {by_color[('B', WHITE)]}승")
    for name, (n, t) in total.items():
        print(f"  {name} 수당 평균 {t / max(n, 1) * 1e3:.0f} ms ({n}수)")
    print(f"  기보: {out}")


if __name__ == "__main__":
    main()
