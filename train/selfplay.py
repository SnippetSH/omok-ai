"""학습용 대국을 만든다: AI 자가대국 + AI 대 Rapfi. 수마다 탐색 결과 (방문 분포, 승률) 를 같이 남긴다 (loop.py 의 1단계).

대국 종류
- self : AI 가 양쪽을 다 둔다.
- rapfi: AI 대 Rapfi (기력 100, 노드 제한). 오프닝 하나로 두 판 (AI 흑 / AI 백). AI 가 지는 판의 국면을 얻으려는 것.
  Rapfi 차례의 국면도 --full-prob 확률로 AI 가 탐색만 해서 (수는 Rapfi 것을 둠) 방문 분포를 남긴다.
- --relabel 기보.jsonl: 새로 두지 않고, 이미 있는 기보 (arena / arena_rapfi / 이 파일의 출력) 의 국면을 다시 탐색해서
  같은 형식으로 남긴다 (예전 기보를 지금 모델로 재라벨링).

탐색 횟수 섞기: 수마다 --full-prob 확률로 --sims-full 회, 아니면 --sims-fast 회 탐색한다.
많이 탐색한 수 (full) 만 정책 정답으로 쓰고, 나머지는 대국을 빨리 끝내 승패 정답을 늘리는 역할이다.

다양성: 오프닝은 모델 확률로 뽑은 --opening-plies 수 (범위면 판마다 그 안에서 무작위) 중 모델이 본 흑 승률이
--opening-band 안인 것,
오프닝 뒤 --temp-plies 수 동안은 방문 횟수에 온도 --temp 를 걸어 뽑는다. 그 뒤는 최다 방문 수.
(탐색 트리에 무작위 잡음은 넣지 않는다. 모델이 안 보던 수는 Rapfi 라벨이 정책 정답에 넣어 준다.)

출력 (jsonl): 첫 줄 = 설정, 그 뒤 한 줄 = 한 판
  {"k", "kind": "self" / "rapfi" / "relabel", "ai_black": 참 / 거짓 / null, "winner": 1 / -1 / 0, "moves", "opening_plies",
   "plies": [오프닝 뒤 수마다 {"why", "full", "v": {칸: 방문 횟수} 또는 null, "q": 둘 차례 쪽 승률 또는 null}]}
  why = search (탐색) / win (5목) / block (상대 사 막기) / vcf / vct (강제 승리 수순) / rapfi (Rapfi 가 둔 수, 탐색 안 함)
  arena_rapfi.py 의 기보와 같은 키 (moves / winner / opening_plies) 를 써서 기존 도구가 그대로 읽는다.

사용 (train 폴더에서)
    uv run python selfplay.py --model ../scratch/big_model/bigep6_15 --minutes 60 --workers 4 --out ../scratch/loop/games.jsonl
    uv run python selfplay.py --model M --relabel ../scratch/rapfi_arena/x.jsonl --out relabeled.jsonl
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import queue
import random
import sys
import time
import traceback
from pathlib import Path

import remote_eval
from arena import make_opening
from arena_rapfi import RAPFI_DIR, RAPFI_EXE, Rapfi
from engine import AI, BLACK, EMPTY, Game, N

_ai: AI | None = None
_rapfi: Rapfi | None = None
_cfg: dict = {}
_rng = random.Random()
WHY = (("5목 완성", "win"), ("상대 사 막기", "block"), ("VCF 공격", "vcf"), ("VCT 공격", "vct"))


def init_worker(cfg: dict, seed: int, server: tuple | None = None) -> None:
    """server: 공유 추론 서버 (remote_eval) 를 쓸 때 (요청 큐, 응답 큐 목록, 남은 클라이언트 번호 큐)"""
    global _ai, _cfg, _rng
    _cfg = cfg
    _rng = random.Random(seed + (mp.current_process()._identity or (0,))[0] * 7919)
    if server is not None:
        import os

        import torch
        os.environ["OMOK_DEVICE"] = "cpu"  # 이 워커는 CUDA 를 쓰지 않는다 (평가는 서버가)
        torch.set_num_threads(1)
    _ai = AI(Path(cfg["model"]))
    if server is not None:
        req_q, resp_qs, slots = server
        cid = slots.get()
        remote_eval.attach(_ai, (cid, req_q, resp_qs[cid]))
    _ai.rng = _rng
    _ai.think_time = 600.0
    _ai.vct_depth = cfg["vct_depth"]


def start_rapfi() -> None:
    global _rapfi
    if _rapfi is not None:
        try:
            _rapfi.p.kill()
        except Exception:
            pass
    _rapfi = Rapfi(Path(_cfg["rapfi"]), 0, 100, 1, _cfg["rapfi_nodes"])


def think(g: Game, full: bool, temp: float) -> tuple[int, dict]:
    """AI 가 g 에서 수를 고른다 → (수, 그 수의 기록)"""
    _ai.max_sims = _cfg["sims_full"] if full else _cfg["sims_fast"]
    _ai.temperature = temp
    m = _ai.choose(g)
    r = _ai.last_result
    if r is None:  # 규칙으로 정해진 수 (탐색 없음)
        why = next((w for text, w in WHY if _ai.last_reason.startswith(text)), "rule")
        q = 1.0 if why in ("win", "vcf", "vct") else None
        return m, {"why": why, "full": True, "v": {str(m): 1}, "q": q}
    if r.proven == 1:
        return m, {"why": "search", "full": True, "v": {str(r.move): 1}, "q": 1.0}
    if r.proven == -1 or not r.visits:  # 확정 패배: 방문 분포에 뜻이 없다
        return m, {"why": "search", "full": full, "v": None, "q": 0.0 if r.proven == -1 else None}
    top = max(r.visits, key=r.visits.get)
    return m, {"why": "search", "full": full, "v": {str(k): n for k, n in r.visits.items() if n > 0},
               "q": round(r.winrates.get(top, r.winrate), 4)}


def play_game(task: dict) -> dict:
    kind, ai_black = task["kind"], task.get("ai_black")
    g = Game()
    for m in task["opening"]:
        g.play(m)
    if kind == "rapfi":
        if _rapfi is None:
            start_rapfi()
        _rapfi.new_game()
    plies, t0 = [], time.time()
    given = task.get("moves")  # relabel: 둘 수가 정해져 있다
    while g.winner is None and (given is None or len(g.moves) < len(given)):
        i = len(g.moves) - len(task["opening"])
        full = _rng.random() < _cfg["full_prob"]
        temp = _cfg["temp"] if i < _cfg["temp_plies"] else 0.0
        if given is not None:
            rec = think(g, True, 0.0)[1] if full else {"why": "given", "full": False, "v": None, "q": None}
            m = given[len(g.moves)]
        elif kind == "rapfi" and (g.to_move == BLACK) != ai_black:
            # Rapfi 차례: 수는 Rapfi 것을 두고, AI 는 일부 국면만 탐색해서 방문 분포를 남긴다
            rec = think(g, True, 0.0)[1] if full else {"why": "rapfi", "full": False, "v": None, "q": None}
            m = _rapfi.choose(g.moves)
            if g.board[m] != EMPTY:
                raise RuntimeError(f"Rapfi 가 이미 돌이 있는 칸에 둠: {m % N},{m // N}")
        else:
            m, rec = think(g, full, temp)
        plies.append(rec)
        g.play(m)
    return {"k": task["k"], "kind": kind, "ai_black": ai_black, "winner": g.winner if given is None else task["winner"],
            "moves": list(g.moves), "opening_plies": len(task["opening"]), "plies": plies, "t0": t0, "t1": time.time()}


def safe_game(task: dict) -> dict:
    try:
        return play_game(task)
    except Exception as e:
        if task["kind"] == "rapfi":
            start_rapfi()
        return {"k": task["k"], "kind": task["kind"], "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}


def dispatch(pool, tasks, workers: int):
    """workers 판까지만 동시에 맡기고, 한 판이 끝날 때마다 다음 판을 맡긴다 (--minutes 로 도중에 그만 만들 수 있게)"""
    done: queue.Queue = queue.Queue()
    flying = 0
    while True:
        while flying < workers and (t := next(tasks, None)) is not None:
            pool.apply_async(safe_game, (t,), callback=done.put, error_callback=done.put)
            flying += 1
        if not flying:
            return
        r = done.get()
        flying -= 1
        if isinstance(r, BaseException):
            raise r
        yield r


def balanced_opening(ai: AI, plies: int, rng: random.Random, band: tuple[float, float], tries: int = 30) -> list[int]:
    """모델 확률로 뽑은 오프닝 중, 모델이 본 흑 승률이 band 안인 것 (한쪽이 이미 유리한 판만 두지 않게).
    tries 번 안에 못 찾으면 그중 50% 에 가장 가까운 것"""
    best, best_gap = None, 2.0
    for _ in range(tries):
        opening = make_opening(ai, plies, rng)
        g = Game()
        for m in opening:
            g.play(m)
        v = ai.evaluate(g)[1]
        black = 0.5 if v is None else v if g.to_move == BLACK else 1 - v
        if band[0] <= black <= band[1]:
            return opening
        if abs(black - 0.5) < best_gap:
            best, best_gap = opening, abs(black - 0.5)
    return best


def torch_cuda() -> bool:
    import torch
    return torch.cuda.is_available()


def make_opener(model: str, server: "remote_eval.EvalServer | None") -> AI:
    """오프닝 뽑기용 AI. 서버가 있으면 마지막 클라이언트 번호로 서버에 평가를 맡긴다 (이 프로세스는 CUDA 를 안 씀)"""
    if server is None:
        return AI(Path(model))
    import os
    old = os.environ.get("OMOK_DEVICE")
    os.environ["OMOK_DEVICE"] = "cpu"
    try:
        ai = AI(Path(model))
    finally:
        if old is None:
            os.environ.pop("OMOK_DEVICE", None)
        else:
            os.environ["OMOK_DEVICE"] = old
    remote_eval.attach(ai, server.client(len(server.resp_qs) - 1))
    return ai


def plies_range(text: str) -> tuple[int, int]:
    lo, _, hi = text.partition("-")
    return int(lo), int(hi or lo)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="AI 의 export 폴더")
    p.add_argument("--out", required=True, help="기보를 남길 jsonl")
    p.add_argument("--minutes", type=float, default=None, help="이 시간(분) 동안 새 판을 계속 시작한다 (두던 판은 끝까지 둔다)")
    p.add_argument("--games", type=int, default=100, help="판 수 (--minutes 를 주면 무시)")
    p.add_argument("--workers", type=int, default=4, help="동시에 두는 판 수")
    p.add_argument("--rapfi-ratio", type=float, default=0.3, help="AI 대 Rapfi 대국의 비율 (0 = 자가대국만)")
    p.add_argument("--rapfi-nodes", type=int, default=200_000, help="대국 상대 Rapfi 의 수당 노드 제한")
    p.add_argument("--rapfi", default=None, help="Rapfi 실행 파일 (기본: scratch/rapfi-engine 의 이 OS 용)")
    p.add_argument("--sims-full", type=int, default=1200, help="많이 탐색하는 수의 탐색 횟수 (정책 정답으로 씀)")
    p.add_argument("--sims-fast", type=int, default=200, help="빨리 두는 수의 탐색 횟수")
    p.add_argument("--full-prob", type=float, default=0.25, help="수마다 많이 탐색할 확률")
    p.add_argument("--vct-depth", type=int, default=4)
    p.add_argument("--opening-plies", default="4-8", help="오프닝 수 (범위면 판마다 그 안에서 무작위)")
    p.add_argument("--opening-band", default="0.3-0.7", help="오프닝을 받아들이는 흑 승률 범위 (모델 가치 기준)")
    p.add_argument("--temp", type=float, default=0.8, help="오프닝 뒤 --temp-plies 수 동안의 온도 (방문 횟수에 적용)")
    p.add_argument("--temp-plies", type=int, default=8)
    p.add_argument("--relabel", default=None, help="이 기보(jsonl)의 국면을 다시 탐색한다 (새로 두지 않음, --full-prob 확률로 국면을 고름)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--eval-server", choices=("auto", "on", "off"), default="auto",
                   help="워커들의 신경망 평가를 GPU 프로세스 하나에 모아 묶어서 계산 (remote_eval.py). auto = CUDA 가 있으면 켬")
    args = p.parse_args()

    seed = args.seed if args.seed is not None else int(time.time())
    exe = Path(args.rapfi) if args.rapfi else RAPFI_DIR / RAPFI_EXE.get(sys.platform, RAPFI_EXE["linux"])
    if args.rapfi_ratio > 0 and not args.relabel and not exe.exists():
        sys.exit(f"Rapfi 실행 파일이 없습니다: {exe}")
    cfg = {"model": str(Path(args.model).resolve()), "rapfi": str(exe.resolve()), "rapfi_nodes": args.rapfi_nodes,
           "rapfi_ratio": args.rapfi_ratio, "sims_full": args.sims_full, "sims_fast": args.sims_fast,
           "full_prob": args.full_prob, "vct_depth": args.vct_depth, "opening_plies": args.opening_plies, "opening_band": args.opening_band,
           "temp": args.temp, "temp_plies": args.temp_plies, "relabel": args.relabel, "seed": seed}
    rng = random.Random(seed)
    lo, hi = plies_range(args.opening_plies)
    deadline = time.time() + args.minutes * 60 if args.minutes else None

    # Rapfi 대국은 오프닝 하나에 두 판이라, 판 수 기준 비율이 --rapfi-ratio 가 되도록 오프닝을 고를 확률을 맞춘다
    p_rapfi = args.rapfi_ratio / (2 - args.rapfi_ratio)
    band = tuple(float(v) for v in args.opening_band.split("-"))

    use_server = args.eval_server == "on" or (args.eval_server == "auto" and sys.platform != "darwin" and torch_cuda())
    server = remote_eval.EvalServer(args.model, clients=args.workers + 1) if use_server else None
    server_args = None
    if server is not None:
        slots = mp.Queue()
        for i in range(args.workers):
            slots.put(i)
        server_args = (server.req_q, server.resp_qs, slots)

    def new_tasks():
        opener = make_opener(args.model, server)  # 오프닝을 뽑을 때만 쓴다 (탐색 없음)
        k = n = 0
        while time.time() < deadline if deadline else n < args.games:
            opening = balanced_opening(opener, rng.randint(lo, hi), rng, band)
            if rng.random() < p_rapfi:
                yield {"k": k, "kind": "rapfi", "ai_black": True, "opening": opening}
                yield {"k": k, "kind": "rapfi", "ai_black": False, "opening": opening}
                n += 2
            else:
                yield {"k": k, "kind": "self", "opening": opening}
                n += 1
            k += 1

    def relabel_tasks():
        k = 0
        for line in Path(args.relabel).read_text(encoding="utf-8").splitlines()[1:]:
            r = json.loads(line)
            if "moves" in r and r.get("winner") is not None:
                yield {"k": k, "kind": "relabel", "opening": r["moves"][:r["opening_plies"]], "moves": r["moves"],
                       "winner": r["winner"]}
                k += 1

    print(f"모델 {Path(args.model).name}, 동시에 {args.workers}판, 탐색 {args.sims_full} / {args.sims_fast}회 "
          f"(많이 탐색할 확률 {args.full_prob:g}), VCT 깊이 {args.vct_depth}"
          + (f", 재라벨링 {args.relabel}" if args.relabel else
             f", Rapfi 대국 비율 {args.rapfi_ratio:g} (노드 {args.rapfi_nodes:,}), 오프닝 {args.opening_plies}수, "
             + (f"{args.minutes:g}분 동안" if args.minutes else f"{args.games}판"))
          + (", 공유 추론 서버" if server is not None else ""), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = {"self": 0, "rapfi": 0, "relabel": 0}
    wins = {"self": [0, 0, 0], "rapfi": [0, 0, 0]}  # self: 흑 / 백 / 무, rapfi: AI / Rapfi / 무
    positions = searched = failed = 0
    first, last = float("inf"), 0.0
    with mp.Pool(args.workers, initializer=init_worker, initargs=(cfg, seed, server_args)) as pool, \
            out.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"config": cfg}, ensure_ascii=False) + "\n")
        for r in dispatch(pool, relabel_tasks() if args.relabel else new_tasks(), args.workers):
            if "error" in r:
                failed += 1
                print(f"  버림 ({r['kind']}): {r['error']}\n" + "\n".join("    " + s for s in r["traceback"].splitlines()[-4:]), flush=True)
                if failed > 20:
                    sys.exit("오류가 너무 많아 멈춥니다")
                continue
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            kind, w = r["kind"], r["winner"]
            count[kind] += 1
            positions += len(r["plies"])
            searched += sum(1 for s in r["plies"] if s["why"] == "search" and s["full"] and s["v"])
            first, last = min(first, r["t0"]), max(last, r["t1"])
            if kind == "self":
                wins["self"][0 if w == 1 else 1 if w == -1 else 2] += 1
            elif kind == "rapfi":
                wins["rapfi"][2 if w == 0 else 0 if (w == BLACK) == r["ai_black"] else 1] += 1
            n = sum(count.values())
            if n % 10 == 0:
                mins = max(last - first, 1e-9) / 60
                print(f"{n}판, 국면 {positions:,} (분당 {positions / mins:,.0f}), 자가 흑 {wins['self'][0]} : 백 {wins['self'][1]} "
                      f"(무 {wins['self'][2]}), Rapfi 대국 AI {wins['rapfi'][0]} : Rapfi {wins['rapfi'][1]} (무 {wins['rapfi'][2]})",
                      flush=True)
    if server is not None:
        s = server.close()
        if s.get("batches"):
            print(f"공유 추론 서버 ({s['device']} {s['dtype']}): 묶음 {s['batches']:,}번, 평균 {s['boards'] / s['batches']:.1f}판, "
                  f"GPU 계산 시간 비율 {s['busy'] / max(s['seconds'], 1e-9) * 100:.0f}%", flush=True)
    n = sum(count.values())
    if not n:
        sys.exit("끝난 판이 없습니다")
    mins = max(last - first, 1e-9) / 60
    print(f"\n{n}판 (자가 {count['self']}, Rapfi 대국 {count['rapfi']}, 재라벨링 {count['relabel']}), 버린 판 {failed}")
    print(f"  국면 {positions:,}개 (그중 많이 탐색한 것 {searched:,}개), {mins:.1f}분, 분당 {positions / mins:,.0f}개")
    print(f"  자가대국: 흑 {wins['self'][0]}승 / 백 {wins['self'][1]}승 / 무 {wins['self'][2]}")
    print(f"  Rapfi 대국: AI {wins['rapfi'][0]}승 / Rapfi {wins['rapfi'][1]}승 / 무 {wins['rapfi'][2]}")
    print(f"  기보: {out}")


if __name__ == "__main__":
    main()
