"""우리 AI 와 Rapfi(외부 오목 엔진) 를 맞붙인다 (창 없음). arena.py 의 Rapfi 판.

- Rapfi: Gomocup(Piskvork) 프로토콜로 표준 입출력을 주고받는 실행 파일. 렌주룰(INFO rule 4), 15×15.
  매 수마다 판 전체를 BOARD 로 보낸다 (첫 수 = 흑, 1 = Rapfi 돌, 2 = 상대 돌) → 오프닝을 미리 깔 수 있다.
- 오프닝: arena.py 와 같다. 첫 수는 중앙, 이후 --opening-plies 수까지 모델 확률로 무작위. 오프닝 하나로 두 판 (AI 흑 / AI 백).
- 오프닝 뒤에는 AI 는 온도 0.
- Rapfi 기력 조절 (아래로 갈수록 거친 방법)
    --strength 0~100   Rapfi 의 기력 수준 (100 = 제한 없음). 낮추면 탐색 깊이가 4~16 으로 묶이고, 상위 후보 수 중에서 무작위로 고른다
    --rapfi-depth      탐색 깊이 상한
    --rapfi-nodes      탐색 노드 수 상한
    --rapfi-time       수당 생각 시간 (기본: --time 과 같음)
- --workers 를 2 이상으로 주면 여러 판을 동시에 둔다. GPU 를 나눠 쓰므로 AI 는 --sims (탐색 횟수) 로 제한해야 실력이 같게 유지된다.
- 우리 규칙 엔진은 거짓 금수를 적용하지 않아서, Rapfi(흑) 가 둔 수를 우리 쪽이 금수로 보는 경우가 드물게 있다. 그 횟수를 같이 센다.

사용 (train 폴더에서)
    uv run python arena_rapfi.py --openings 50 --time 1.0                  # 100판, 양쪽 1초/수
    uv run python arena_rapfi.py --openings 10 --strength 30               # Rapfi 기력 30
    uv run python arena_rapfi.py --openings 50 --sims 1600 --workers 4     # 4판씩 동시에
    uv run python arena_rapfi.py --selfplay --openings 100 --workers 24    # Rapfi 끼리 (기보 = 학습 데이터 후보)
    uv run python arena_rapfi.py --selfplay --minutes 60 --workers 15 --opening-plies 16   # 1시간 동안 계속 생성

끝나면 분당 몇 판 / 몇 수가 나왔는지도 같이 찍는다 (기보는 jsonl 로 남는다).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import queue
import random
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from arena import make_opening
from engine import AI, BLACK, EMPTY, WHITE, Game, N, latest_export
from opening_book import OpeningBook

HERE = Path(__file__).parent
RAPFI_DIR = HERE.parent / "scratch" / "rapfi-engine"
RAPFI_EXE = {"win32": "pbrain-rapfi-windows-avx2.exe", "darwin": "pbrain-rapfi-macos-apple-silicon",
             "linux": "pbrain-rapfi-linux-clang-avx2"}
MOVE_RE = re.compile(r"^(\d+),(\d+)$")


class Rapfi:
    """Rapfi 프로세스 하나. choose(moves) 로 다음 수를 받는다."""

    def __init__(self, exe: Path, turn_ms: int, strength: int = 100, threads: int = 1,
                 max_nodes: int | None = None, max_depth: int | None = None) -> None:
        # 설정 파일(config.toml) 과 가중치를 실행 파일 옆에서 찾으므로 그 폴더에서 띄운다
        self.p = subprocess.Popen([str(exe)], cwd=exe.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1)
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        self.wait = turn_ms / 1000 + 60  # 응답을 이만큼 기다려도 없으면 멈춘 것으로 본다
        self.send(f"START {N}")
        self.read(lambda s: s == "OK")
        info = {"rule": 4, "timeout_turn": turn_ms, "timeout_match": 0, "time_left": 2147483647,
                "thread_num": threads, "strength": strength}
        if max_nodes:
            info["max_node"] = max_nodes
        if max_depth:
            info["max_depth"] = max_depth
        for k, v in info.items():
            self.send(f"INFO {k} {v}")

    def _pump(self) -> None:
        for line in self.p.stdout:
            self.lines.put(line.strip())
        self.lines.put(None)

    def send(self, text: str) -> None:
        self.p.stdin.write(text + "\n")
        self.p.stdin.flush()

    def read(self, accept):
        """accept(줄) 이 참인 줄이 나올 때까지 읽는다 (MESSAGE 등은 버림)"""
        while True:
            try:
                line = self.lines.get(timeout=self.wait)
            except queue.Empty:
                raise RuntimeError("Rapfi 응답 없음") from None
            if line is None:
                raise RuntimeError("Rapfi 가 종료됨")
            if line.startswith("ERROR"):
                raise RuntimeError("Rapfi: " + line)
            r = accept(line)
            if r:
                return r

    def new_game(self) -> None:
        self.send("RESTART")
        self.read(lambda s: s == "OK")

    def choose(self, moves: list[int]) -> int:
        if not moves:
            self.send("BEGIN")
        else:
            mine = len(moves) % 2  # Rapfi 가 둘 차례 → 지금까지 둔 수 중 Rapfi 것은 뒤에서부터 한 칸 건너 하나씩
            rows = [f"{m % N},{m // N},{1 if i % 2 == mine else 2}" for i, m in enumerate(moves)]
            self.send("\n".join(["BOARD", *rows, "DONE"]))
        x, y = map(int, self.read(MOVE_RE.match).groups())
        self.settle()
        return y * N + x

    def settle(self) -> int:
        """Rapfi 는 수를 출력한 직후에도 잠깐 '생각 중' 상태이고, 그 사이에 받은 명령은 버린다
        (BOARD 가 버려지면 뒤따르는 돌 좌표를 명령으로 읽어 오류가 난다).
        그래서 수를 받은 뒤 ABOUT 에 답이 올 때까지 다시 보내며 기다린다. 반환: 버려진 횟수"""
        for dropped in range(400):
            self.send("ABOUT")
            deadline = time.perf_counter() + 0.05
            while (left := deadline - time.perf_counter()) > 0:
                try:
                    line = self.lines.get(timeout=left)
                except queue.Empty:
                    break
                if line is None:
                    raise RuntimeError("Rapfi 가 종료됨")
                if line.startswith("name="):
                    return dropped
        raise RuntimeError("Rapfi 가 명령을 받지 않음")

    def close(self) -> None:
        try:
            self.send("END")
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


_ai: AI | None = None
_rapfi: Rapfi | None = None
_current: Game | None = None  # 지금 두는 판 (오류가 나면 그때까지의 수순을 남기려고)
_cfg: dict = {}


def start_rapfi() -> None:
    global _rapfi
    _rapfi = Rapfi(Path(_cfg["rapfi"]), _cfg["rapfi_ms"], _cfg["strength"], _cfg["rapfi_threads"],
                   _cfg["rapfi_nodes"], _cfg["rapfi_depth"])


def init_worker(cfg: dict, ai: AI | None = None) -> None:
    global _ai, _cfg
    _cfg = cfg
    if not cfg["selfplay"]:  # Rapfi 끼리 둘 때는 모델을 올리지 않는다
        _ai = ai or AI(Path(cfg["model"]))
        _ai.temperature = 0.0
        _ai.think_time = cfg["time"] if cfg["sims"] is None else 600.0
        _ai.max_sims = cfg["sims"] or _ai.max_sims
        _ai.set_level(cfg["level"])  # 위 설정 뒤에 적용 → 난이도에 적힌 항목이 우선 (예: mid 의 탐색 횟수)
        if cfg.get("vct_depth") is not None:
            _ai.vct_depth = cfg["vct_depth"]
        if cfg.get("book"):
            _ai.book = OpeningBook.load(*cfg["book"])
            _ai.book_sides = {"black": (BLACK,), "white": (WHITE,), "both": (BLACK, WHITE)}[cfg["book_sides"]]
    start_rapfi()


def safe_game(task: tuple[int, list[int], bool]) -> dict:
    """run_game 과 같지만, 도중에 오류가 나면 그 판만 버리고 Rapfi 를 새로 띄운다 (오래 돌릴 때 한 판 때문에 전체가 멈추지 않게)"""
    try:
        return run_game(task)
    except Exception as e:
        tb = traceback.format_exc()
        try:
            _rapfi.p.kill()
        except Exception:
            pass
        start_rapfi()
        # 오류 난 판도 기보에 남긴다 (그때까지의 수순 + traceback) → 다시 재현해서 고칠 수 있게
        g = _current
        return {"k": task[0], "ai_black": task[2], "error": f"{type(e).__name__}: {e}", "traceback": tb,
                "moves": list(g.moves) if g is not None else [], "opening_plies": len(task[1])}


def dispatch(pool, tasks, workers: int):
    """workers 판까지만 동시에 맡기고, 한 판이 끝날 때마다 다음 판을 맡긴다.
    (판을 미리 다 만들어 두지 않으므로 --minutes 처럼 도중에 그만 만들 수 있다)"""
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


def run_game(task: tuple[int, list[int], bool]) -> dict:
    """한 판. task = (오프닝 번호, 오프닝, AI 가 흑인지). _ai 가 없으면 Rapfi 가 양쪽을 다 둔다"""
    global _current
    k, opening, ai_black = task
    g = _current = Game()
    for m in opening:
        g.play(m)
    _rapfi.new_game()
    spent = {"ai": [0, 0.0], "rapfi": [0, 0.0]}
    sims, odd = [], 0  # 탐색을 쓴 수의 탐색 횟수, Rapfi(흑) 수 중 우리 규칙으로는 금수인 것
    book = []  # AI 가 오프닝 북으로 둔 수의 번호 (0부터)
    t0 = time.time()
    while g.winner is None:
        who = "ai" if _ai is not None and (g.to_move == BLACK) == ai_black else "rapfi"
        t = time.perf_counter()
        m = _ai.choose(g) if who == "ai" else _rapfi.choose(g.moves)
        spent[who][0] += 1
        spent[who][1] += time.perf_counter() - t
        if g.board[m] != EMPTY:
            raise RuntimeError(f"{who} 가 이미 돌이 있는 칸에 둠: {m % N},{m // N}")
        if who == "ai" and _ai.last_result is not None:
            sims.append(_ai.last_result.sims)
        if who == "ai" and _ai.last_reason.startswith("오프닝 북"):
            book.append(len(g.moves))
        if who == "rapfi" and g.to_move == BLACK and g.is_forbidden(m):
            odd += 1
        g.play(m)
    return {"k": k, "ai_black": ai_black, "winner": g.winner, "moves": g.moves, "opening_plies": len(opening),
            "spent": spent, "sims": sims, "odd": odd, "book": book, "t0": t0, "t1": time.time()}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None, help="AI 의 export 폴더 (기본: models/ 의 최신)")
    p.add_argument("--no-mcts", action="store_true", help="AI 가 탐색 없이 둔다 (규칙 엔진 + 모델 수)")
    p.add_argument("--level", default="high", choices=list(AI.LEVELS), help="AI 난이도 (engine.AI.LEVELS: xhigh 최상 / high_plus 상+ / high 상 / mid 중 / low 하 / lowest 최하 / mcts30 블라인드용)")
    p.add_argument("--vct-depth", type=int, default=None, help="AI 의 VCT 깊이 (자유 위협 수, 0 = 끔. 기본: AI 기본값)")
    p.add_argument("--ai-color", default="both", choices=["both", "black", "white"],
                   help="AI 가 둘 색 (both = 오프닝마다 흑 / 백 두 판, black / white = 그 색으로 한 판씩)")
    p.add_argument("--book", nargs="*", default=None, help="AI 가 쓸 오프닝 북 (make_opening_book.py 의 json, 흑 북 / 백 북 여러 개 가능)")
    p.add_argument("--book-sides", default="both", choices=["black", "white", "both"], help="북을 쓸 쪽 (AI 가 이 색일 때만)")
    p.add_argument("--selfplay", action="store_true", help="Rapfi 가 양쪽을 다 둔다 (오프닝마다 한 판)")
    p.add_argument("--openings", type=int, default=50, help="오프닝 수 (판 수 = 오프닝 × 2, --selfplay 면 × 1)")
    p.add_argument("--opening-plies", type=int, default=4, help="오프닝으로 미리 두는 수")
    p.add_argument("--openings-from", default=None,
                   help="이 기보(jsonl)에 쓰인 오프닝을 그대로 다시 쓴다 (--openings / --opening-plies / --seed / --minutes 무시). "
                        "오프닝은 모델 확률로 뽑으므로 모델이 다르면 시드가 같아도 달라진다 → 모델끼리 비교할 때는 이걸로 맞춘다")
    p.add_argument("--minutes", type=float, default=None,
                   help="이 시간(분) 동안 새 판을 계속 시작한다 (--openings 무시. 두던 판은 끝까지 둔다)")
    p.add_argument("--time", type=float, default=1.0, help="AI 탐색 시간 (초/수)")
    p.add_argument("--sims", type=int, default=None, help="AI 탐색 횟수/수 (주면 시간 대신 이것으로 제한)")
    p.add_argument("--rapfi", default=None, help="Rapfi 실행 파일 (기본: scratch/rapfi-engine 의 이 OS 용)")
    p.add_argument("--rapfi-time", type=float, default=None, help="Rapfi 생각 시간 (초/수, 기본: --time)")
    p.add_argument("--strength", type=int, default=100, help="Rapfi 기력 0~100 (100 = 제한 없음)")
    p.add_argument("--rapfi-nodes", type=int, default=None, help="Rapfi 탐색 노드 수 상한")
    p.add_argument("--rapfi-depth", type=int, default=None, help="Rapfi 탐색 깊이 상한")
    p.add_argument("--rapfi-threads", type=int, default=1)
    p.add_argument("--workers", type=int, default=1, help="동시에 두는 판 수 (2 이상이면 --sims 를 같이 줄 것)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="기보를 남길 jsonl 파일 (기본: scratch/rapfi_arena/날짜_시각.jsonl)")
    args = p.parse_args()

    model_dir = Path(args.model) if args.model else latest_export(HERE / "models")
    exe = Path(args.rapfi) if args.rapfi else RAPFI_DIR / RAPFI_EXE.get(sys.platform, RAPFI_EXE["linux"])
    if not exe.exists():
        sys.exit(f"Rapfi 실행 파일이 없습니다: {exe}")
    cfg = {"model": str(model_dir), "selfplay": args.selfplay, "level": args.level, "time": args.time, "sims": args.sims,
           "vct_depth": args.vct_depth, "book": args.book, "book_sides": args.book_sides,
           "rapfi": str(exe.resolve()),
           "rapfi_ms": round((args.rapfi_time or args.time) * 1000), "strength": args.strength,
           "rapfi_threads": args.rapfi_threads, "rapfi_nodes": args.rapfi_nodes, "rapfi_depth": args.rapfi_depth}

    ai = AI(model_dir)
    # 기록용 (worker 들도 같은 환경 변수 OMOK_DTYPE / OMOK_SEARCH / OMOK_BACKEND 로 같은 설정을 쓴다)
    cfg["dtype"], cfg["search"], cfg["backend"] = ai.dtype, type(ai.search).__name__ if ai.search else None, ai.backend
    ai.use_mcts = ai.use_mcts and not args.no_mcts
    level = AI.LEVELS[args.level]  # 화면에 찍을 때는 난이도가 덮어쓰는 값을 반영한다 (실제 적용은 init_worker)
    ai.use_mcts = ai.use_mcts and level.get("use_mcts", True)
    limit = f"{level['max_sims']}회/수" if "max_sims" in level else f"{args.sims}회/수" if args.sims else f"{args.time}초/수"
    limits = [f"{cfg['rapfi_ms'] / 1000}초/수", f"기력 {args.strength}"]
    limits += [f"노드 {args.rapfi_nodes:,}"] if args.rapfi_nodes else []
    limits += [f"깊이 {args.rapfi_depth}"] if args.rapfi_depth else []
    fixed = None  # 다른 대결에서 쓴 오프닝 (오프닝 번호 순)
    if args.openings_from:
        seen: dict[int, list[int]] = {}
        for line in Path(args.openings_from).read_text(encoding="utf-8").splitlines()[1:]:
            r = json.loads(line)
            if "moves" in r:
                seen.setdefault(r["k"], r["moves"][:r["opening_plies"]])
        fixed = [seen[k] for k in sorted(seen)]
        args.openings, args.opening_plies, args.minutes = len(fixed), len(fixed[0]), None
    per_opening = 1 if args.selfplay or args.ai_color != "both" else 2
    print(("AI    = (없음: Rapfi 가 양쪽을 다 둠)\n" if args.selfplay else
           f"AI    = {ai.name} (난이도 {args.level}, {'탐색 ' + limit if ai.use_mcts else '탐색 없음'}, "
           f"VCT 깊이 {ai.vct_depth if args.vct_depth is None else args.vct_depth}, {ai.backend}, "
           f"{cfg['search']})\n")
          + f"Rapfi = {exe.name} ({', '.join(limits)}, 스레드 {args.rapfi_threads})\n"
          + (f"{args.minutes:g}분 동안" if args.minutes else f"오프닝 {args.openings}개")
          + f" × {per_opening}판{'' if args.selfplay or args.ai_color == 'both' else ' (AI ' + ('흑' if args.ai_color == 'black' else '백') + '만)'}, 오프닝 {args.opening_plies}수, 동시에 {args.workers}판")
    if args.workers > 1 and args.sims is None and ai.use_mcts and not args.selfplay:
        print("주의: 여러 판을 동시에 두면서 시간으로 제한하면 AI 가 GPU 를 나눠 써서 약해집니다 (--sims 권장)")

    rng = random.Random(args.seed)
    deadline = time.time() + args.minutes * 60 if args.minutes else None
    total = None if args.minutes else args.openings * per_opening

    def make_tasks():
        k = 0
        while time.time() < deadline if deadline else k < args.openings:
            # 오프닝은 Rapfi 끼리 둘 때도 모델 확률로 뽑는다
            opening = fixed[k] if fixed is not None else make_opening(ai, args.opening_plies, rng)
            if args.selfplay or args.ai_color != "white":
                yield k, opening, True
            if not args.selfplay and args.ai_color != "black":
                yield k, opening, False
            k += 1

    out = Path(args.out) if args.out else HERE.parent / "scratch" / "rapfi_arena" / time.strftime("%Y%m%d_%H%M%S.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    score = {"AI": 0, "Rapfi": 0, "무": 0}
    by_color = {("AI", BLACK): 0, ("AI", WHITE): 0, ("Rapfi", BLACK): 0, ("Rapfi", WHITE): 0}
    spent = {"ai": [0, 0.0], "rapfi": [0, 0.0]}
    sims, plies, odd = [], 0, 0
    wins = {BLACK: 0, WHITE: 0, 0: 0}  # 색별 승수 (0 = 무승부)
    new_plies, first, last = 0, float("inf"), 0.0  # 오프닝 뒤에 둔 수 (= 새로 생긴 학습용 판), 첫 판 시작 / 마지막 판 끝 시각

    if args.workers > 1:
        pool = mp.Pool(args.workers, initializer=_init_pool, initargs=(cfg, args.no_mcts))
        results = dispatch(pool, make_tasks(), args.workers)
    else:
        init_worker(cfg, ai)
        pool, results = None, map(safe_game, make_tasks())

    games = failed = 0
    with out.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"config": cfg, "openings": args.openings, "opening_plies": args.opening_plies,
                            "minutes": args.minutes, "seed": args.seed}, ensure_ascii=False) + "\n")
        for r in results:
            if "error" in r:
                failed += 1
                tail = r.get("traceback", "").strip().splitlines()[-6:]
                print(f"  오프닝 {r['k'] + 1} 버림: {r['error']} ({len(r.get('moves', []))}수째)", flush=True)
                for ln in tail:
                    print("    " + ln, flush=True)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                if failed > 20:
                    sys.exit("오류가 너무 많아 멈춥니다")
                continue
            games += 1
            done = games
            winner, ai_black = r["winner"], r["ai_black"]
            who = "무" if winner == 0 else "AI" if (winner == BLACK) == ai_black else "Rapfi"
            wins[winner] += 1
            if not args.selfplay:
                score[who] += 1
                if who != "무":
                    by_color[(who, winner)] += 1
            for name in spent:
                spent[name][0] += r["spent"][name][0]
                spent[name][1] += r["spent"][name][1]
            sims += r["sims"]
            plies += len(r["moves"])
            new_plies += len(r["moves"]) - r["opening_plies"]
            first, last = min(first, r["t0"]), max(last, r["t1"])
            odd += r["odd"]
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            result = "무승부" if winner == 0 else ("흑 승" if winner == BLACK else "백 승") if args.selfplay else who + " 승"
            sides = "Rapfi 끼리" if args.selfplay else "AI흑 Rapfi백" if ai_black else "Rapfi흑 AI백"
            tally = (f"흑 {wins[BLACK]} : 백 {wins[WHITE]} (무 {wins[0]})" if args.selfplay else
                     f"AI {score['AI']} : Rapfi {score['Rapfi']} (무 {score['무']})")
            booked = f", 북 {len(r['book'])}수 ~{r['book'][-1] + 1}수째" if r.get("book") else ""
            print(f"{done:3}{f'/{total}' if total else ''} 오프닝 {r['k'] + 1:2} {sides}: {result} ({len(r['moves'])}수{booked})   "
                  f"누적 {tally}", flush=True)

    if pool:
        pool.close()
        pool.join()
    else:
        _rapfi.close()

    if failed:
        print(f"\n오류로 버린 판: {failed}")
    if not games:
        sys.exit("끝난 판이 없습니다")
    if args.selfplay:
        print(f"\n결과: 흑 {wins[BLACK]}승 / 백 {wins[WHITE]}승 / 무 {wins[0]}  (총 {games}판)")
    else:
        print(f"\n결과: AI {score['AI']}승 / Rapfi {score['Rapfi']}승 / 무 {score['무']}  "
              f"(총 {games}판, AI 승률 {score['AI'] / games * 100:.0f}%)")
        print(f"  AI: 흑으로 {by_color[('AI', BLACK)]}승, 백으로 {by_color[('AI', WHITE)]}승   "
              f"Rapfi: 흑으로 {by_color[('Rapfi', BLACK)]}승, 백으로 {by_color[('Rapfi', WHITE)]}승")
    print(f"  판당 평균 {plies / games:.1f}수")
    minutes = max(last - first, 1e-9) / 60  # 프로세스를 띄우는 시간은 빼고, 첫 판 시작 ~ 마지막 판 끝
    print(f"  생성 속도 ({minutes:.1f}분): 분당 {games / minutes:.1f}판, 오프닝 뒤 판(수) 분당 {new_plies / minutes:,.0f}개"
          f" (그중 Rapfi 가 둔 수 분당 {spent['rapfi'][0] / minutes:,.0f}개)")
    for label, name in (("AI", "ai"), ("Rapfi", "rapfi")):
        n, t = spent[name]
        if n:
            print(f"  {label} 수당 평균 {t / n * 1e3:.0f} ms ({n}수)")
    if sims:
        print(f"  AI 탐색 횟수: 수당 평균 {sum(sims) / len(sims):,.0f}회 (탐색을 쓴 {len(sims)}수)")
    if odd:
        print(f"  Rapfi(흑) 수 중 우리 규칙으로는 금수인 수: {odd}번 (거짓 금수 차이)")
    print(f"  기보: {out}")


def _init_pool(cfg: dict, no_mcts: bool) -> None:
    init_worker(cfg)
    if _ai is not None:
        _ai.use_mcts = _ai.use_mcts and not no_mcts


if __name__ == "__main__":
    main()
