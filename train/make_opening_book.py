"""Rapfi 로 오프닝 북을 만든다 (천원 시작, 렌주룰). opening_book.py 가 읽는 json 을 쓴다.

--side 로 누구의 북인지 정한다 (black = 흑 북, white = 백 북). 트리를 수 단위로 한 층씩 펼친다
(같은 판 / 대칭인 판은 하나로 합침, opening_book.canonical).
- 우리 차례 국면: Rapfi (기력 100) 에게 --our-ms 동안 생각시켜 최선의 수 하나만 따라간다.
  흑 북: 천원 렌주는 흑 필승이라 대부분 Rapfi 가 찾은 필승 수다.
  백 북: 백은 이론상 진 판이라, Rapfi 가 지는 국면에서 고르는 수 (필승 수순을 가장 오래 늦추는 수) 가 된다
  → 완벽하지 않은 흑 (사람, 약한 엔진) 이 이기기 가장 어려운 길. 흑이 실수해 백이 유리해지면 그대로 최선의 수.
- 상대 차례 국면: Rapfi 에게 --opp-ms 동안 생각시킨 수 + 모델 정책 상위 --opp-top 수 (확률 --opp-min-p 이상,
  대칭으로 같은 판이 되는 수는 건너뜀) 로 모두 가지를 친다. 상대가 어떻게 두든 우리 답이 있어야 하므로 상대 쪽만 넓힌다.
  --early-stones 를 주면 돌이 그 수 이하인 상대 차례는 모델 후보를 --opp-top-early 개까지 넓힌다.
  --add-games 로 대국 기보를 주면 AI 가 --side 색인 판에서 상대가 실제로 둔 수도 가지로 넣는다 (북 구멍을 대국으로 찾아 메우기).
- 우리 쪽 --moves 번째 돌까지 북에 넣는다 (흑은 천원 = 1번째라 2번째 돌부터).
- 우리 차례에 Rapfi 가 우리 필승 (Eval +M) 을 보더라도, 우리 VCF 가 그 판에서 이기는 수순을 찾을 때만 더 펼치지 않는다.
  Rapfi 의 필승은 수십 수짜리가 많아서 (천원 대결 분석: 흑 4번째 돌에서 M37~49) 엔진이 이어받지 못한다.
  --stop-at-mate 면 Rapfi 필승이면 바로 멈춘다.

오래 걸리므로 Rapfi 결과를 <out>.cache.jsonl 에 하나씩 쌓고, 다시 실행하면 이어서 한다 (설정을 바꿔도 이미 본 국면은 다시 안 봄).
캐시는 국면별 Rapfi 결과라 생각 시간이 다른 북끼리 (흑 북 / 백 북) 는 파일을 나눈다.
북 파일 (<out>) 은 층이 끝날 때마다 새로 쓴다 → 도중에 멈춰도 그때까지의 북을 쓸 수 있다.

사용 (train 폴더에서)
    uv run python make_opening_book.py --side black --model ../scratch/big_15x192/stage2/bigep6_15 --out ../scratch/opening_book/tengen.json \
        --moves 10 --early-stones 5 --add-games <arena_rapfi 기보들>
    uv run python make_opening_book.py --side white --model ../scratch/big_15x192/stage2/bigep6_15 --out ../scratch/opening_book/tengen_white.json \
        --moves 8 --early-stones 4
    uv run python make_opening_book.py ... --moves 4 --our-ms 2000 --opp-ms 500   # 작게 시험
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import omok_rules as rules
from arena_rapfi import MOVE_RE, RAPFI_DIR, RAPFI_EXE, Rapfi
from engine import AI, BLACK, WHITE, Game, N
from make_balanced_openings import EVAL_RE
from opening_book import canonical, inverse, transform

CENTER = 7 * N + 7


class RapfiBook(Rapfi):
    def analyze(self, moves: list[int], ms: int) -> tuple[int, str | None]:
        """(Rapfi 가 고른 수, 마지막 Eval — 둘 차례 기준)"""
        self.send(f"INFO timeout_turn {ms}")
        self.wait = ms / 1000 + 60
        self.new_game()
        mine = len(moves) % 2
        rows = [f"{m % N},{m // N},{1 if i % 2 == mine else 2}" for i, m in enumerate(moves)]
        self.send("\n".join(["BOARD", *rows, "DONE"]))
        last = [None]

        def accept(line: str):
            m = EVAL_RE.search(line)
            if m:
                last[0] = m[1]
            return MOVE_RE.match(line)
        x, y = map(int, self.read(accept).groups())
        self.settle()
        return y * N + x, last[0]


_rapfi: RapfiBook | None = None


def init_worker(exe: str, threads: int) -> None:
    global _rapfi
    _rapfi = RapfiBook(Path(exe), 1000, strength=100, threads=threads)


def work(task: tuple[str, list[int], int]) -> tuple[str, list[int], int, str | None, float]:
    key, moves, ms = task
    t0 = time.perf_counter()
    move, ev = _rapfi.analyze(moves, ms)
    return key, moves, move, ev, time.perf_counter() - t0


def play_all(moves: list[int]) -> Game | None:
    """수순을 둔 판 (도중에 끝나거나 둘 수 없는 수가 있으면 None)"""
    g = Game()
    for m in moves:
        if g.board[m] != 0 or g.winner is not None or (g.to_move == BLACK and g.is_forbidden(m)):
            return None
        g.play(m)
    return g if g.winner is None else None


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--side", default="black", choices=["black", "white"], help="누구의 북인지 (우리 쪽)")
    p.add_argument("--model", required=True, help="상대 후보를 고를 정책 모델 (export 폴더)")
    p.add_argument("--out", required=True, help="북 파일 (json). 옆에 <out>.cache.jsonl 이 생긴다")
    p.add_argument("--moves", type=int, default=8, help="우리 쪽 몇 번째 돌까지 북에 넣을지 (흑은 천원 = 1번째)")
    p.add_argument("--our-ms", type=int, default=15000, help="우리 차례 국면의 Rapfi 생각 시간 (ms)")
    p.add_argument("--opp-ms", type=int, default=3000, help="상대 차례 국면의 Rapfi 생각 시간 (ms)")
    p.add_argument("--opp-top", type=int, default=3, help="상대 차례에 Rapfi 수와 함께 펼칠 모델 상위 수 개수")
    p.add_argument("--opp-min-p", type=float, default=0.03, help="모델 후보의 최소 확률 (이보다 낮으면 펼치지 않음)")
    p.add_argument("--early-stones", type=int, default=0, help="돌이 이 수 이하인 상대 차례 국면은 --opp-top-early 로 더 넓게 펼친다")
    p.add_argument("--opp-top-early", type=int, default=8, help="초반 (--early-stones) 상대 차례의 모델 후보 개수")
    p.add_argument("--stop-at-mate", action="store_true", help="Rapfi 가 우리 필승 (Eval +M) 을 보면 우리 VCF 와 상관없이 더 펼치지 않는다")
    p.add_argument("--vcf-nodes", type=int, default=200_000, help="필승 국면에서 우리 VCF 로 확인할 때의 노드 제한")
    p.add_argument("--add-games", nargs="*", default=[],
                   help="arena_rapfi 기보 (jsonl). AI 가 --side 색인 판에서 상대가 실제로 둔 수를 가지로 더한다 (북 구멍 메우기)")
    p.add_argument("--first-alternatives", nargs="*", default=[], metavar="DX,DY",
                   help="백 북: 천원 다음 백 첫 수로 Rapfi 수 외에 이 수들의 트리도 펼친다 (천원 기준 칸 차이, 예: -1,-1 = 대각선). "
                        "북의 첫 수 항목에 대안 (alts) 으로 남고, 엔진은 Rapfi 수와 대안 중 하나를 무작위로 고른다. 캐시에 남으므로 다음 실행에서는 다시 안 줘도 된다")
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--rapfi-threads", type=int, default=1)
    p.add_argument("--rapfi", default=None, help="Rapfi 실행 파일 (기본: scratch/rapfi-engine 의 이 OS 용)")
    # argparse 는 "-2,-2" 같은 값을 옵션으로 읽는다 → 앞에 공백을 붙여 값으로 넘긴다 (int() 는 공백을 무시)
    argv = [" " + t if t.startswith("-") and "," in t and t.replace("-", "").replace(",", "").isdigit() else t
            for t in sys.argv[1:]]
    a = p.parse_args(argv)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache_path = out.with_name(out.name + ".cache.jsonl")
    cache: dict[str, dict] = {}
    if cache_path.exists():
        # 강제로 끊기면 마지막 줄이 반쯤 써져 있을 수 있다 → 읽을 수 없는 줄은 버리고, 파일 끝을 줄바꿈으로 맞춘 뒤 이어 쓴다
        text = cache_path.read_text(encoding="utf-8")
        broken = 0
        for line in text.splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                broken += 1
                continue
            cache[r["key"]] = r
        if text and not text.endswith("\n"):
            with cache_path.open("a", encoding="utf-8") as f:
                f.write("\n")
        if broken:
            print(f"캐시에서 읽을 수 없는 줄 {broken}개를 버림 (중단된 실행의 마지막 줄)")
    exe = Path(a.rapfi) if a.rapfi else RAPFI_DIR / RAPFI_EXE.get(sys.platform, RAPFI_EXE["linux"])
    config = {k: v for k, v in vars(a).items() if k not in ("out", "workers", "rapfi")}
    ours = BLACK if a.side == "black" else WHITE
    our_parity = 0 if ours == BLACK else 1  # 우리 차례 국면의 돌 수 % 2 (흑 차례 = 짝수)
    # 우리 차례 국면의 돌 수 상한: 그 국면에서 우리가 moves 번째 돌을 둔다 (흑: 2n-2, 백: 2n-1)
    max_stones = 2 * a.moves - 2 if ours == BLACK else 2 * a.moves - 1
    us, them = ("흑", "백") if ours == BLACK else ("백", "흑")
    print(f"{us} 북: {us} {a.moves}번째 돌까지 (국면 돌 {max_stones}개까지), {us} {a.our_ms} ms / {them} {a.opp_ms} ms, "
          f"{them} 후보 Rapfi + 모델 상위 {a.opp_top} (p >= {a.opp_min_p}"
          + (f", 돌 {a.early_stones}개까지는 {a.opp_top_early}" if a.early_stones else "")
          + f"), Rapfi {a.workers}개 × 스레드 {a.rapfi_threads}, 캐시 {len(cache)}국면")

    ai = AI(Path(a.model))

    # 기보에서 상대가 실제로 둔 수: 상대 차례 국면 키 → 그 수를 둔 수순들
    extra: dict[str, list[list[int]]] = {}
    for path in a.add_games:
        for line in Path(path).read_text(encoding="utf-8").splitlines()[1:]:
            r = json.loads(line)
            if "moves" not in r or bool(r.get("ai_black")) != (ours == BLACK):
                continue
            mv = r["moves"]
            for s in range(1 - our_parity, min(len(mv) - 1, max_stones), 2):  # 상대 차례 국면 (돌 s개)
                if s >= 1 and play_all(mv[:s + 1]) is not None:
                    extra.setdefault(canonical(mv[:s])[0], []).append(mv[:s + 1])
    if a.add_games:
        print(f"기보 {len(a.add_games)}개에서 {them} 차례 국면 {len(extra)}개의 실제 응수를 가지로 더함")

    root_key, root_t = canonical([CENTER])
    if a.first_alternatives:
        if ours != WHITE:
            sys.exit("--first-alternatives 는 백 북 (--side white) 에서만 씁니다")
        alts = []
        for tok in a.first_alternatives:
            dx, dy = map(int, tok.split(","))
            m = (7 + dy) * N + 7 + dx
            if play_all([CENTER, m]) is None or m == CENTER:
                sys.exit(f"--first-alternatives 의 {tok} 는 둘 수 없는 자리입니다")
            alts.append(transform(m, root_t))
        alts_pending = alts  # 첫 층 (천원 국면) 의 Rapfi 결과가 캐시에 생긴 뒤 붙인다
    else:
        alts_pending = None

    def write_book() -> None:
        pos = {k: {"move": r["move"], "eval": r["eval"], "to_move": "black" if r["stones"] % 2 == 0 else "white",
                   "stones": r["stones"], **({"alts": r["alts"]} if r.get("alts") else {})}
               for k, r in cache.items() if r["stones"] <= max_stones}
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(json.dumps({"config": {"side": a.side, **config}, "positions": pos}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(out)

    pool = mp.get_context("spawn").Pool(a.workers, initializer=init_worker, initargs=(str(exe), a.rapfi_threads))
    level = {canonical([CENTER])[0]: [CENTER]}  # 키 → 대표 수순
    t_start = time.time()
    try:
        with cache_path.open("a", encoding="utf-8") as cf:
            for stones in range(1, max_stones + 1):
                mine = stones % 2 == our_parity
                todo = [(k, mv, a.our_ms if mine else a.opp_ms) for k, mv in level.items() if k not in cache]
                print(f"[돌 {stones}개, {us if mine else them} 차례] 국면 {len(level)}개 (새로 볼 것 {len(todo)}개)", flush=True)
                t0, spent = time.time(), 0.0
                for i, (key, mv, move, ev, sec) in enumerate(pool.imap_unordered(work, todo), 1):
                    _, t = canonical(mv)
                    r = {"key": key, "stones": stones, "moves": mv, "move": transform(move, t), "eval": ev,
                         "sec": round(sec, 2)}
                    cache[key] = r
                    cf.write(json.dumps(r) + "\n")
                    cf.flush()
                    spent += sec
                    if i % 50 == 0 or i == len(todo):
                        left = (time.time() - t0) / i * (len(todo) - i)
                        print(f"  {i}/{len(todo)}  (이 층 남은 시간 약 {left / 60:.0f}분)", flush=True)
                if stones == 1 and alts_pending is not None:
                    # 대안 수를 천원 국면 항목에 붙여 캐시에 다시 쓴다 (나중 줄이 이기므로 다음 실행에도 남음)
                    r = cache[root_key]
                    r["alts"] = sorted((set(r.get("alts", [])) | set(alts_pending)) - {r["move"]})
                    cf.write(json.dumps(r) + "\n")
                    cf.flush()
                    print(f"  백 첫 수 대안 {len(r['alts'])}개 (Rapfi 수 외)")
                write_book()
                if stones == max_stones:
                    break
                nxt: dict[str, list[int]] = {}
                stopped = 0
                for key, mv in level.items():
                    r = cache[key]
                    _, t = canonical(mv)
                    rapfi_move = inverse(r["move"], t)
                    if mine:
                        if (r["eval"] or "").startswith("+M") and (
                                a.stop_at_mate or rules.find_vcf(play_all(mv).board, ours, max_depth=20, max_nodes=a.vcf_nodes)):
                            stopped += 1
                            continue
                        children = [rapfi_move] + [inverse(m, t) for m in r.get("alts", [])]
                    else:
                        # 모델 후보는 대칭으로 같은 판이 되는 수를 건너뛰며 서로 다른 판 opp_top 개까지 (Rapfi 수는 따로)
                        g = play_all(mv)
                        ranked, prob = ai.legal_by_model(g)
                        children, seen = [rapfi_move], set()
                        top = a.opp_top_early if stones <= a.early_stones else a.opp_top
                        for m in ranked:
                            if len(seen) >= top or prob[m] < a.opp_min_p:
                                break
                            k = canonical(mv + [m])[0]
                            if k not in seen:
                                seen.add(k)
                                children.append(m)
                    for m in dict.fromkeys(children):
                        child = mv + [m]
                        if play_all(child) is None:
                            continue
                        nxt.setdefault(canonical(child)[0], child)
                    if not mine:
                        for child in extra.get(key, []):  # 대표 수순과 방향이 달라도 키가 표준형이라 그대로 넣으면 된다
                            nxt.setdefault(canonical(child)[0], child)
                if stopped:
                    print(f"  {us} 필승 (우리 VCF 로도 이김) 이라 더 펼치지 않은 국면 {stopped}개")
                level = nxt
                if not level:
                    break
    finally:
        pool.terminate()
    write_book()
    n_ours = sum(1 for r in cache.values() if r["stones"] <= max_stones and r["stones"] % 2 == our_parity)
    print(f"끝: 북 {out} ({us} 차례 {n_ours}국면, 전체 {sum(1 for r in cache.values() if r['stones'] <= max_stones)}국면), "
          f"{(time.time() - t_start) / 60:.0f}분")


if __name__ == "__main__":
    main()
