"""수당 시간 측정: 실제 대국 국면에서 AI.choose (탐색 1,600회 등) 를 부르고 시간을 나눈다.

- 수당 시간 (전체 / 탐색 횟수를 다 쓴 국면만)
- 그중 신경망 평가 (RustSearch.evaluate: 인코딩 + forward + GPU→CPU 복사), Rust 트리 (규칙 / VCF / VCT 포함), 탐색 밖 (루트 VCF / VCT 등)
- 평가 묶음 크기 분포, 저정밀 출력에 inf/nan 이 나와 fp32 로 다시 계산한 판 수

정밀도 / 장치 / 트리 구현은 환경 변수로 고른다: OMOK_DTYPE (fp32 / fp16 / bf16), OMOK_DEVICE (cuda / mps / cpu), OMOK_SEARCH (rust / python),
OMOK_BACKEND (auto / coreml / torch. 맥의 기본은 Core ML, coreml_backend.py)
사용 (train 폴더에서)
    uv run python bench_search.py --model <가중치 폴더> --games <대국 기보 jsonl> --vct-depth 4
    OMOK_DTYPE=fp32 uv run python bench_search.py ...       # (PowerShell: $env:OMOK_DTYPE = "fp32")
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import search
from engine import AI, Game

N = 15


def ai_positions(path: Path, n: int, seed: int) -> list[list[int]]:
    """기보 (arena_rapfi.py 출력) 에서 AI 차례 국면 (오프닝 뒤) 의 수순 n 개"""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        r = json.loads(line)
        if "moves" not in r or "error" in r:
            continue
        mv = r["moves"]
        for i in range(r.get("opening_plies", 4), len(mv) - 1):
            if (i % 2 == 0) == r["ai_black"]:
                out.append(mv[:i])
    random.Random(seed).shuffle(out)
    return out[:n]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--games", required=True)
    ap.add_argument("--positions", type=int, default=60)
    ap.add_argument("--sims", type=int, default=1600)
    ap.add_argument("--level", default="high")
    ap.add_argument("--vct-depth", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="국면별 결과 jsonl")
    a = ap.parse_args()

    ai = AI(Path(a.model))
    ai.temperature, ai.think_time, ai.max_sims = 0.0, 600.0, a.sims
    ai.set_level(a.level)
    ai.vct_depth = a.vct_depth
    s = ai.search
    ev_time, batches = [0.0], Counter()
    if isinstance(s, search.RustSearch):
        orig = s.evaluate

        def evaluate(boards, sides):
            t = time.perf_counter()
            try:
                return orig(boards, sides)
            finally:
                ev_time[0] += time.perf_counter() - t
                batches[len(sides)] += 1
        s.evaluate = evaluate

    pos = ai_positions(Path(a.games), a.positions, a.seed)
    for mv in pos[:3]:  # 워밍업 (첫 호출의 커널 준비 등)
        g = Game()
        for m in mv:
            g.play(m)
        ai.choose(g)
    ev_time[0] = 0.0
    batches.clear()
    rows = []
    for mv in pos:
        g = Game()
        for m in mv:
            g.play(m)
        e0 = ev_time[0]
        t = time.perf_counter()
        m = ai.choose(g)
        dt = time.perf_counter() - t
        r = ai.last_result
        tm = getattr(s, "timings", {}) if r else {}
        rows.append({"moves": mv, "move": m, "sec": dt, "sims": r.sims if r else 0, "search_sec": r.seconds if r else 0.0,
                     "eval_sec": ev_time[0] - e0, "rust_sec": tm.get("select", 0.0) + tm.get("feed", 0.0) if r else 0.0,
                     "winrate": r.winrate if r else None, "reason": ai.last_reason})
    print(f"모델 {ai.name}, {ai.backend}, {type(s).__name__}, 난이도 {a.level}, VCT 깊이 {a.vct_depth}, "
          f"탐색 {a.sims}회")
    for title, rs in [("전체", rows), (f"탐색 {a.sims}회를 다 쓴 국면", [r for r in rows if r["sims"] >= a.sims])]:
        if not rs:
            continue
        n = len(rs)
        tot = sum(r["sec"] for r in rs) / n
        srch = sum(r["search_sec"] for r in rs) / n
        ev = sum(r["eval_sec"] for r in rs) / n
        ru = sum(r["rust_sec"] for r in rs) / n
        print(f"[{title}] 국면 {n}개: 수당 {tot * 1000:.0f} ms (탐색 {srch * 1000:.0f}, 그중 신경망 평가 {ev * 1000:.0f} / "
              f"Rust 트리 {ru * 1000:.0f} / 나머지 {(srch - ev - ru) * 1000:.0f}; 탐색 밖 {(tot - srch) * 1000:.0f}), "
              f"탐색 {sum(r['sims'] for r in rs) / n:.0f}회/수")
    nb = sum(batches.values())
    if nb:
        print(f"평가 묶음 {nb / len(rows):.0f}회/수, 평균 크기 {sum(k * v for k, v in batches.items()) / nb:.2f}, "
              f"한 번에 {ev_time[0] / nb * 1000:.2f} ms")
    print(f"fp32 로 다시 계산한 판 (inf/nan): {getattr(ai.model, 'nonfinite_rows', 0)}"
          + (f", Core ML 출력을 torch 로 다시 계산한 묶음: {s.coreml_fallbacks}" if getattr(s, "coreml", None) else ""))
    if a.out:
        Path(a.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
