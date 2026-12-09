"""자가대국 → Rapfi 라벨 → 학습 → 맞대결 검증을 반복한다.

한 바퀴 (run 폴더 / iterNNN)
  1. gen    selfplay.py   지금 최고 모델로 자가대국 + Rapfi 대국 (탐색 방문 분포 / 승률을 같이 남김)   → games.jsonl
  2. label  label.py      그 국면마다 Rapfi 평가값 / 상위 수                                          → labeled.jsonl
  3. data   loopdata.py   학습용 npz                                                                 → data.npz
  4. train  train_loop.py 최고 모델에서 이어서 학습 (최근 --window 바퀴의 npz + --anchor)             → cand/
  5. gate   arena.py      새 모델 (A) 대 최고 모델 (B), 균형 오프닝. 점수율이 --gate-score 이상이면 최고 모델을 바꾼다 → gate.jsonl

- 상태는 run 폴더의 state.json (최고 모델, 다음 바퀴 번호, 바퀴별 기록). 다시 실행하면 이어서 한다.
- 단계가 끝나면 iterNNN/<단계>.done 을 남긴다. 도중에 끊기면 그 단계부터 다시 한다
  (gen 이 끊기면 그때까지의 기보는 games_prev*.jsonl 로 남겨 같이 쓰고, label 은 붙인 데까지 이어서 한다).
- 검증에서 진 모델은 버리고 (cand 폴더는 남는다), 다음 바퀴는 다시 최고 모델에서 더 많은 데이터로 학습한다.
- --seed-games: 이미 있는 기보 (Rapfi 와의 대결 기보 등) 를 이번 실행의 첫 바퀴에 같이 라벨링해서 학습 데이터에 넣는다.
- 멈추기: run 폴더에 STOP 이라는 파일을 만들면 지금 단계가 끝난 뒤 멈춘다.
- 맥에서는 새 모델마다 Core ML 변환본 (약 150 MB) 이 캐시에 쌓인다. 검증에서 진 모델과 밀려난 최고 모델의 것은 지운다.

사용 (train 폴더에서)
    uv run python loop.py --run ../scratch/loop/run1 --init ../scratch/big_model/bigep6_15 --iters 4
    uv run python loop.py --run ../scratch/loop/run1 --iters 4          # 이어서 4바퀴 더
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="이 루프의 폴더 (state.json, iterNNN/)")
    p.add_argument("--init", default=None, help="처음 시작할 모델의 export 폴더 (state.json 이 있으면 무시)")
    p.add_argument("--iters", type=int, default=1, help="이번 실행에서 돌 바퀴 수")
    p.add_argument("--workers", type=int, default=4, help="동시에 두는 판 수 (gen / gate). 맥 Neural Engine 은 4 에서 포화")
    # 1. gen
    p.add_argument("--gen-minutes", type=float, default=60.0)
    p.add_argument("--rapfi-ratio", type=float, default=0.3, help="AI 대 Rapfi 대국의 비율 (판 수 기준)")
    p.add_argument("--rapfi-nodes", type=int, default=200_000, help="대국 상대 Rapfi 의 수당 노드")
    p.add_argument("--sims-full", type=int, default=1200)
    p.add_argument("--sims-fast", type=int, default=200)
    p.add_argument("--full-prob", type=float, default=0.25)
    p.add_argument("--vct-depth", type=int, default=4)
    # 2. label
    p.add_argument("--label-nodes", type=int, default=100_000, help="라벨용 Rapfi 의 국면당 노드")
    p.add_argument("--nbest", type=int, default=3)
    p.add_argument("--label-workers", type=int, default=os.cpu_count() or 8)
    p.add_argument("--seed-games", nargs="*", default=[],
                   help="이번 실행의 첫 바퀴에 같이 라벨링해서 넣을 기존 기보 jsonl (arena.py / arena_rapfi.py / selfplay.py 출력)")
    # 4. train
    p.add_argument("--window", type=int, default=8, help="최근 몇 바퀴의 데이터로 학습할지")
    default_anchor = ROOT / "dataset" / "rapfi_s100_o16_bg_v1.npz"
    p.add_argument("--anchor", nargs="*", default=[str(default_anchor)] if default_anchor.exists() else [],
                   help="같이 섞을 예전 형식 npz (없애려면 --anchor 만 준다)")
    p.add_argument("--anchor-frac", type=float, default=0.3)
    p.add_argument("--reuse", type=float, default=4.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--train-steps", type=int, default=None, help="학습 step 수를 직접 준다 (빠른 확인용)")
    p.add_argument("--train-args", default="", help="train_loop.py 에 그대로 넘길 추가 인자 (예: \"--v-r 0.7 --v-z 0.2 --v-q 0.1\")")
    # 5. gate
    p.add_argument("--gate-openings-from", default=str(HERE / "openings" / "balanced6_100.jsonl"))
    p.add_argument("--gate-openings", type=int, default=100, help="그 파일의 앞에서 몇 개를 쓸지 (판 수 = × 2)")
    p.add_argument("--gate-sims", type=int, default=800)
    p.add_argument("--gate-score", type=float, default=0.5, help="새 모델의 점수율 (무 = 0.5) 이 이 값 이상이면 최고 모델로")
    p.add_argument("--no-gate", action="store_true", help="검증 없이 항상 새 모델을 최고 모델로")
    return p.parse_args()


def run_stage(name: str, it_dir: Path, cmd: list[str]) -> float:
    """단계 하나를 따로 프로세스로 돌린다 (출력은 화면과 iterNNN/<단계>.log 에). 반환: 걸린 시간 (분)"""
    done = it_dir / f"{name}.done"
    if done.exists():
        print(f"[{name}] 이미 끝남 → 건너뜀", flush=True)
        return float(done.read_text() or 0)
    print(f"\n[{name}] {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with (it_dir / f"{name}.log").open("a", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, "-u", *cmd], cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            sys.stdout.write("  " + line)
            sys.stdout.flush()
            log.write(line)
        if proc.wait() != 0:
            sys.exit(f"[{name}] 실패 (exit {proc.returncode}). 로그: {it_dir / (name + '.log')}")
    minutes = (time.time() - t0) / 60
    done.write_text(f"{minutes:.2f}")
    return minutes


def drop_coreml_cache(model_dir: Path) -> None:
    """그 모델의 Core ML 변환본을 캐시에서 지운다 (coreml_backend.CoreMLModel 의 캐시 폴더 이름 규칙)"""
    weights = model_dir / "model_weights.pt"
    if sys.platform != "darwin" or not weights.exists():
        return
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()[:16]
    root = Path(os.environ.get("OMOK_COREML_CACHE", Path.home() / "Library" / "Caches" / "omok-ai" / "coreml"))
    for d in root.glob(f"{digest}-ct*"):
        shutil.rmtree(d, ignore_errors=True)


def gate_result(path: Path) -> dict:
    n = {"A": 0, "B": 0, "draw": 0}
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        r = json.loads(line)
        if "winner_side" in r:
            n[r["winner_side"]] += 1
    games = sum(n.values())
    return {"win": n["A"], "loss": n["B"], "draw": n["draw"], "games": games,
            "score": (n["A"] + 0.5 * n["draw"]) / games if games else 0.0}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    run = Path(args.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    state_path = run / "state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if args.init and Path(args.init).resolve() != Path(state["init"]):
            print(f"주의: state.json 이 있어서 --init 은 무시합니다 (처음 모델 {state['init']})")
    else:
        if not args.init:
            sys.exit("처음 실행에는 --init (시작 모델) 이 필요합니다")
        init = Path(args.init).resolve()
        if not (init / "model_weights.pt").exists():
            sys.exit(f"모델이 없습니다: {init}")
        state = {"init": str(init), "best": str(init), "iter": 1, "history": []}
    save = lambda: state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    save()
    stop = run / "STOP"
    seed = list(args.seed_games)
    for f in seed:
        if not Path(f).exists():
            sys.exit(f"--seed-games 파일이 없습니다: {f}")

    for _ in range(args.iters):
        i = state["iter"]
        it = run / f"iter{i:03d}"
        it.mkdir(exist_ok=True)
        best = Path(state["best"])
        print(f"\n===== {i}바퀴 (최고 모델: {best.name if best.parent != it.parent else best}) =====", flush=True)
        took = {}

        # 1. gen. 끊겼던 기보는 games_prevN.jsonl 로 남겨 같이 쓴다
        games = it / "games.jsonl"
        if games.exists() and not (it / "gen.done").exists():
            games.rename(it / f"games_prev{len(list(it.glob('games_prev*.jsonl')))}.jsonl")
        took["gen"] = run_stage("gen", it, [
            "selfplay.py", "--model", str(best), "--out", str(games), "--minutes", str(args.gen_minutes),
            "--workers", str(args.workers), "--rapfi-ratio", str(args.rapfi_ratio), "--rapfi-nodes", str(args.rapfi_nodes),
            "--sims-full", str(args.sims_full), "--sims-fast", str(args.sims_fast), "--full-prob", str(args.full_prob),
            "--vct-depth", str(args.vct_depth)])
        if stop.exists():
            break
        # 2. label
        # 기보 목록은 처음 정한 것을 남겨 둔다 (label 이 끊겼다 이어질 때 판의 순서가 같아야 한다)
        listed = it / "label_sources.json"
        if listed.exists():
            sources = json.loads(listed.read_text(encoding="utf-8"))
        else:
            sources = sorted(str(f) for f in it.glob("games*.jsonl")) + [str(Path(f).resolve()) for f in seed]
            listed.write_text(json.dumps(sources, indent=2), encoding="utf-8")
        seed = []  # 첫 바퀴에만
        took["label"] = run_stage("label", it, [
            "label.py", *sources, "--out", str(it / "labeled.jsonl"), "--workers", str(args.label_workers),
            "--nodes", str(args.label_nodes), "--nbest", str(args.nbest)])
        # 3. data
        took["data"] = run_stage("data", it, ["loopdata.py", str(it / "labeled.jsonl"), "--out", str(it / "data.npz")])
        if stop.exists():
            break
        # 4. train: 최근 window 바퀴의 npz (오래된 것부터, 마지막이 이번 바퀴)
        window = [str(run / f"iter{j:03d}" / "data.npz") for j in range(max(1, i - args.window + 1), i + 1)
                  if (run / f"iter{j:03d}" / "data.npz").exists()]
        cand = it / "cand"
        cmd = ["train_loop.py", "--init", str(best), "--data", *window, "--out", str(cand), "--reuse", str(args.reuse),
               "--lr", str(args.lr), "--anchor-frac", str(args.anchor_frac)]
        cmd += ["--anchor", *args.anchor] if args.anchor else []
        cmd += ["--steps", str(args.train_steps)] if args.train_steps else []
        cmd += args.train_args.split()
        took["train"] = run_stage("train", it, cmd)
        if stop.exists():
            break
        # 5. gate
        entry = {"iter": i, "from": str(best), "cand": str(cand), "minutes": took}
        metrics = cand / "train_metrics.json"
        if metrics.exists():
            entry["train"] = json.loads(metrics.read_text(encoding="utf-8"))
        if args.no_gate:
            promoted = True
        else:
            lines = Path(args.gate_openings_from).read_text(encoding="utf-8").splitlines()
            (it / "gate_openings.jsonl").write_text("\n".join(lines[:1 + args.gate_openings]) + "\n", encoding="utf-8")
            took["gate"] = run_stage("gate", it, [
                "arena.py", "--model", str(cand), "--model-b", str(best), "--b-mcts", "--sims", str(args.gate_sims),
                "--vct-depth", str(args.vct_depth), "--openings-from", str(it / "gate_openings.jsonl"),
                "--workers", str(args.workers), "--out", str(it / "gate.jsonl")])
            entry["gate"] = g = gate_result(it / "gate.jsonl")
            promoted = g["score"] >= args.gate_score
            print(f"\n[gate] 새 모델 {g['win']}승 {g['loss']}패 {g['draw']}무 (점수율 {g['score'] * 100:.1f}%, 기준 "
                  f"{args.gate_score * 100:g}%) → {'최고 모델로 바꿈' if promoted else '버림'}", flush=True)
        entry["promoted"] = promoted
        if promoted:
            if run in best.parents:  # 밀려난 최고 모델이 이 루프가 만든 것이면 변환본을 지운다 (처음 모델 것은 둔다)
                drop_coreml_cache(best)
            state["best"] = str(cand)
        else:
            drop_coreml_cache(cand)
        state["history"].append(entry)
        state["iter"] = i + 1
        save()
        print("\n바퀴  승격  검증 (승-패-무, 점수율)   v_r 전→후     rapfi1 전→후   시간(분) gen/label/train/gate")
        for h in state["history"]:
            g, t, m = h.get("gate"), h.get("train"), h["minutes"]
            print(f"{h['iter']:>3}   {'O' if h['promoted'] else 'X'}    "
                  + (f"{g['win']:>3}-{g['loss']}-{g['draw']} ({g['score'] * 100:.1f}%)".ljust(26) if g else "(검증 없음)".ljust(22))
                  + (f"{t['before']['v_r']:.3f}→{t['after']['v_r']:.3f}   {t['before']['rapfi1']:.3f}→{t['after']['rapfi1']:.3f}   " if t else " " * 30)
                  + "/".join(f"{m.get(k, 0):.0f}" for k in ("gen", "label", "train", "gate")), flush=True)
        if stop.exists():
            break
    if stop.exists():
        print(f"\nSTOP 파일이 있어 멈춥니다 ({stop}). 이어서 하려면 그 파일을 지우고 다시 실행하세요.")
    print(f"\n최고 모델: {state['best']}")


if __name__ == "__main__":
    main()
