"""루프 데이터 (loopdata.py 의 npz) 로 모델을 이어서 학습한다 (loop.py 의 4단계).

train_resnet.py 와 다른 점
- 처음부터가 아니라 --init 모델에서 시작해 조금만 더 학습한다 (학습률 낮게, warmup 뒤 cosine 으로 0 까지).
- 정답이 "둔 수 / 승패" 가 아니라 여러 재료를 섞은 것이다 (loopdata.LoopData.policy / value).
    정책 = AI 탐색 방문 분포 : Rapfi 상위 수 = --p-mcts : --p-rapfi  (둘 중 있는 것만. 둘 다 없는 국면은 정책 loss 에서 뺀다)
    가치 = 실제 결과 : AI 탐색 승률 : Rapfi 승률 = --v-z : --v-q : --v-r  (있는 것만의 가중 평균)
- 데이터: --data 의 npz 들 (최근 몇 바퀴 = 창) 에서 고르게 뽑는다. --anchor (예전 형식 npz) 를 주면 묶음의 --anchor-frac 만큼은
  거기서 뽑는다 (루프 데이터가 적을 때 예전에 배운 것을 잊지 않게).
- 학습량: step 수 = --reuse × (마지막 npz 의 국면 수) / (묶음 중 루프 데이터 몫). 새 국면 하나가 창에 머무는 동안
  평균 --reuse 번쯤 쓰이는 셈이다. --steps 를 주면 그 값.
- 검증: 마지막 npz 의 판 중 --val-ratio 를 떼어 학습에 쓰지 않고, 학습 전 / 후 수치를 같이 찍는다.
    ploss 정책 CE (섞은 정답) / rapfi1 모델 1순위 = Rapfi 1순위 비율 / vloss 가치 BCE (섞은 정답)
    v_r 모델 승률과 Rapfi 승률의 차이 (절댓값 평균) / v_acc 실제 결과 (승패) 를 맞춘 비율

사용 (train 폴더에서)
    uv run python train_loop.py --init ../scratch/big_model/bigep6_15 --data ../scratch/loop/data.npz --out ../scratch/loop/cand
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data as D
import loopdata as L
from model import encode, export, pick_device
from model_resnet import load_exported


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True, help="시작 모델의 export 폴더")
    p.add_argument("--data", nargs="+", required=True, help="루프 npz (오래된 것부터, 마지막이 이번 바퀴)")
    p.add_argument("--out", required=True, help="학습한 모델을 내보낼 폴더")
    p.add_argument("--anchor", nargs="*", default=[], help="예전 형식 npz (같이 섞을 데이터)")
    p.add_argument("--anchor-frac", type=float, default=0.3, help="묶음 중 --anchor 에서 뽑는 비율")
    p.add_argument("--anchor-limit", type=int, default=400_000, help="--anchor 파일마다 읽을 국면 수 상한")
    p.add_argument("--reuse", type=float, default=4.0, help="새 국면 하나가 평균 몇 번 쓰이게 할지 (step 수를 정한다)")
    p.add_argument("--steps", type=int, default=None, help="step 수를 직접 준다 (--reuse 무시)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4, help="최고 학습률")
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--value-weight", type=float, default=1.0, help="가치 loss 가중치")
    p.add_argument("--p-mcts", type=float, default=0.5)
    p.add_argument("--p-rapfi", type=float, default=0.5)
    p.add_argument("--v-z", type=float, default=0.3)
    p.add_argument("--v-q", type=float, default=0.2)
    p.add_argument("--v-r", type=float, default=0.5)
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=2024)
    return p.parse_args()


@torch.no_grad()
def evaluate(model, ds: L.LoopData, idx: torch.Tensor, args: argparse.Namespace, bs: int = 512) -> dict:
    model.eval()
    sums = {k: 0.0 for k in ("ploss", "p_n", "rapfi1", "rapfi_n", "vloss", "v_n", "v_r", "r_n", "v_acc", "z_n")}
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        boards = ds.boards[b]
        logits, value = model(encode(model.config, boards, ds.black[b]))
        logits = logits.float().masked_fill(boards.flatten(1) != 0, -1e9)
        y, hp = ds.policy(b, args.p_mcts, args.p_rapfi)
        sums["ploss"] += (F.cross_entropy(logits, y, reduction="none") * hp).sum().item()
        sums["p_n"] += hp.sum().item()
        pr, hr = ds._dense(ds.r_ptr, ds.r_pos, ds.r_w, b)
        sums["rapfi1"] += ((logits.argmax(1) == pr.argmax(1)) & hr).sum().item()
        sums["rapfi_n"] += hr.sum().item()
        vt, hv = ds.value(b, args.v_z, args.v_q, args.v_r)
        sums["vloss"] += (F.binary_cross_entropy_with_logits(value.float(), vt, reduction="none") * hv).sum().item()
        sums["v_n"] += hv.sum().item()
        pred, r, z = value.float().sigmoid(), ds.r[b], ds.z[b]
        ok = torch.isfinite(r)
        sums["v_r"] += (pred - r)[ok].abs().sum().item()
        sums["r_n"] += ok.sum().item()
        decided = torch.isfinite(z) & (z != 0.5)
        sums["v_acc"] += ((pred > 0.5) == (z > 0.5))[decided].sum().item()
        sums["z_n"] += decided.sum().item()
    div = lambda a, b: sums[a] / max(sums[b], 1)
    return {"ploss": div("ploss", "p_n"), "rapfi1": div("rapfi1", "rapfi_n"), "vloss": div("vloss", "v_n"),
            "v_r": div("v_r", "r_n"), "v_acc": div("v_acc", "z_n")}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    torch.manual_seed(args.seed)
    dev = pick_device()
    amp = dev.type == "cuda"
    t0 = time.time()
    model = load_exported(args.init, dev)
    ds = L.load(args.data, dev)
    with np.load(args.data[-1], allow_pickle=False) as d:
        n_new = len(d["boards"])
    # 검증 몫: 이번 바퀴 (마지막 npz) 의 판 중 일부. 판 단위로 떼어 같은 판의 국면이 양쪽에 나뉘지 않게 한다
    new = torch.arange(len(ds) - n_new, len(ds), device=dev)
    games = torch.unique(ds.game[new])
    rng = np.random.default_rng(args.seed)
    val_games = torch.from_numpy(rng.permutation(games.cpu().numpy())[:max(1, int(len(games) * args.val_ratio))]).to(dev)
    is_val = torch.isin(ds.game, val_games)
    train_idx, val_idx = torch.nonzero(~is_val).flatten(), torch.nonzero(is_val).flatten()
    anchors = [L.load_old(a, dev, args.anchor_limit, args.seed) for a in args.anchor]
    n_anchor = round(args.batch_size * args.anchor_frac) if anchors else 0
    n_loop = args.batch_size - n_anchor
    steps = args.steps or max(1, round(args.reuse * (n_new - len(val_idx)) / n_loop))
    warmup = min(args.warmup_steps, max(1, steps // 10))
    print(f"init={Path(args.init).name}  device={dev}  루프 국면 {len(ds):,} (이번 바퀴 {n_new:,}, 검증 {len(val_idx):,})  "
          f"anchor {sum(len(a) for a in anchors):,}  묶음 {n_loop}+{n_anchor}  steps {steps:,}  lr {args.lr:g}  "
          f"load {time.time() - t0:.1f}s", flush=True)

    before = evaluate(model, ds, val_idx, args)
    print("학습 전: " + "  ".join(f"{k} {v:.4f}" for k, v in before.items()), flush=True)

    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    config = model.config
    run_p = run_v = 0.0
    t_train = time.time()
    for step in range(steps):
        model.train()
        lr = args.lr * ((step + 1) / warmup if step < warmup else
                        0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        for g in opt.param_groups:
            g["lr"] = lr
        parts = [(ds, train_idx[torch.randint(len(train_idx), (n_loop,), device=dev)])]
        for a in anchors:
            parts.append((a, torch.randint(len(a), (n_anchor // len(anchors),), device=dev)))
        boards = torch.cat([s.boards[i] for s, i in parts]).float()
        black = torch.cat([s.black[i] for s, i in parts])
        y, hp = (torch.cat(t) for t in zip(*(s.policy(i, args.p_mcts, args.p_rapfi) for s, i in parts)))
        vt, hv = (torch.cat(t) for t in zip(*(s.value(i, args.v_z, args.v_q, args.v_r) for s, i in parts)))
        boards, y = D.augment(boards, y)
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            logits, value = model(encode(config, boards, black))
        ploss = (F.cross_entropy(logits.float(), y, reduction="none") * hp).sum() / hp.sum().clamp(min=1)
        vloss = (F.binary_cross_entropy_with_logits(value.float(), vt, reduction="none") * hv).sum() / hv.sum().clamp(min=1)
        loss = ploss + args.value_weight * vloss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 20 == 0:
            cur = (ploss.item(), vloss.item())
            run_p, run_v = cur if step == 0 else (0.9 * run_p + 0.1 * cur[0], 0.9 * run_v + 0.1 * cur[1])
        if (step + 1) % max(1, steps // 10) == 0:
            print(f"  step {step + 1:,}/{steps:,}  ploss {run_p:.4f}  vloss {run_v:.4f}  lr {lr:.1e}  "
                  f"({(time.time() - t_train) / (step + 1) * 1000:.0f} ms/step)", flush=True)

    after = evaluate(model, ds, val_idx, args)
    print("학습 후: " + "  ".join(f"{k} {v:.4f}" for k, v in after.items()), flush=True)
    model.eval()
    s, w = export(model, args.out, metadata={
        "init": str(args.init), "train_args": vars(args), "steps": steps, "val_before": before, "val_after": after,
        "loop_positions": len(ds), "new_positions": n_new, "exported_at": datetime.now().isoformat(timespec="seconds")})
    (Path(args.out) / "train_metrics.json").write_text(json.dumps({"before": before, "after": after, "steps": steps}, indent=2),
                                                        encoding="utf-8")
    print(f"exported {s} + {w}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
