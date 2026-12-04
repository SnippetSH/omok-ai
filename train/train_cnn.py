"""FinalCNNOmokAI.ipynb 학습 과정을 PyTorch 로 옮긴 스크립트.

노트북과 같은 점
- 모델 층 구조 (model.OmokCNN), Adam(lr 1e-3), batch 256, epochs 10
- 검증 15% (random_state 2024), ReduceLROnPlateau(factor 0.2, patience 5), 최고 val acc 체크포인트 저장

바뀐 점
- 출력: sigmoid + binary_crossentropy → logits + softmax cross-entropy (확률 분포 정답)
- acc: 225칸 각각의 0/1 맞춤 비율 → 최다 정답 칸을 1순위로 골랐는지 (빈칸만 후보)
- 데이터: dataset/omok_dataset_v2.npz (중복 판 병합, 정답 분포), 8방향 대칭 증강 (--no-augment 로 끔)
- 모델 v2: 입력 3장 (내 돌 / 상대 돌 / 흑 차례) + 가치 헤드
  - 흑/백 차례를 알 수 없는 판 (stone_diff ∉ {0,-1}, 레거시의 약 절반) 은 제외
  - loss = 정책 CE + --value-weight × 가치 BCE (정답 = 승/(승+패), 승패 결과가 있는 보드만)
  - 검증 분할: Gomocup 은 대국 단위 (같은 대국의 판이 학습/검증에 나뉘어 가치 정답이 새지 않게), 레거시는 보드 단위
  - 체크포인트는 정책 val acc 기준

사용 (train 폴더에서)
    uv run python train_cnn.py
    uv run python train_cnn.py --limit 100000 --epochs 2 --no-progress   # 빠른 확인
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

import data as D
from model import OmokCNN, encode, export


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="../dataset/omok_dataset_v2.npz")
    p.add_argument("--out", default="models")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--sources", default="0,1,2,3", help="사용할 source (0 legacy, 1 renju, 2 standard, 3 freestyle15)")
    p.add_argument("--value-weight", type=float, default=0.5, help="가치 loss 가중치")
    p.add_argument("--winner-weight", type=float, default=1.0, help="Gomocup 이긴 쪽 수 가중치")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--no-amp", action="store_true", help="bf16 autocast 끄기")
    p.add_argument("--gpu-mem-fraction", type=float, default=0.75, help="PyTorch 가 쓸 GPU 메모리 상한 (전체 대비 비율)")
    p.add_argument("--limit", type=int, default=None, help="보드 수 제한 (빠른 확인용)")
    p.add_argument("--resume", default=None, help="이어서 학습할 체크포인트 (.pt)")
    p.add_argument("--no-progress", action="store_true", help="tqdm 진행 표시 끄기 (로그 파일용)")
    return p.parse_args()


def step_metrics(logits: torch.Tensor, boards: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """빈칸만 후보로 했을 때 top-1 / top-3 이 최다 정답 칸과 일치하는지 (샘플별 0/1)"""
    masked = logits.float().masked_fill(boards.flatten(1) != 0, float("-inf"))
    target = y.argmax(1, keepdim=True)
    top3 = masked.topk(3, 1).indices
    return (top3[:, :1] == target).any(1).float(), (top3 == target).any(1).float()


def value_loss(value: torch.Tensor | None, target: torch.Tensor, has: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """승패 결과가 있는 보드만의 BCE-with-logits (soft 정답). mean = 결과 있는 보드 평균"""
    if value is None:
        return torch.zeros((), device=target.device)
    bce = F.binary_cross_entropy_with_logits(value.float(), target, reduction="none") * has
    return bce.sum() if reduction == "sum" else bce.sum() / has.sum().clamp(min=1)


@torch.no_grad()
def evaluate(model, ds: D.OmokData, idx: torch.Tensor, bs: int, amp: bool) -> dict:
    model.eval()
    loss_sum = torch.zeros((), device=ds.device)
    vloss_sum = torch.zeros((), device=ds.device)
    top1 = torch.empty(len(idx), device=ds.device)
    top3 = torch.empty(len(idx), device=ds.device)
    vhit = torch.zeros(len(idx), device=ds.device)                    # 예측 쪽 == 다수 결과
    vdecided = torch.zeros(len(idx), dtype=torch.bool, device=ds.device)  # 결과 있음 + 승≠패
    for s in range(0, len(idx), bs * 4):
        b = idx[s:s + bs * 4]
        boards, y = ds.boards[b], ds.policy(b)
        vt, has = ds.value(b)
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            logits, value = model(encode(model.config, boards, ds.black[b]))
        loss_sum += F.cross_entropy(logits.float(), y, reduction="sum")
        top1[s:s + len(b)], top3[s:s + len(b)] = step_metrics(logits, boards, y)
        if value is not None:
            vloss_sum += value_loss(value, vt, has, "sum")
            vdecided[s:s + len(b)] = has & (vt != 0.5)
            vhit[s:s + len(b)] = ((value.float() > 0) == (vt > 0.5)).float()
    out = {"loss": (loss_sum / len(idx)).item(), "acc": top1.mean().item(), "top3": top3.mean().item()}
    src, normal = ds.source[idx], ds.normal[idx]
    if normal.any() and not normal.all():
        out["acc_normal"] = top1[normal].mean().item()
    has_any = ds.value(idx)[1]
    if model.value_head is not None and has_any.any():
        out["vloss"] = (vloss_sum / has_any.sum()).item()
        out["vacc"] = vhit[vdecided].mean().item()
    for code, name in D.SOURCE_NAMES.items():
        m = src == code
        if m.any():
            out[f"acc_{name}"] = top1[m].mean().item()
        if "vacc" in out and (m & vdecided).any():
            out[f"vacc_{name}"] = vhit[m & vdecided].mean().item()
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda" and not args.no_amp
    torch.backends.cudnn.benchmark = True
    if dev.type == "cuda":  # PyTorch 가 쓸 수 있는 GPU 메모리 상한 (전체 대비 비율). 넘으면 OOM 에러
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)

    t0 = time.time()
    model = OmokCNN().to(dev, memory_format=torch.channels_last)
    # v2 입력은 흑/백 차례가 필요 → 차례를 알 수 없는 판은 제외
    colored = "black_to_move" in model.config["input_encoding"].get("planes", [])
    ds = D.load(args.data, dev, sources=[int(s) for s in args.sources.split(",")],
                normal_only=colored, winner_weight=args.winner_weight, limit=args.limit)
    train_idx, val_idx = D.split(ds, args.val_ratio, args.seed)
    # train/val 가치 loss 차이(과적합) 확인용: 학습 보드 중 고정된 일부를 eval 모드로 평가
    train_probe = train_idx[:min(len(val_idx), 50_000)]
    n_value = lambda i: int(ds.value(i)[1].sum())
    n_games = lambda i: int((ds.game_id[i].unique() >= 0).sum())
    print(f"device={dev} amp={amp}  boards={len(ds):,} (train {len(train_idx):,} / val {len(val_idx):,})  "
          f"value targets (train {n_value(train_idx):,} / val {n_value(val_idx):,})  "
          f"games (train {n_games(train_idx):,} / val {n_games(val_idx):,})  "
          f"load {time.time() - t0:.1f}s")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-7)  # Keras Adam 기본 epsilon
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.2, patience=5)
    start_epoch, best = 0, -math.inf
    if args.resume:
        ck = torch.load(args.resume, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch, best = ck["epoch"], ck["metrics"]["acc"]
        print(f"resume from {args.resume} (epoch {start_epoch}, val acc {best:.4f})")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    best_path = out_dir / f"{run}.pt"

    for epoch in range(start_epoch, args.epochs):
        t_epoch = time.time()
        model.train()
        order = train_idx[torch.randperm(len(train_idx), device=dev)]
        n_steps = len(order) // args.batch_size  # 마지막 자투리 배치는 버림 (BatchNorm 안정성)
        run_loss = run_vloss = run_acc = 0.0
        bar = tqdm(range(n_steps), desc=f"epoch {epoch + 1}/{args.epochs}", leave=False, disable=args.no_progress)
        for step in bar:
            b = order[step * args.batch_size:(step + 1) * args.batch_size]
            boards, y = ds.boards[b], ds.policy(b)
            vt, has = ds.value(b)
            x = boards.float()
            if not args.no_augment:  # 흑 차례 평면은 회전/반전에 무관 → 증강 후 encode
                x, y = D.augment(x, y)
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                logits, value = model(encode(model.config, x, ds.black[b]).contiguous(memory_format=torch.channels_last))
            ploss = F.cross_entropy(logits.float(), y)
            vloss = value_loss(value, vt, has)
            loss = ploss + args.value_weight * vloss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 50 == 0:
                acc = step_metrics(logits.detach(), x, y)[0].mean().item()
                cur = (ploss.item(), vloss.item(), acc)
                run_loss, run_vloss, run_acc = cur if step == 0 else tuple(0.9 * r + 0.1 * c for r, c in zip((run_loss, run_vloss, run_acc), cur))
                bar.set_postfix(loss=f"{run_loss:.3f}", vloss=f"{run_vloss:.3f}", acc=f"{run_acc:.3f}")

        m = evaluate(model, ds, val_idx, args.batch_size, amp)
        tm = evaluate(model, ds, train_probe, args.batch_size, amp)
        m.update({f"train_{k}": tm[k] for k in ("loss", "acc", "vloss", "vacc") if k in tm})
        sched.step(m["acc"])
        lr = opt.param_groups[0]["lr"]
        extra = "  ".join(f"{k} {v:.4f}" for k, v in m.items() if k.startswith(("acc_", "vacc_")))
        value = (f"  | value: train vloss {m['train_vloss']:.4f} vacc {m['train_vacc']:.4f}  val vloss {m['vloss']:.4f} vacc {m['vacc']:.4f}"
                 if "vloss" in m and "train_vloss" in m else "")
        print(f"epoch {epoch + 1}: train loss {run_loss:.4f} (eval {m['train_loss']:.4f})  val loss {m['loss']:.4f}  "
              f"val acc {m['acc']:.4f}  top3 {m['top3']:.4f}{value}  {extra}  lr {lr:.1e}  "
              f"({(time.time() - t_epoch) / 60:.1f} min)")
        if m["acc"] > best:  # ModelCheckpoint(monitor='val_acc', save_best_only=True)
            best = m["acc"]
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch + 1,
                        "metrics": m, "args": vars(args)}, best_path)
            print(f"  saved {best_path} (val acc {best:.4f})")

    (out_dir / f"{run}.json").write_text(json.dumps({"best_val_acc": best, "args": vars(args)}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"done in {(time.time() - t0) / 60:.1f} min, best val acc {best:.4f}")

    # 최고 체크포인트를 구조(json) + 가중치(pt) 로 내보내기 (노트북의 json + h5 저장에 대응)
    if best_path.exists():
        ck = torch.load(best_path, map_location="cpu")
        model.load_state_dict(ck["model"])
        s, w = export(model, out_dir / run, metadata={
            "epoch": ck["epoch"], "val_metrics": ck["metrics"], "train_args": ck["args"],
            "checkpoint": best_path.name, "exported_at": datetime.now().isoformat(timespec="seconds"),
        })
        print(f"exported {s} + {w}")


if __name__ == "__main__":
    main()
