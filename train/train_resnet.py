"""ResNet (model_resnet.OmokResNet) 학습 스크립트.

train_cnn.py 와 같은 점 (결과를 바로 비교하기 위해)
- 데이터 / 흑백 차례를 모르는 판 제외 / 검증 분할 (seed 2024, 15%, Gomocup 은 대국 단위) / 8방향 대칭 증강
- loss = 정책 CE + --value-weight × 가치 BCE, 평가 지표 (train_cnn.evaluate 를 그대로 씀)
- 최고 정책 val acc 체크포인트 저장 → 끝나면 구조(json) + 가중치(pt) 로 export

다른 점
- 모델: 잔차 블록 --blocks 개 × --channels 채널
- 옵티마이저: AdamW. weight decay 는 conv / Linear 의 weight 에만 건다 (BN 과 bias 는 제외)
- 학습률: 처음 --warmup-steps 동안 0 → --lr 로 올린 뒤, 마지막 step 에 0 이 되도록 cosine 으로 내린다.
  (train_cnn 의 ReduceLROnPlateau 는 patience 5 라 10 epoch 안에서는 거의 줄지 않았다)
  학습률이 전체 step 수에 맞춰 정해지므로, --resume 으로 이어서 할 때는 --epochs 를 처음과 같게 준다.
- 매 epoch 끝에 {run}_last.pt 도 저장 (중간에 끊겼을 때 --resume 용)
  --save-every-epoch 이면 {run}_epNN.pt (가중치만) 도 epoch 마다 따로 남긴다

사용 (train 폴더에서)
    uv run python train_resnet.py
    uv run python train_resnet.py --limit 100000 --epochs 1 --no-progress   # 빠른 확인
    uv run python train_resnet.py --blocks 10 --channels 192                # 더 큰 모델
"""
from __future__ import annotations

import argparse
import copy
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
from model import encode, export, pick_device
from model_resnet import DEFAULT_CONFIG, OmokResNet
from train_cnn import evaluate, step_metrics, value_loss


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="../dataset/omok_dataset_v2.npz")
    p.add_argument("--out", default="models")
    p.add_argument("--blocks", type=int, default=DEFAULT_CONFIG["blocks"])
    p.add_argument("--channels", type=int, default=DEFAULT_CONFIG["channels"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3, help="최고 학습률 (warmup 뒤)")
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--sources", default="0,1,2,3", help="사용할 source (0 legacy, 1 renju, 2 standard, 3 freestyle15, 4 rapfi)")
    p.add_argument("--value-weight", type=float, default=0.5, help="가치 loss 가중치")
    p.add_argument("--winner-weight", type=float, default=1.0, help="Gomocup 이긴 쪽 수 가중치")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--no-amp", action="store_true", help="bf16 autocast 끄기")
    p.add_argument("--gpu-mem-fraction", type=float, default=0.75, help="PyTorch 가 쓸 GPU 메모리 상한 (전체 대비 비율)")
    p.add_argument("--limit", type=int, default=None, help="보드 수 제한 (빠른 확인용)")
    p.add_argument("--resume", default=None, help="이어서 학습할 체크포인트 (*_last.pt). --epochs 는 처음과 같게")
    p.add_argument("--init", default=None, help="이 모델의 가중치에서 시작 (export 폴더 또는 체크포인트 .pt). "
                                                "옵티마이저와 학습률 일정은 새로 시작한다 — 다른 데이터로 조금만 더 학습할 때")
    p.add_argument("--save-every-epoch", action="store_true",
                   help="매 epoch 가중치를 {run}_epNN.pt 로 따로 남긴다 (옵티마이저 제외, --init 으로 쓸 수 있는 형식)")
    p.add_argument("--no-progress", action="store_true", help="tqdm 진행 표시 끄기 (로그 파일용)")
    return p.parse_args()


def lr_scale(step: int, warmup: int, total: int) -> float:
    """step 번째 학습률 배율 (0 ~ 1): warmup 동안 선형으로 올리고, 그 뒤 cosine 으로 0 까지"""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    torch.manual_seed(args.seed)
    dev = pick_device()
    amp = dev.type == "cuda" and not args.no_amp
    torch.backends.cudnn.benchmark = True
    if dev.type == "cuda":  # PyTorch 가 쓸 수 있는 GPU 메모리 상한 (전체 대비 비율). 넘으면 OOM 에러
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)

    t0 = time.time()
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["blocks"], config["channels"] = args.blocks, args.channels
    model = OmokResNet(config).to(dev, memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    # 입력에 흑/백 차례가 필요 → 차례를 알 수 없는 판은 제외
    ds = D.load(args.data, dev, sources=[int(s) for s in args.sources.split(",")],
                normal_only=True, winner_weight=args.winner_weight, limit=args.limit)
    train_idx, val_idx = D.split(ds, args.val_ratio, args.seed)
    # train/val 차이(과적합) 확인용: 학습 보드 중 고정된 일부를 eval 모드로 평가
    train_probe = train_idx[:min(len(val_idx), 50_000)]
    n_value = lambda i: int(ds.value(i)[1].sum())
    print(f"model={config['arch']} {args.blocks}블록 × {args.channels}채널 ({n_params / 1e6:.2f}M)  device={dev} amp={amp}  "
          f"boards={len(ds):,} (train {len(train_idx):,} / val {len(val_idx):,})  "
          f"value targets (train {n_value(train_idx):,} / val {n_value(val_idx):,})  load {time.time() - t0:.1f}s")

    decay = [p for p in model.parameters() if p.ndim > 1]      # conv / Linear weight
    no_decay = [p for p in model.parameters() if p.ndim <= 1]  # BN, bias
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    n_steps = len(train_idx) // args.batch_size  # 마지막 자투리 배치는 버림 (BatchNorm 안정성)
    total_steps = n_steps * args.epochs
    warmup = min(args.warmup_steps, max(1, total_steps // 10))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    start_epoch, best = 0, -math.inf
    if args.resume:
        ck = torch.load(args.resume, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch, best, run = ck["epoch"], ck["best"], ck["run"]
        print(f"resume from {args.resume} (epoch {start_epoch}, best val acc {best:.4f})")
    elif args.init:
        src = Path(args.init)
        model.load_state_dict(torch.load(src / "model_weights.pt", map_location=dev, weights_only=True) if src.is_dir()
                              else torch.load(src, map_location=dev)["model"])
        m0 = evaluate(model, ds, val_idx, args.batch_size, amp)  # 학습 전 기준선 (같은 검증 몫)
        print(f"init from {args.init}: " + "  ".join(f"{k} {v:.4f}" for k, v in m0.items()), flush=True)
    best_path, last_path = out_dir / f"{run}.pt", out_dir / f"{run}_last.pt"

    for epoch in range(start_epoch, args.epochs):
        t_epoch = time.time()
        model.train()
        order = train_idx[torch.randperm(len(train_idx), device=dev)]
        run_loss = run_vloss = run_acc = 0.0
        bar = tqdm(range(n_steps), desc=f"epoch {epoch + 1}/{args.epochs}", leave=False, disable=args.no_progress)
        for step in bar:
            lr = args.lr * lr_scale(epoch * n_steps + step, warmup, total_steps)
            for g in opt.param_groups:
                g["lr"] = lr
            b = order[step * args.batch_size:(step + 1) * args.batch_size]
            boards, y = ds.boards[b], ds.policy(b)
            vt, has = ds.value(b)
            x = boards.float()
            if not args.no_augment:  # 흑 차례 평면은 회전/반전에 무관 → 증강 후 encode
                x, y = D.augment(x, y)
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                logits, value = model(encode(config, x, ds.black[b]).contiguous(memory_format=torch.channels_last))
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
                bar.set_postfix(loss=f"{run_loss:.3f}", vloss=f"{run_vloss:.3f}", acc=f"{run_acc:.3f}", lr=f"{lr:.1e}")

        m = evaluate(model, ds, val_idx, args.batch_size, amp)
        tm = evaluate(model, ds, train_probe, args.batch_size, amp)
        m.update({f"train_{k}": tm[k] for k in ("loss", "acc", "vloss", "vacc") if k in tm})
        extra = "  ".join(f"{k} {v:.4f}" for k, v in m.items() if k.startswith(("acc_", "vacc_")))
        value = (f"  | value: train vloss {m['train_vloss']:.4f} vacc {m['train_vacc']:.4f}  val vloss {m['vloss']:.4f} vacc {m['vacc']:.4f}"
                 if "vloss" in m and "train_vloss" in m else "")
        print(f"epoch {epoch + 1}: train loss {run_loss:.4f} (eval {m['train_loss']:.4f})  val loss {m['loss']:.4f}  "
              f"val acc {m['acc']:.4f}  top3 {m['top3']:.4f}{value}  {extra}  lr {lr:.1e}  "
              f"({(time.time() - t_epoch) / 60:.1f} min)", flush=True)
        ck = {"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch + 1, "metrics": m,
              "config": config, "args": vars(args), "run": run, "best": max(best, m["acc"])}
        if m["acc"] > best:
            best = m["acc"]
            torch.save(ck, best_path)
            print(f"  saved {best_path} (val acc {best:.4f})", flush=True)
        torch.save(ck, last_path)
        if args.save_every_epoch:  # val acc 최고가 아닌 epoch (예: vloss 최저) 도 나중에 고를 수 있게
            torch.save({k: v for k, v in ck.items() if k != "optimizer"}, out_dir / f"{run}_ep{epoch + 1:02d}.pt")

    (out_dir / f"{run}.json").write_text(json.dumps({"best_val_acc": best, "config": config, "args": vars(args)},
                                                    indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"done in {(time.time() - t0) / 60:.1f} min, best val acc {best:.4f}")

    # 최고 체크포인트를 구조(json) + 가중치(pt) 로 내보내기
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
