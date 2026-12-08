"""추론 정밀도 비교: 실제 대국 국면에서 fp32 와 저정밀 (fp16 / bf16) 모델 출력을 비교한다.

- 정책: 둘 수 있는 칸 (빈칸, 흑이면 금수 제외) 중 1순위가 같은 비율, 탐색이 쓰는 상위 30 수가 겹치는 비율
- 가치: 둘 차례 승률 (sigmoid) 차이의 평균 / 최대
- 저정밀 출력에 inf / nan 이 나온 판 수 (fp16 넘침 검사. 탐색 중에는 그 판만 fp32 로 다시 계산한다)

사용 (train 폴더에서)
    uv run python check_precision.py --model <가중치 폴더> --games <대국 기보 jsonl> --dtype fp16
    uv run python check_precision.py ... --device mps --dtype fp16      # 맥
    uv run python check_precision.py ... --device cpu --dtype bf16      # GPU 없이 확인
    uv run python check_precision.py ... --backend coreml               # 맥: Core ML (Neural Engine, fp16) 과 비교
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import omok_rules as rules
import torch

from model import DTYPES, dtype_name, encode, pick_device, pick_dtype, set_precision
from model_resnet import load_exported

N = 15


def game_positions(path: Path, n: int, seed: int) -> list[tuple[list[int], int]]:
    """기보의 모든 국면 (오프닝 뒤, 끝나기 전) 중 n 개 (판, 둘 차례)"""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        r = json.loads(line)
        if "moves" not in r or "error" in r:
            continue
        b = [0] * (N * N)
        for i, m in enumerate(r["moves"][:-1]):
            b[m] = 1 if i % 2 == 0 else -1
            if i + 1 >= r.get("opening_plies", 4):
                out.append((list(b), -1 if i % 2 == 0 else 1))
    random.Random(seed).shuffle(out)
    return out[:n]


@torch.inference_mode()
def outputs(model, boards: list[list[int]], sides: list[int], dev) -> tuple[torch.Tensor, torch.Tensor]:
    side = torch.tensor(sides, dtype=torch.float32, device=dev).view(-1, 1)
    t = torch.tensor(boards, dtype=torch.float32, device=dev) * side
    logits, value = model(encode(model.config, t.view(-1, N, N), side.view(-1) > 0))
    return logits.float().cpu(), value.float().view(-1).cpu()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="export 된 모델 폴더 (model_structure.json + model_weights.pt)")
    ap.add_argument("--games", required=True, help="국면을 뽑을 대국 기보 jsonl (arena_rapfi.py 출력)")
    ap.add_argument("--positions", type=int, default=2000)
    ap.add_argument("--device", default=None, help="기본: model.pick_device()")
    ap.add_argument("--dtype", default=None, choices=list(DTYPES), help="기본: 그 장치의 기본 정밀도 (model.pick_dtype)")
    ap.add_argument("--batch", type=int, default=8, help="한 번에 평가할 판 수 (탐색과 같은 8 이 기본)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", default="torch", choices=["torch", "coreml"],
                    help="coreml: 저정밀 쪽을 Core ML (coreml_backend.py, OMOK_COREML_UNITS) 로 계산한다 (--dtype 무시)")
    a = ap.parse_args()

    dev = torch.device(a.device) if a.device else pick_device()
    dtype = DTYPES[a.dtype] if a.dtype else pick_dtype(dev)
    ref = set_precision(load_exported(a.model, dev), torch.float32)
    if a.backend == "coreml":
        import coreml_backend
        cm = coreml_backend.CoreMLModel(ref, a.model, max_batch=a.batch)
        label = f"Core ML {cm.units} fp16"

        def low_outputs(boards, sides):
            lg, v = cm(coreml_backend.encode_np(ref.config, np.asarray(boards), np.asarray(sides)))
            return torch.from_numpy(lg), torch.from_numpy(v)
    else:
        low = copy.deepcopy(ref)
        set_precision(low, dtype)
        object.__setattr__(low, "fp32_fallback", None)  # 넘침을 그대로 보려고 fp32 로 다시 계산하지 않는다
        label = dtype_name(dtype)

        def low_outputs(boards, sides):
            return outputs(low, boards, sides, dev)

    pos = game_positions(Path(a.games), a.positions, a.seed)
    top1 = overlap = nonfinite = 0
    dv: list[float] = []
    dl_max = 0.0
    for i in range(0, len(pos), a.batch):
        chunk = pos[i:i + a.batch]
        boards, sides = [b for b, _ in chunk], [s for _, s in chunk]
        l32, v32 = outputs(ref, boards, sides, dev)
        l16, v16 = low_outputs(boards, sides)
        for j, (b, me) in enumerate(chunk):
            bad = not (torch.isfinite(l16[j]).all() and torch.isfinite(v16[j]))
            nonfinite += bad
            forb = {y * N + x for x, y in rules.forbidden_points(b)} if me == 1 else set()
            legal = torch.tensor([b[p] == 0 and p not in forb for p in range(N * N)])
            a32 = l32[j].masked_fill(~legal, float("-inf"))
            a16 = l16[j].masked_fill(~legal, float("-inf"))
            top1 += int(a32.argmax() == a16.argmax())
            k = min(30, int(legal.sum()))
            overlap += len(set(a32.topk(k).indices.tolist()) & set(a16.topk(k).indices.tolist())) / k
            if not bad:
                dv.append(abs(float(v32[j].sigmoid() - v16[j].sigmoid())))
                dl_max = max(dl_max, float((l32[j][legal] - l16[j][legal]).abs().max()))
    n = len(pos)
    print(f"{label} vs fp32 ({dev.type}, 국면 {n}개, 묶음 {a.batch})")
    print(f"  정책 1순위 일치 {top1 / n * 100:.2f}%, 상위 30 수 겹침 {overlap / n * 100:.2f}%, 둘 수 있는 칸 logit 차이 최대 {dl_max:.4f}")
    if dv:
        dv.sort()
        print(f"  승률 차이 평균 {sum(dv) / len(dv) * 100:.3f}%p, 99% {dv[int(len(dv) * 0.99)] * 100:.3f}%p, 최대 {dv[-1] * 100:.3f}%p")
    print(f"  inf/nan 이 나온 판 {nonfinite}개")


if __name__ == "__main__":
    main()
