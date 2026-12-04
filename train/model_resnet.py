"""ResNet 정책/가치 모델 (알파제로식 잔차 블록).

model.OmokCNN 과 입력/출력 약속이 같아서 search.py / engine.py / train_cnn.evaluate 가 그대로 쓴다.
- 입력: model.encode() 그대로 — 3장 (내 돌 / 상대 돌 / 흑 차례면 전부 1)
- 출력: forward → ((B, 225) 정책 logits, (B,) 가치 logit). sigmoid(가치 logit) = 둘 차례인 쪽이 이길 확률

구조 (기본 10블록 × 128채널, 약 297만 파라미터)
- 몸통: conv3x3 → BN → ReLU, 그 뒤 잔차 블록 × blocks
  잔차 블록 = conv3x3 → BN → ReLU → conv3x3 → BN → 블록 입력과 더하기 → ReLU
- 정책 헤드: conv1x1 → BN → ReLU → conv1x1 (칸마다 logit 1개).
  OmokCNN 의 Dropout(0.5) + Linear(225, 225) 는 없다 — 같은 모양은 판 어디에 있든 같은 방식으로 본다.
- 가치 헤드: conv1x1 → BN → ReLU → 판 전체의 채널별 평균과 최댓값 → Linear → ReLU → Linear(1).
  OmokCNN 은 900칸을 펼쳐 Linear 에 넣어서 가치가 과적합했다 (10 epoch 뒤 가치 loss 학습 0.295 / 검증 0.420).
  판 전체를 요약한 값만 쓰면 돌 위치를 통째로 외우기 어렵다.

크기 선택 (RTX 5070, 탐색과 같은 묶음 8 추론): 10블록 × 128 은 1.54ms 로 OmokCNN (1.45ms) 과 같고 학습은 약 2배 빠르다.
15블록은 2.1ms, SE 를 넣으면 2.4ms 로 느려져서 뺐다. 15×15 판은 10블록으로 전체가 보인다 (수용 영역 43칸).

저장 형식은 model.export() 와 같다 (model_structure.json + model_weights.pt).
load_exported() 는 구조 파일의 arch 를 보고 OmokCNN / OmokResNet 중 맞는 것을 만든다.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from model import DEFAULT_CONFIG as CNN_CONFIG
from model import SIZE, OmokCNN

DEFAULT_CONFIG = {
    "arch": "OmokResNet",
    "version": 1,
    "board_size": SIZE,
    "blocks": 10,
    "channels": 128,
    "policy_head": {"channels": 32},
    "value_head": {"channels": 32, "hidden": 64},
    "output": "logits",
    "input_encoding": copy.deepcopy(CNN_CONFIG["input_encoding"]),
    "value_output": CNN_CONFIG["value_output"],
}


def conv_bn_relu(cin: int, cout: int, k: int) -> nn.Sequential:
    # BN 이 바로 뒤에 있어서 conv 의 bias 는 필요 없다
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv1 = conv_bn_relu(ch, ch, 3)
        self.conv2 = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch))
        # 마지막 BN 의 배율을 0 으로 시작 → 학습 초기에는 블록이 입력을 그대로 내보낸다 (깊은 망의 초기 학습 안정)
        nn.init.zeros_(self.conv2[1].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.conv2(self.conv1(x)))


class ValueHead(nn.Module):
    def __init__(self, cin: int, ch: int, hidden: int) -> None:
        super().__init__()
        self.conv = conv_bn_relu(cin, ch, 1)
        self.fc = nn.Sequential(nn.Linear(2 * ch, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        v = self.conv(h)
        return self.fc(torch.cat([v.mean((2, 3)), v.amax((2, 3))], 1)).squeeze(1)


class OmokResNet(nn.Module):
    def __init__(self, config: dict | None = None) -> None:
        super().__init__()
        self.config = copy.deepcopy(config or DEFAULT_CONFIG)
        c = self.config
        ch = c["channels"]
        self.stem = conv_bn_relu(c["input_encoding"]["shape"][0], ch, 3)
        self.blocks = nn.Sequential(*[ResBlock(ch) for _ in range(c["blocks"])])
        p = c["policy_head"]["channels"]
        self.policy_head = nn.Sequential(conv_bn_relu(ch, p, 1), nn.Conv2d(p, 1, 1))
        # search.Search 는 value_head 가 None 이 아닌 모델만 받는다 (이 모델은 항상 있음)
        self.value_head = ValueHead(ch, c["value_head"]["channels"], c["value_head"]["hidden"])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: model.encode() 결과 → ((B, 225) 정책 logits, (B,) 가치 logit)"""
        h = self.blocks(self.stem(x))
        return self.policy_head(h).flatten(1), self.value_head(h)


ARCHS = {"OmokCNN": OmokCNN, "OmokResNet": OmokResNet}


def load_exported(out_dir: str | Path, device: str | torch.device = "cpu") -> nn.Module:
    """model.export() 로 저장한 폴더에서 모델 복원 (eval 모드). 구조 파일의 arch 에 맞는 클래스를 만든다"""
    out = Path(out_dir)
    config = json.loads((out / "model_structure.json").read_text(encoding="utf-8"))["config"]
    model = ARCHS[config.get("arch", "OmokCNN")](config)
    model.load_state_dict(torch.load(out / "model_weights.pt", map_location=device, weights_only=True))
    return model.to(device).eval()
