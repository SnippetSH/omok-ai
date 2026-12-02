"""FinalCNNOmokAI.ipynb 의 Keras CNN 을 PyTorch 로 옮긴 모델.

층 구조는 그대로 유지 (Keras 순서: Conv → ReLU → BatchNorm).
바뀐 점: 마지막 Dense 의 sigmoid 를 제거하고 225칸 logits 를 출력한다.
→ 학습은 softmax cross-entropy (확률 분포 정답) 로 한다.

모델 구조는 config(dict) 로 표현되며, export() 로
  model_structure.json (구조) + model_weights.pt (가중치) 두 파일로 저장하고
  load_exported() 로 다시 만든다. (노트북의 json + h5 저장에 대응)
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from torch import nn

SIZE = 15
CELLS = SIZE * SIZE

DEFAULT_CONFIG = {
    "arch": "OmokCNN",
    "version": 1,
    "board_size": SIZE,
    # [out_channels, kernel_size] — Keras 노트북과 동일
    "conv_layers": [[64, 7], [128, 7], [256, 7], [512, 3], [128, 7], [64, 7]],
    # Keras BatchNormalization 기본값 (momentum 0.99 = PyTorch 0.01)
    "batch_norm": {"eps": 1e-3, "momentum": 0.01},
    "dropout": 0.5,
    "output": "logits",
    "input_encoding": {
        "shape": [1, SIZE, SIZE],
        "values": {"to_move": 1, "opponent": -1, "empty": 0},
        "layout": "board[y][x], flat index = y * 15 + x",
    },
}


def conv_block(cin: int, cout: int, k: int, bn: dict) -> nn.Sequential:
    # Keras Conv2D(padding='same', activation='relu') + BatchNormalization()
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=k // 2),
        nn.ReLU(inplace=True),
        nn.BatchNorm2d(cout, eps=bn["eps"], momentum=bn["momentum"]),
    )


class OmokCNN(nn.Module):
    def __init__(self, config: dict | None = None) -> None:
        super().__init__()
        self.config = copy.deepcopy(config or DEFAULT_CONFIG)
        c = self.config
        layers, cin = [], 1
        for cout, k in c["conv_layers"]:
            layers.append(conv_block(cin, cout, k, c["batch_norm"]))
            cin = cout
        layers += [nn.Dropout(c["dropout"]), nn.Conv2d(cin, 1, 1)]  # activation=None
        self.features = nn.Sequential(*layers)
        cells = c["board_size"] ** 2
        self.head = nn.Linear(cells, cells)  # Dense(225), sigmoid 제거 → logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, 15, 15) float, +1 = 둘 차례 / -1 = 상대 / 0 = 빈칸 → (B, 225) logits"""
        return self.head(self.features(x).flatten(1))


@torch.no_grad()
def predict_probs(model: OmokCNN, boards: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """boards: (B, 15, 15) → 빈칸만 남긴 (B, 225) 확률 분포 (서빙/평가용)"""
    model.eval()
    logits = model(boards.float().unsqueeze(1)) / temperature
    logits = logits.masked_fill(boards.flatten(1) != 0, float("-inf"))
    return logits.softmax(1)


def export(model: OmokCNN, out_dir: str | Path, metadata: dict | None = None) -> tuple[Path, Path]:
    """model_structure.json + model_weights.pt 로 저장"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    structure = {"config": model.config, "metadata": metadata or {}}
    s_path, w_path = out / "model_structure.json", out / "model_weights.pt"
    s_path.write_text(json.dumps(structure, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, w_path)
    return s_path, w_path


def load_exported(out_dir: str | Path, device: str | torch.device = "cpu") -> OmokCNN:
    """export() 로 저장한 폴더에서 모델 복원 (eval 모드)"""
    out = Path(out_dir)
    structure = json.loads((out / "model_structure.json").read_text(encoding="utf-8"))
    model = OmokCNN(structure["config"])
    state = torch.load(out / "model_weights.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()
