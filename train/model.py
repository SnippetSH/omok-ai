"""FinalCNNOmokAI.ipynb 의 Keras CNN 을 PyTorch 로 옮긴 모델.

층 구조는 그대로 유지 (Keras 순서: Conv → ReLU → BatchNorm).
바뀐 점: 마지막 Dense 의 sigmoid 를 제거하고 225칸 logits 를 출력한다.
→ 학습은 softmax cross-entropy (확률 분포 정답) 로 한다.

config version
- 1: 입력 1장 (+1 둘 차례 / -1 상대 / 0 빈칸), 정책만
- 2: 입력 3장 (내 돌 / 상대 돌 / 흑 차례면 전부 1) + 가치 헤드 (64채널 trunk 출력에서 분기,
     sigmoid(logit) = 둘 차례인 쪽이 이길 확률). 렌주는 흑/백이 비대칭이라 차례 색을 알려 준다.
입력 변환은 encode() 하나로 통일 (학습 / GUI / 탐색 공용). forward 는 (정책 logits, 가치 logit 또는 None).

모델 구조는 config(dict) 로 표현되며, export() 로
  model_structure.json (구조) + model_weights.pt (가중치) 두 파일로 저장하고
  load_exported() 로 다시 만든다. (노트북의 json + h5 저장에 대응)
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import torch
from torch import nn

SIZE = 15
CELLS = SIZE * SIZE

DEFAULT_CONFIG = {
    "arch": "OmokCNN",
    "version": 2,
    "board_size": SIZE,
    # [out_channels, kernel_size] — Keras 노트북과 동일
    "conv_layers": [[64, 7], [128, 7], [256, 7], [512, 3], [128, 7], [64, 7]],
    # Keras BatchNormalization 기본값 (momentum 0.99 = PyTorch 0.01)
    "batch_norm": {"eps": 1e-3, "momentum": 0.01},
    "dropout": 0.5,
    "output": "logits",
    "input_encoding": {
        "shape": [3, SIZE, SIZE],
        "planes": ["to_move", "opponent", "black_to_move"],  # 1/0 값, black_to_move 는 흑 차례면 전부 1
        "layout": "board[y][x], flat index = y * 15 + x",
    },
    # 64채널 trunk → 1x1 conv(channels) → flatten → Linear(hidden) → Linear(1)
    "value_head": {"channels": 4, "hidden": 128, "dropout": 0.5},
    "value_output": "logit, sigmoid = 둘 차례인 쪽 승리 확률",
}


def pick_device() -> torch.device:
    """모델을 올릴 장치: CUDA (Windows / Linux 의 NVIDIA GPU) → MPS (Apple Silicon 맥의 GPU) → CPU.
    환경 변수 OMOK_DEVICE (cuda / mps / cpu) 를 주면 그 장치를 쓴다 (학습 / GUI / 대국 평가 / 서버 공용)"""
    name = os.environ.get("OMOK_DEVICE")
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── 추론 정밀도 (대국 / 탐색용. 학습에는 쓰지 않음) ──
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def pick_dtype(device: torch.device) -> torch.dtype:
    """추론 정밀도: CUDA bf16 / MPS fp16 / CPU fp32. 환경 변수 OMOK_DTYPE (fp32 / fp16 / bf16) 를 주면 그것.
    모델은 bf16 autocast 로 학습했다. MPS 는 bf16 이 느리거나 안 되는 경우가 있어 fp16 (범위가 좁아 넘침 검사를 함)"""
    name = os.environ.get("OMOK_DTYPE")
    if name:
        if name.lower() not in DTYPES:
            raise ValueError(f"OMOK_DTYPE 은 {', '.join(DTYPES)} 중 하나여야 합니다: {name}")
        return DTYPES[name.lower()]
    return {"cuda": torch.bfloat16, "mps": torch.float16}.get(torch.device(device).type, torch.float32)


def dtype_name(dtype: torch.dtype) -> str:
    return next(k for k, v in DTYPES.items() if v == dtype)


def set_precision(model: nn.Module, dtype: torch.dtype) -> nn.Module:
    """추론용 모델을 dtype 으로 바꾼다 (제자리). 입력은 자동으로 dtype 으로 바꾸고 출력은 float32 로 돌려주므로
    부르는 쪽 코드는 그대로다. fp32 가 아니면 fp32 사본을 model.fp32_fallback 에 둔다
    (출력에 inf / nan 이 나온 판을 다시 계산할 때 씀, forward_checked 참고). model.infer_dtype = 지금 정밀도"""
    model.infer_dtype = dtype
    if dtype == torch.float32:
        object.__setattr__(model, "fp32_fallback", None)
        return model
    fallback = copy.deepcopy(model).float().eval()
    object.__setattr__(model, "fp32_fallback", fallback)  # 서브모듈로 등록하지 않음 (state_dict / .to() 에서 빠지게)
    model.to(dtype)

    def cast_in(_m, args):
        return tuple(a.to(dtype) if torch.is_tensor(a) and a.is_floating_point() else a for a in args)

    def cast_out(_m, _args, out):
        return tuple(o.float() if torch.is_tensor(o) else o for o in out)

    model.register_forward_pre_hook(cast_in)
    model.register_forward_hook(cast_out)
    return model


_warned_nonfinite = False


def warn_nonfinite(model: nn.Module, rows: int, total: int) -> None:
    """저정밀 출력에 inf / nan 이 나왔을 때 (처음 한 번만) 알린다"""
    global _warned_nonfinite
    model.nonfinite_rows = getattr(model, "nonfinite_rows", 0) + rows
    if not _warned_nonfinite:
        _warned_nonfinite = True
        print(f"경고: {dtype_name(model.infer_dtype)} 추론 출력에 inf/nan 이 있어 그 판 {rows}/{total} 개를 fp32 로 다시 계산했습니다"
              " (이후에는 model.nonfinite_rows 에만 셈)", flush=True)


def forward_checked(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """model(x) 와 같지만, 저정밀 (set_precision) 출력에 inf / nan 이 있으면 그 판만 fp32 사본으로 다시 계산한다.
    검사에 GPU 동기화가 한 번 더 든다 (탐색의 묶음 평가 RustSearch.evaluate 는 CPU 로 옮긴 뒤 따로 검사)"""
    logits, value = model(x)
    fb = getattr(model, "fp32_fallback", None)
    if fb is None:
        return logits, value
    bad = ~torch.isfinite(logits).all(1)
    if value is not None:
        bad |= ~torch.isfinite(value.view(-1))
    if bad.any():
        idx = bad.nonzero().view(-1)
        warn_nonfinite(model, len(idx), len(bad))
        l2, v2 = fb(x[idx].float())
        logits, value = logits.clone(), value.clone() if value is not None else None
        logits[idx] = l2
        if value is not None:
            value.view(-1)[idx] = v2.view(-1)
    return logits, value


def encode(config: dict, boards: torch.Tensor, black_to_move: torch.Tensor | None = None) -> torch.Tensor:
    """boards: (B, 15, 15) +1 = 둘 차례 / -1 = 상대 / 0 = 빈칸, black_to_move: (B,) bool → 모델 입력 (B, C, 15, 15)
    version 1 config (planes 없음) 는 보드 1장 그대로, black_to_move 는 무시"""
    b = boards.float()
    planes = config["input_encoding"].get("planes")
    if planes is None:
        return b.unsqueeze(1)
    if black_to_move is None:
        raise ValueError("이 모델은 black_to_move (흑 차례 여부) 가 필요합니다")
    color = black_to_move.to(b.device, torch.float32).view(-1, 1, 1).expand_as(b)
    make = {"to_move": lambda: (b > 0).float(), "opponent": lambda: (b < 0).float(), "black_to_move": lambda: color}
    return torch.stack([make[name]() for name in planes], 1)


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
        layers, cin = [], c["input_encoding"]["shape"][0]
        for cout, k in c["conv_layers"]:
            layers.append(conv_block(cin, cout, k, c["batch_norm"]))
            cin = cout
        # features[:n_trunk] = conv trunk, 그 뒤 Dropout + 1x1 conv = 정책 쪽 (v1 가중치 키 유지)
        layers += [nn.Dropout(c["dropout"]), nn.Conv2d(cin, 1, 1)]  # activation=None
        self.n_trunk = len(c["conv_layers"])
        self.features = nn.Sequential(*layers)
        cells = c["board_size"] ** 2
        self.head = nn.Linear(cells, cells)  # Dense(225), sigmoid 제거 → logits
        self.value_head = None
        if "value_head" in c:
            v = c["value_head"]
            self.value_head = nn.Sequential(
                conv_block(cin, v["channels"], 1, c["batch_norm"]), nn.Flatten(),
                nn.Linear(v["channels"] * cells, v["hidden"]), nn.ReLU(inplace=True), nn.Dropout(v["dropout"]),
                nn.Linear(v["hidden"], 1),
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """x: encode() 결과 → ((B, 225) 정책 logits, (B,) 가치 logit 또는 None(가치 헤드 없는 v1))"""
        h = self.features[:self.n_trunk](x)
        policy = self.head(self.features[self.n_trunk:](h).flatten(1))
        value = self.value_head(h).squeeze(1) if self.value_head is not None else None
        return policy, value


@torch.no_grad()
def predict(model: OmokCNN, boards: torch.Tensor, black_to_move: torch.Tensor | None = None,
            temperature: float = 1.0) -> tuple[torch.Tensor, torch.Tensor | None]:
    """boards: (B, 15, 15) +1 = 둘 차례, black_to_move: (B,) bool
    → (빈칸만 남긴 (B, 225) 확률 분포, (B,) 둘 차례인 쪽 승리 확률 또는 None) (서빙/평가용)"""
    model.eval()
    dev = next(model.parameters()).device
    logits, value = forward_checked(model, encode(model.config, boards.to(dev), black_to_move))
    logits = logits.float() / temperature
    probs = logits.masked_fill(boards.to(dev).flatten(1) != 0, float("-inf")).softmax(1)
    return probs, value.float().sigmoid() if value is not None else None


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
