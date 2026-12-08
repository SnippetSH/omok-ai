"""Core ML 추론 백엔드 (맥 전용): 탐색의 묶음 평가 (search.RustSearch.evaluate) 를 Apple Neural Engine 에서 돌린다.

M4 맥 mini 에서 잰 값 (15 x 192, 탐색 1,600회, VCT 4, 실제 대국 국면 60개. docs/mac_mps_experiment.md):
수당 2.7초 (MPS fp16) → 0.6초. 평가 한 번 (묶음 약 6.7) 12.1 ms → 2.1 ms.
정밀도는 fp16 이라 MPS fp16 과 비슷하다 (정책 1순위 일치 99.7%, 승률 차이 최대 0.26%p, 국면 2,000개).

- 고르기: 환경 변수 OMOK_BACKEND = auto (기본) / coreml / torch.
  auto 는 맥에서 coremltools 가 깔려 있으면 coreml, 아니면 torch. coreml 은 못 쓰면 오류.
- 연산 장치: OMOK_COREML_UNITS = ALL (기본) / ANE / GPU / CPU. ALL 이면 Core ML 이 Neural Engine 에 올린다
  (Neural Engine 이 못 하는 연산만 다른 장치로). ANE = CPU_AND_NE.
- 모양: Neural Engine 은 고정 모양이 빠르므로 묶음 크기 1 ~ max_batch 마다 모델을 하나씩 만든다 (각 수 MB).
  처음 한 번 torch 모델에서 변환해 캐시에 저장하고 (15 x 192 기준 약 15초, 150 MB), 다음부터는 불러오기만 한다 (약 2.6초).
  캐시: OMOK_COREML_CACHE (기본 ~/Library/Caches/omok-ai/coreml) / <가중치 sha256 앞 16자>-ct<coremltools 버전>/b<n>.mlpackage
- 출력에 inf / nan 이 나온 묶음은 부르는 쪽 (RustSearch.evaluate) 이 torch 모델로 다시 계산한다.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import logging
import os
import shutil
import sys
import tempfile
import threading
import warnings
from pathlib import Path

import numpy as np

N = 15
UNIT_NAMES = {"ALL": "ALL", "ANE": "CPU_AND_NE", "GPU": "CPU_AND_GPU", "CPU": "CPU_ONLY"}


def _import_ct():
    # "Torch 2.x has not been tested with coremltools" 안내는 숨긴다 (torch 2.15 + coremltools 9.0 으로 변환 / 정확도 확인함)
    log = logging.getLogger("coremltools")
    level = log.level
    log.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import coremltools as ct
    finally:
        log.setLevel(level)
    return ct


def available() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        _import_ct()
    except ImportError:
        return False
    return True


def wanted() -> bool:
    """OMOK_BACKEND 에 따라 Core ML 을 쓸지. coreml 인데 못 쓰면 오류"""
    name = os.environ.get("OMOK_BACKEND", "auto").lower()
    if name not in ("auto", "coreml", "torch"):
        raise ValueError(f"OMOK_BACKEND 는 auto / coreml / torch 중 하나여야 합니다: {name}")
    if name == "coreml" and not available():
        raise RuntimeError("OMOK_BACKEND=coreml 이지만 Core ML 을 쓸 수 없습니다 (맥 + coremltools 필요)")
    return name == "coreml" or (name == "auto" and available())


def encode_np(config: dict, cells: np.ndarray, sides: np.ndarray) -> np.ndarray:
    """model.encode 의 numpy 판. cells: (n, 225) 실제 색 (흑 1 / 백 -1), sides: (n,) 둘 차례 → (n, C, 15, 15) float32"""
    n = len(sides)
    side = sides.astype(np.float32).reshape(n, 1)
    t = (cells.astype(np.float32) * side).reshape(n, N, N)  # +1 = 둘 차례
    planes = config["input_encoding"].get("planes")
    if planes is None:
        return t.reshape(n, 1, N, N)
    make = {"to_move": lambda: t > 0, "opponent": lambda: t < 0,
            "black_to_move": lambda: np.broadcast_to((side > 0).reshape(n, 1, 1), (n, N, N))}
    x = np.empty((n, len(planes), N, N), dtype=np.float32)
    for i, name in enumerate(planes):
        x[:, i] = make[name]()
    return x


class CoreMLModel:
    """묶음 크기 1 ~ max_batch 의 Core ML 모델. __call__(x) → (정책 logits (n, 225), 가치 logit (n,)) float32 numpy"""

    def __init__(self, torch_model, model_dir: str | Path, units: str | None = None, max_batch: int = 8) -> None:
        ct = _import_ct()
        self.config = torch_model.config
        self.units = (units or os.environ.get("OMOK_COREML_UNITS", "ALL")).upper()
        if self.units not in UNIT_NAMES:
            raise ValueError(f"OMOK_COREML_UNITS 는 {', '.join(UNIT_NAMES)} 중 하나여야 합니다: {self.units}")
        self.max_batch = max_batch
        weights = Path(model_dir) / "model_weights.pt"
        digest = hashlib.sha256(weights.read_bytes()).hexdigest()[:16]
        root = Path(os.environ.get("OMOK_COREML_CACHE", Path.home() / "Library" / "Caches" / "omok-ai" / "coreml"))
        self.cache = root / f"{digest}-ct{ct.__version__}"
        self.cache.mkdir(parents=True, exist_ok=True)
        unit = getattr(ct.ComputeUnit, UNIT_NAMES[self.units])
        cpu_model = None  # 변환할 때만 fp32 CPU 모델을 따로 불러온다 (넘겨받은 모델은 저정밀 / GPU 일 수 있음)
        self.models = {}
        for b in range(1, max_batch + 1):
            path = self.cache / f"b{b}.mlpackage"
            if not path.exists():
                if cpu_model is None:
                    print(f"Core ML 모델 변환 중 (처음 한 번, 묶음 1~{max_batch}): {self.cache}", flush=True)
                    from model_resnet import load_exported
                    cpu_model = load_exported(model_dir, "cpu")
                self._convert(ct, cpu_model, b, path)
            self.models[b] = ct.models.MLModel(str(path), compute_units=unit)
        self.lock = threading.Lock()  # MLModel.predict 를 여러 스레드가 동시에 부르지 않게

    @staticmethod
    def _convert(ct, cpu_model, b: int, path: Path) -> None:
        import torch
        shape = (b, *cpu_model.config["input_encoding"]["shape"])
        # torch.jit.trace 폐기 예정 경고, coremltools 의 진행 막대 (stderr) / 안내 로그는 숨긴다
        ct_log = logging.getLogger("coremltools")
        level = ct_log.level
        ct_log.setLevel(logging.ERROR)
        with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            with torch.inference_mode(False), torch.no_grad():
                traced = torch.jit.trace(cpu_model, torch.zeros(shape))
            ml = ct.convert(traced, inputs=[ct.TensorType(name="x", shape=shape, dtype=np.float32)],
                            outputs=[ct.TensorType(name="logits"), ct.TensorType(name="value")],
                            convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                            minimum_deployment_target=ct.target.macOS15)
        ct_log.setLevel(level)
        # 여러 프로세스 (arena_rapfi 의 worker) 가 동시에 만들 수 있어서 임시 폴더에 저장한 뒤 옮긴다
        tmp = Path(tempfile.mkdtemp(dir=path.parent)) / path.name
        ml.save(str(tmp))
        try:
            tmp.rename(path)
        except OSError:  # 다른 프로세스가 먼저 만들었음
            pass
        shutil.rmtree(tmp.parent, ignore_errors=True)

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(x)
        logits, values = [], []
        with self.lock:
            for i in range(0, n, self.max_batch):
                chunk = x[i:i + self.max_batch]
                r = self.models[len(chunk)].predict({"x": np.ascontiguousarray(chunk, dtype=np.float32)})
                logits.append(np.asarray(r["logits"], dtype=np.float32).reshape(len(chunk), N * N))
                values.append(np.asarray(r["value"], dtype=np.float32).reshape(len(chunk)))
        return np.concatenate(logits), np.concatenate(values)

    def evaluate(self, cells: np.ndarray, sides: np.ndarray) -> np.ndarray:
        """RustSearch.evaluate 형식: 판마다 [정책 logit 225 개, 가치 (-1 ~ 1)] (n, 226) float32"""
        logits, value = self(encode_np(self.config, cells, sides))
        return np.concatenate([logits, (2.0 / (1.0 + np.exp(-value)) - 1.0).reshape(-1, 1)], 1).astype(np.float32)
