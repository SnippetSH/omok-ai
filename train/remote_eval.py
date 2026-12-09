"""여러 프로세스의 신경망 평가를 GPU 프로세스 하나에 모아 한 번에 계산한다 (공유 추론 서버).

왜: selfplay.py / arena.py 는 워커마다 모델을 GPU 에 따로 올리고, 탐색이 한 번에 8판 (search.Search.BATCH) 씩만 평가한다.
워커를 늘려도 작은 묶음들이 GPU 를 번갈아 쓸 뿐이라 처리량이 그대로였다 (RTX 5070, 15x192, 자가대국 분당 국면:
워커 4 = 616, 8 = 624). 여기서는 서버가 그때 와 있는 요청을 전부 모아 한 묶음으로 계산하므로, 워커가 많을수록 묶음이 커진다.
워커는 CUDA 를 쓰지 않으니 워커마다 드는 GPU 메모리 / CUDA 컨텍스트 램도 없어진다.

구조
- EvalServer: 모델을 GPU 에 올린 프로세스 하나. 요청 큐 하나 (모든 클라이언트 공용) 와 클라이언트마다 응답 큐 하나.
  요청이 오면 큐에 쌓여 있는 요청을 max_boards 판까지 더 꺼내 한 번에 forward 하고, 결과를 나눠 돌려준다.
- RemoteModel: 워커 쪽에서 모델 자리에 끼우는 대리 객체. model(x) 를 부르면 x (모델 입력) 를 서버로 보내고 (logits, value) 를 받는다.
  engine.AI / search.RustSearch / model.predict 는 model(x) 만 부르므로 코드를 고치지 않는다 (attach 참고).
  입력 평면은 0 / ±1 이라 int8 로 보낸다. 출력은 float32 (서버의 정밀도는 model.pick_dtype: CUDA 면 bf16, 넘치면 fp32 로 다시 계산).

사용 (selfplay.py 가 이렇게 쓴다)
    server = EvalServer(model_dir, clients=workers + 1)   # 시작. 클라이언트 번호 0 .. clients-1
    ... 워커 i 에서: ai = AI(model_dir); attach(ai, server.client(i))
    server.close()                                         # 묶음 통계를 돌려준다
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import time
from pathlib import Path

import numpy as np
import torch

N = 15


def _serve(model_dir: str, req_q, resp_qs, max_boards: int, ready, stats_q) -> None:
    from model import forward_checked, pick_device, pick_dtype, set_precision
    from model_resnet import load_exported

    dev = pick_device()
    model = set_precision(load_exported(Path(model_dir), dev), pick_dtype(dev))
    model.eval()
    ready.set()
    batches = boards_total = 0
    busy = 0.0
    t_start = time.perf_counter()
    stop = False
    with torch.inference_mode():
        while not stop:
            item = req_q.get()
            if item is None:
                break
            items, n = [item], item[1]
            while n < max_boards:
                try:
                    it = req_q.get_nowait()
                except queue.Empty:
                    break
                if it is None:
                    stop = True
                    break
                items.append(it)
                n += it[1]
            t0 = time.perf_counter()
            shape = items[0][2]
            x = np.concatenate([np.frombuffer(it[3], dtype=np.int8).reshape(it[1], *shape) for it in items])
            xt = torch.from_numpy(x).to(dev, non_blocking=True).float()
            logits, value = forward_checked(model, xt)
            out = torch.cat([logits.float().view(n, N * N), value.float().view(n, 1)], 1).cpu().numpy()
            busy += time.perf_counter() - t0
            at = 0
            for cid, k, _, _ in items:
                resp_qs[cid].put(out[at:at + k].tobytes())
                at += k
            batches += 1
            boards_total += n
    stats_q.put({"batches": batches, "boards": boards_total, "busy": busy, "seconds": time.perf_counter() - t_start,
                 "device": str(dev), "dtype": str(model.infer_dtype).removeprefix("torch.")})


class EvalServer:
    def __init__(self, model_dir: str | Path, clients: int, max_boards: int = 1024, ctx=None) -> None:
        # 서버는 항상 spawn 으로 띄운다: 부모가 CUDA 를 한 번이라도 건드렸으면 (torch.cuda.is_available 포함) fork 한 자식은
        # CUDA 를 못 쓴다. 큐도 같은 방식으로 만들어 워커 풀 (fork / spawn 어느 쪽이든) 에 인자로 넘긴다
        ctx = ctx or mp.get_context("spawn")
        self.req_q = ctx.Queue()
        self.resp_qs = [ctx.Queue() for _ in range(clients)]
        self._stats_q = ctx.Queue()
        ready = ctx.Event()
        self.proc = ctx.Process(target=_serve, args=(str(Path(model_dir).resolve()), self.req_q, self.resp_qs, max_boards,
                                                     ready, self._stats_q), daemon=True)
        self.proc.start()
        while not ready.wait(1.0):
            if not self.proc.is_alive():
                raise RuntimeError(f"추론 서버가 시작하다 죽었습니다 (exit {self.proc.exitcode})")

    def client(self, cid: int) -> tuple:
        """워커에 넘길 연결 정보 (프로세스를 만들 때 인자로 넘겨야 한다: mp 큐는 상속으로만 건넬 수 있음)"""
        return (cid, self.req_q, self.resp_qs[cid])

    def close(self) -> dict:
        self.req_q.put(None)
        try:
            stats = self._stats_q.get(timeout=30)
        except queue.Empty:
            stats = {}
        self.proc.join(10)
        if self.proc.is_alive():
            self.proc.terminate()
        return stats


class RemoteModel:
    """모델 대신 끼우는 대리 객체. model(x) → (logits (B, 225) float32, value (B, 1) float32), CPU 텐서"""

    def __init__(self, real: torch.nn.Module, client: tuple) -> None:
        self.cid, self.req_q, self.resp_q = client
        self.config = real.config
        self.value_head = real.value_head
        self.infer_dtype = torch.float32   # 대리 객체 쪽에서는 변환 없음 (정밀도는 서버가 정한다)
        self.fp32_fallback = None          # 넘침 처리도 서버가 한다 (forward_checked)
        self._param = torch.zeros(1)       # model.predict 가 장치를 알려고 parameters() 를 본다 → CPU
        self.calls = self.boards = 0

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = x.shape[0]
        self.req_q.put((self.cid, n, tuple(x.shape[1:]), x.to(torch.int8).contiguous().numpy().tobytes()))
        arr = np.frombuffer(self.resp_q.get(), dtype=np.float32).reshape(n, N * N + 1)
        self.calls += 1
        self.boards += n
        out = torch.from_numpy(arr.copy())
        return out[:, :N * N], out[:, N * N:]

    def eval(self) -> "RemoteModel":
        return self

    def parameters(self):
        yield self._param


def attach(ai, client: tuple) -> None:
    """engine.AI 의 모델을 원격 모델로 바꾼다 (탐색 포함). AI 는 CPU 로 만들어 둔다 (OMOK_DEVICE=cpu, 워커가 CUDA 를 안 쓰게)"""
    remote = RemoteModel(ai.model, client)
    cpu = torch.device("cpu")
    ai.model, ai.device = remote, cpu
    if ai.search is not None:
        ai.search.model, ai.search.device = remote, cpu
        ai.search.coreml = None
    ai.backend = "remote"
