"""PUCT 탐색 (알파제로식 MCTS): 정책/가치 모델로 트리를 넓히고, 규칙 엔진이 확정 승패를 잡는다.

역할 분담
- 모델: 후보 수의 우선순위(정책)와 그 판의 승률(가치). 어느 수가 좋은지는 방문 횟수로 정해진다.
- 규칙 엔진(omok_rules): 확정된 것만. 노드를 펼칠 때
  1) 둘 차례에게 5목 자리가 있으면 승리 확정
  2) 상대에게 5목 자리가 있으면 막는 수만 둘 수 있음 (둘 이상이거나 막을 자리가 흑 금수면 패배 확정)
  3) 둘 차례에게 VCF 가 있으면 승리 확정
  확정된 노드는 모델을 부르지 않고 ±1 을 올린다. 자식이 확정되면 부모로 전파한다 (MCTS-Solver):
  상대가 지는 자식이 하나라도 있으면 승리 확정, 그 수를 두면 상대가 이기는 자식은 후보에서 뺀다.
- 어떤 수가 상대 VCF 로 반박되면, 그 VCF 수순에 나오는 칸을 부모의 후보에 추가한다
  (모델 상위 후보에 없던 방어 수를 찾기 위해. 예전 "상대 VCF 차단" 단계가 하던 일을 트리 안에서 한다).

값의 방향: 노드의 값은 항상 "그 노드에서 둘 차례인 쪽" 기준 (+1 승, -1 패). 부모는 부호를 뒤집어 쓴다.

묶음 평가: 모델은 한 판씩 부르면 호출 비용이 대부분이라, 잎을 Search.BATCH 개 모아 한 번에 평가한다.
- 한 묶음 안에서 트리를 여러 번 내려간다. 내려가면서 지나간 수에 "가상 패배" (방문 +1, 값 -1) 를 걸어 두면
  다음 내려가기는 그 수를 덜 좋게 보고 다른 갈래로 간다. 평가가 끝나면 가상 패배를 실제 값으로 바꾼다.
- 규칙으로 확정되는 잎(5목 자리 / VCF)은 모델이 필요 없으니 바로 값을 올린다.
- 이미 평가를 기다리는 잎에 또 도착하면 (충돌) 그 내려가기는 버린다.
"""
from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import omok_rules as rules
import torch
import torch.nn.functional as F

from model import OmokCNN, encode, forward_checked, warn_nonfinite

N = 15
BLACK = 1
# 초반에는 후보 수를 "기존 돌에서 이 칸 수 이내(가로/세로/대각선 거리)" 로 제한한다.
# 모델은 돌이 한두 개뿐인 판이나 멀리 떨어진 돌이 있는 판을 거의 본 적이 없어서 (학습 기보에서 돌 7개 이상인 판의
# 정답 중 가장 가까운 돌에서 3칸 이상 떨어진 수는 0.1~0.3%), 그런 판의 정책/가치가 엉뚱하게 나온다.
# 제한이 없으면 탐색이 그 값을 믿고 구석에 두는 일이 생긴다.
NEAR_RADIUS = 2
# 위 제한은 초반(돌이 이 개수보다 적은 판)에만 건다. 그 뒤에는 판 전체가 후보다 (먼 곳의 공격 기회를 막지 않기 위해).
# 경계는 학습 데이터 기준: 승패 라벨이 있는 보드가 돌 6개 이하에서는 돌 수마다 수백 개 이하, 7개부터 수천 개.
NEAR_UNTIL_STONES = 7


def near_cells(board: list[int], radius: int = NEAR_RADIUS) -> set[int] | None:
    """초반 후보 제한: 돌에서 radius 칸 이내의 칸 (돌 있는 칸 포함).
    제한이 없는 판 (빈 판이거나 돌이 NEAR_UNTIL_STONES 개 이상) 이면 None"""
    if not 0 < N * N - board.count(0) < NEAR_UNTIL_STONES:
        return None
    out: set[int] = set()
    for p, v in enumerate(board):
        if v != 0:
            x0, y0 = p % N, p // N
            for y in range(max(0, y0 - radius), min(N, y0 + radius + 1)):
                out.update(range(y * N + max(0, x0 - radius), y * N + min(N, x0 + radius + 1)))
    return out or None


class Node:
    __slots__ = ("to_move", "proven", "win_move", "refutation", "forced", "pending", "v0", "forbidden",
                 "moves", "P", "Nc", "W", "dead", "children", "vct_checked")

    def __init__(self, to_move: int) -> None:
        self.to_move = to_move
        self.proven: int | None = None      # 둘 차례 기준 확정 결과: 1 승 / -1 패 / 0 무승부 / None 미확정
        self.win_move: int | None = None    # proven == 1 일 때 이기는 수
        self.refutation: list[int] = []     # VCF 로 승리 확정된 경우 그 수순의 칸들
        self.forced = False                 # 상대 5목 자리를 막는 수만 있는 노드 (모델을 부르지 않음)
        self.pending = False                # 규칙으로는 확정되지 않아 모델 평가를 기다리는 중 (후보/가치가 아직 없음)
        self.v0: float | None = None        # 모델 가치 (둘 차례 기준, -1 ~ 1)
        self.forbidden: set[int] = set()    # 흑 차례일 때 금수 칸
        self.vct_checked = False            # VCT 검사를 이미 했는지 (탐색이 자주 지나가는 노드만 한 번)
        self.moves: list[int] = []
        self.children: list[Node | None] = []

    def set_children(self, moves: list[int], priors: np.ndarray) -> None:
        k = len(moves)
        self.moves, self.children = moves, [None] * k
        self.P = priors                      # 사전 확률
        self.Nc = np.zeros(k)                # 자식별 방문 횟수
        self.W = np.zeros(k)                 # 자식별 값의 합 (이 노드의 둘 차례 기준)
        self.dead = np.zeros(k, bool)        # 그 수를 두면 상대 승리가 확정된 자식


@dataclass
class Result:
    move: int
    sims: int
    seconds: float
    winrate: float          # 고른 수를 뒀을 때 둘 차례인 쪽 승률 (0 ~ 1)
    share: float            # 고른 수의 방문 비율
    proven: int | None      # 루트 확정 결과 (둘 차례 기준)
    visits: dict[int, int]  # 수 → 방문 횟수
    winrates: dict[int, float] = field(default_factory=dict)  # 방문한 수 → 그 수를 뒀을 때 둘 차례인 쪽 승률 (0 ~ 1)


class Search:
    C_PUCT = 1.5           # 탐험 계수
    FPU_REDUCTION = 0.2    # 아직 안 가 본 자식의 초기 값 = 부모 값 - 이만큼
    TOP_K = 30             # 노드마다 모델 상위 몇 수까지 후보로 둘지
    VCF_NODES = 500        # 트리 안 VCF 탐색 노드 제한 (노드를 펼칠 때마다 부르므로 작게)
    VCF_SHALLOW_DEPTH = 4  # VCF 를 먼저 얕게 찾아 보는 깊이 (engine.AI.find_vcf 와 같은 이유)
    VISIT_FLOOR = 0.2      # 온도 > 0 일 때: 최다 방문 수의 이 비율 이상 방문한 수만 뽑기 후보
    MARGIN_VISITS = 0.05   # margin > 0 일 때: 최다 방문 수의 이 비율 이상 방문한 수만 뽑기 후보 (승률을 믿을 만큼은 본 수)
    LOSS_BLOCK_SLACK = 2   # 확정 패배 때: 최장 수순보다 이 수 (반 수 단위) 이내로 짧아도 상대 열린 삼을 막는 수를 먼저 고름
    # 모델을 한 번 부를 때 묶어서 평가할 잎의 수. 크게 잡을수록 초당 탐색 횟수는 늘지만 (1 → 8 에서 2.2~2.5배,
    # 8 → 32 는 +10~25% 뿐), 한 묶음 안의 내려가기는 서로의 결과를 모르고 가므로 탐색 한 번의 질은 떨어진다.
    # 같은 시간 대국 (0.5초/수, 20판씩): 8 vs 1 = 12:8, 32 vs 1 = 13:6 (1무), 32 vs 8 = 8:12
    BATCH = 8
    # 트리 안 VCT: 노드마다 부르기엔 비싸서 (실패하는 탐색도 노드 제한까지 돌아 수 ms), 방문이 VCT_VISITS 번 이상 쌓인
    # 노드 (= 탐색이 진지하게 보는 갈래) 에서만 한 번 검사한다. 찾으면 그 노드는 둘 차례의 승리로 확정 (VCF 와 같은 처리)
    VCT_VISITS = 16       # 8 이면 수당 +50% 시간, 16 이면 +30% (1600회 기준, 실제 대국 국면 40개)
    VCT_NODES = 6_000      # 트리 안 VCT 노드 제한 (VCT + 내부 VCF 합). 3,000 → 6,000: 15x192 xhigh 2,000회 기준 수당 +30 ms 정도
    VCT_VCF_DEPTH = 8      # 트리 안 VCT 가 부르는 VCF 깊이
    MAX_COLLISIONS = 3     # 한 묶음에서 충돌(이미 평가 대기 중인 잎에 도착)이 이만큼 나면 그만 모으고 평가

    def __init__(self, model: OmokCNN, device: torch.device) -> None:
        if model.value_head is None:
            raise ValueError("탐색에는 가치 헤드가 있는 모델(config v2)이 필요합니다")
        self.model, self.device = model, device
        self.board: list[int] = []
        self.expanded = 0
        self.vcf_depth = 20  # VCF 를 공격 수 몇 개까지 볼지 (20 = 끝까지, 0 = 안 봄). 난이도를 낮출 때 줄인다 (engine.AI.LEVELS)
        self.vct_depth = 0   # 트리 안 VCT 의 자유 위협 수 (0 = 안 봄). engine.AI.vct_depth 를 따른다
        self.vct_calls = self.vct_hits = 0  # 마지막 run 의 트리 안 VCT 호출 / 찾은 횟수
        # Core ML 백엔드 (coreml_backend.CoreMLModel, engine.AI 가 맥에서 넣음). 있으면 RustSearch.evaluate 가 이것으로 평가한다
        self.coreml = None
        self.coreml_fallbacks = 0  # Core ML 출력에 inf/nan 이 나와 torch 로 다시 계산한 묶음 수

    # ── 모델 / 규칙 ──
    @torch.inference_mode()
    def nn_batch(self, boards: list[list[int]], sides: list[int]) -> list[tuple[list[int], np.ndarray, float, set[int]]]:
        """판 여러 개 (각각 sides[i] 차례) 를 한 번에 평가.
        판마다 (모델 상위 합법 수, 그 사전 확률(합 1), 가치 -1~1, 흑 금수 칸)"""
        n, k, dev = len(boards), self.TOP_K, self.device
        side = torch.tensor(sides, dtype=torch.float32, device=dev).view(n, 1)
        t = torch.from_numpy(np.array(boards, dtype=np.float32)).to(dev) * side  # +1 = 둘 차례
        logits, value = forward_checked(self.model, encode(self.model.config, t.view(n, N, N), side.view(n) > 0))
        stone = t != 0
        illegal = stone
        # 초반: 기존 돌에서 NEAR_RADIUS 칸 이내만 (near_cells 와 같은 규칙)
        early = [0 < N * N - b.count(0) < NEAR_UNTIL_STONES for b in boards]
        if any(early):
            near = F.max_pool2d(stone.view(n, 1, N, N).float(), 2 * NEAR_RADIUS + 1, 1, NEAR_RADIUS).view(n, -1) > 0
            illegal = stone | (torch.tensor(early, device=dev).view(n, 1) & ~near)
        forbidden = [{y * N + x for x, y in rules.forbidden_points(b)} if me == BLACK else set()
                     for b, me in zip(boards, sides)]
        rows = [i for i, f in enumerate(forbidden) for _ in f]
        if rows:
            illegal[rows, [p for f in forbidden for p in f]] = True
        top = logits.float().masked_fill(illegal, float("-inf")).softmax(1).topk(k, dim=1)
        out = torch.cat([top.values, top.indices.float(), value.float().sigmoid().view(n, 1)], 1).tolist()  # GPU → CPU 한 번만
        res = []
        for row, f in zip(out, forbidden):
            moves = [int(i) for i, p in zip(row[k:2 * k], row[:k]) if p > 0]  # 둘 수 있는 칸이 k 개보다 적으면 확률 0 (또는 nan)
            priors = np.array(row[:len(moves)])
            res.append((moves, priors / priors.sum() if moves else priors, row[-1] * 2 - 1, f))
        return res

    def vcf(self, me: int) -> list[tuple[int, int]] | None:
        b, depth = self.board, self.vcf_depth
        if depth <= 0:
            return None
        shallow = min(self.VCF_SHALLOW_DEPTH, depth)
        seq = rules.find_vcf(b, me, max_depth=shallow, max_nodes=self.VCF_NODES)
        if seq or depth <= shallow:
            return seq
        return rules.find_vcf(b, me, max_depth=depth, max_nodes=self.VCF_NODES)

    def expand_rules(self, me: int) -> Node:
        """현재 판(me 차례)의 노드를 규칙만으로 만든다. 확정이면 proven, 강제 수면 forced,
        둘 다 아니면 pending (모델 평가가 필요 — fill 로 채운다)"""
        b, node = self.board, Node(me)
        self.expanded += 1
        mine = rules.win_points(b, me)
        if mine:
            node.proven, node.win_move = 1, mine[0][1] * N + mine[0][0]
            return node
        theirs = rules.win_points(b, -me)
        if theirs:
            blocks = [y * N + x for x, y in theirs]
            if me == BLACK:  # 막을 자리가 금수면 막을 수 없음
                legal = []
                for p in blocks:
                    b[p] = BLACK
                    if not rules.is_forbidden(b, p % N, p // N):
                        legal.append(p)
                    b[p] = 0
                blocks = legal
            if len(theirs) >= 2 or not blocks:
                node.proven = -1
            else:
                node.forced = True
                node.set_children(blocks, np.ones(1))
            return node
        seq = self.vcf(me)
        if seq:
            node.proven, node.win_move = 1, seq[0][1] * N + seq[0][0]
            node.refutation = [y * N + x for x, y in seq]
            return node
        node.pending = True
        return node

    @staticmethod
    def fill(node: Node, moves: list[int], priors: np.ndarray, v0: float, forbidden: set[int]) -> None:
        """pending 노드에 모델 평가 결과를 채운다"""
        node.pending, node.v0, node.forbidden = False, v0, forbidden
        if not moves:
            node.proven = 0  # 둘 곳이 없음
        else:
            node.set_children(moves, priors)

    def expand(self, me: int) -> Node:
        """현재 판(me 차례)의 노드를 만든다 (규칙 + 필요하면 모델 한 번). 루트용"""
        node = self.expand_rules(me)
        if node.pending:
            self.fill(node, *self.nn_batch([self.board], [me])[0])
        return node

    # ── 트리 ──
    def select(self, node: Node) -> int:
        n = node.Nc.sum()
        if node.v0 is not None:  # 모델 가치도 방문 한 번으로 쳐서 평균
            q_node = (node.v0 + node.W.sum()) / (n + 1)
        else:
            q_node = node.W.sum() / n if n else 0.0
        q = np.where(node.Nc > 0, node.W / np.maximum(node.Nc, 1), q_node - self.FPU_REDUCTION)
        score = q + self.C_PUCT * node.P * math.sqrt(n + 1) / (1 + node.Nc)
        score[node.dead] = -np.inf
        return int(score.argmax())

    def add_candidates(self, node: Node, cells: list[int]) -> None:
        """상대 VCF 수순의 칸을 node 의 후보로 추가 (이미 있거나 둘 수 없는 칸 제외). 사전 확률은 기존 최솟값"""
        have = set(node.moves)
        new = [p for p in dict.fromkeys(cells) if p not in have and p not in node.forbidden and self.board[p] == 0]
        if not new:
            return
        k = len(new)
        node.moves += new
        node.children += [None] * k
        node.P = np.append(node.P, np.full(k, node.P.min()))
        node.Nc, node.W = np.append(node.Nc, np.zeros(k)), np.append(node.W, np.zeros(k))
        node.dead = np.append(node.dead, np.zeros(k, bool))

    def descend(self, root: Node) -> tuple[list[tuple[Node, int]], Node | None]:
        """루트에서 잎까지 한 번 내려간다. 지나간 수마다 가상 패배를 건다. self.board 는 잎의 판이 된 채로 돌아온다
        (부르는 쪽이 필요한 것을 꺼낸 뒤 undo 로 되돌린다).
        반환: (지나간 (노드, 자식 번호) 들, 도착한 노드). 도착한 노드는 pending (모델 평가 필요) 이거나 proven.
        이미 평가 대기 중인 잎에 닿으면 (충돌) 도착한 노드 대신 None"""
        b, path, node = self.board, [], root
        while node.proven is None and not node.pending:
            if path and self.vct_depth > 0 and not node.vct_checked and not node.forced and node.Nc.sum() >= self.VCT_VISITS:
                node.vct_checked = True
                self.vct_calls += 1
                seq = rules.find_vct(b, node.to_move, self.vct_depth, self.VCT_NODES, self.VCT_VCF_DEPTH)
                if seq:  # 둘 차례의 승리 확정. 부모의 후보에 그 수순의 칸을 더한다 (상대 VCF 반박과 같은 처리)
                    self.vct_hits += 1
                    node.proven, node.win_move = 1, seq[0][1] * N + seq[0][0]
                    node.refutation = [y * N + x for x, y in seq]
                    parent, k = path[-1]
                    if not parent.forced:
                        mv = parent.moves[k]
                        b[mv] = 0
                        self.add_candidates(parent, node.refutation)
                        b[mv] = parent.to_move
                    break
            k = self.select(node)
            mv = node.moves[k]
            child = node.children[k]
            if child is not None and child.pending:
                return path, None
            path.append((node, k))
            node.Nc[k] += 1  # 가상 패배: 이번 묶음의 다음 내려가기가 다른 갈래로 가게
            node.W[k] -= 1
            if child is None:
                b[mv] = node.to_move
                child = node.children[k] = self.expand_rules(-node.to_move)
                if child.refutation and not node.forced:  # 이 수는 상대 VCF 로 반박됨 → 그 수순의 칸을 후보로
                    b[mv] = 0
                    self.add_candidates(node, child.refutation)
                    b[mv] = node.to_move
            else:
                b[mv] = node.to_move
            node = child  # 확정/강제 노드는 계속 진행, 평가가 필요한 새 노드에서 멈춤
        return path, node

    def undo(self, path: list[tuple[Node, int]]) -> None:
        for parent, k in path:
            self.board[parent.moves[k]] = 0

    @staticmethod
    def backup(path: list[tuple[Node, int]], v: float) -> None:
        """잎의 값 v (잎에서 둘 차례 기준) 를 루트까지 올린다. 가상 패배를 실제 값으로 바꾸고, 확정 결과를 전파"""
        for parent, k in reversed(path):
            v = -v  # 부모(둘 차례) 기준
            parent.W[k] += 1 + v  # 방문 횟수는 내려갈 때 이미 올렸다
            child = parent.children[k]
            if parent.proven is None and child.proven is not None:
                if child.proven == -1:  # 이 수를 두면 상대 패배 확정
                    parent.proven, parent.win_move = 1, parent.moves[k]
                elif child.proven == 1 and not parent.dead[k]:
                    parent.dead[k] = True
                    if parent.dead.all():
                        # 강제 노드면 엄밀한 패배 확정. 모델 노드면 "살펴본 후보 전부가 확정 패배" 라는 뜻
                        # (상위 TOP_K + VCF 방어 칸만 본 것이지만, 탐색에서는 패배로 취급한다)
                        parent.proven = -1
            if parent.proven is not None:
                v = float(parent.proven)

    def simulate_batch(self, root: Node, n: int) -> int:
        """잎을 최대 n 개 모아 한 번에 평가하고 값을 올린다. 반환: 끝낸 시뮬레이션 수"""
        waiting: list[tuple[list[tuple[Node, int]], Node]] = []
        boards: list[list[int]] = []
        dropped: list[list[tuple[Node, int]]] = []
        done = 0
        while done + len(waiting) < n and len(dropped) < self.MAX_COLLISIONS and root.proven is None:
            path, leaf = self.descend(root)
            if leaf is None:  # 충돌: 가상 패배는 묶음이 끝날 때까지 남겨 둔다 (바로 풀면 같은 길로 또 온다)
                dropped.append(path)
            elif leaf.pending:
                waiting.append((path, leaf))
                boards.append(list(self.board))
            else:  # 규칙으로 확정된 잎
                self.backup(path, float(leaf.proven))
                done += 1
            self.undo(path)
        if waiting:
            evals = self.nn_batch(boards, [leaf.to_move for _, leaf in waiting])
            for (path, leaf), ev in zip(waiting, evals):
                self.fill(leaf, *ev)
                self.backup(path, float(leaf.proven) if leaf.proven is not None else leaf.v0)
            done += len(waiting)
        for path in dropped:  # 버린 내려가기의 가상 패배 되돌리기
            for parent, k in path:
                parent.Nc[k] -= 1
                parent.W[k] += 1
        return done

    def run(self, board: list[int], to_move: int, time_limit: float, max_sims: int = 1_000_000,
            temperature: float = 0.0, rng: random.Random | None = None,
            progress: Callable[[dict[int, int]], None] | None = None, progress_every: float = 0.1,
            margin: float = 0.0) -> Result:
        """board (실제 색, 길이 225) 에서 to_move 차례의 수를 고른다. time_limit 초 또는 max_sims 회까지 탐색.
        progress 를 주면 탐색 중 progress_every 초마다 지금까지의 {수: 방문 횟수} 를 넘긴다 (화면 표시용)
        margin > 0 (난이도 낮추기): 최다 방문 수와 승률 차이가 margin (0 ~ 1) 이내인 수 중 하나를 고르게 뽑는다 (온도 대신)"""
        t0 = t_shown = time.perf_counter()
        self.board, self.expanded = list(board), 0
        self.vct_calls = self.vct_hits = 0
        root = self.expand(to_move)
        sims = 0
        if len(root.moves) == 1:  # 둘 수가 하나뿐 (상대 사 막기): 승률만 잠깐 본다
            time_limit = min(time_limit, 0.1)
        while root.proven is None and sims < max_sims and time.perf_counter() - t0 < time_limit:
            sims += self.simulate_batch(root, min(self.BATCH, max_sims - sims))
            if progress is not None and time.perf_counter() - t_shown >= progress_every:
                t_shown = time.perf_counter()
                progress({m: int(n) for m, n in zip(root.moves, root.Nc) if n > 0})
        seconds = time.perf_counter() - t0
        memo: dict[int, int] = {}
        if not root.moves:  # 펼치기 전에 확정: 자식 통계가 없음
            return self.pick(to_move, sims, seconds, temperature, rng, margin, root.proven, root.win_move, root.v0,
                             [], [], [], [], [], list)
        return self.pick(to_move, sims, seconds, temperature, rng, margin, root.proven, root.win_move, root.v0,
                         root.moves, root.P, root.Nc, root.W, root.dead,
                         lambda: [self.loss_length(c, memo) if c is not None else 0 for c in root.children])

    def pick(self, to_move: int, sims: int, seconds: float, temperature: float, rng: random.Random | None,
             margin: float, proven: int | None, win_move: int | None, v0: float | None, moves: list[int],
             P, Nc, W, dead, loss_lengths: Callable[[], list[int]]) -> Result:
        """탐색이 끝난 루트 통계로 둘 수를 고른다 (Search / RustSearch 공용).
        P, Nc, W, dead: 루트 자식별 사전 확률 / 방문 횟수 / 값의 합 / 확정 패배 여부. loss_lengths: 자식별 확정 수순 길이 (필요할 때만 부름)"""
        if not moves:  # 펼치기 전에 확정 (5목 자리 / VCF / 못 막는 사 / 둘 곳 없음)
            if win_move is not None:
                move = win_move
            elif proven == -1:  # 상대 5목 자리가 둘 이상 (또는 막을 자리가 금수): 그래도 막을 수 있는 자리는 막는다
                move = self.block_any(to_move)
            else:
                move = self.any_legal(to_move)
            return Result(move, sims, seconds, (proven + 1) / 2, 1.0, proven, {})
        visits = {m: int(n) for m, n in zip(moves, Nc)}
        if proven == 1:
            k = moves.index(win_move)
        elif proven == -1:
            # 확정 패배: 후보가 전부 dead 라 방문 수가 다 같아서, 온도 / margin 뽑기를 하면 아무 후보나 (귀퉁이 수 포함) 나온다.
            # 대신 상대 승리 수순이 가장 긴 수 (최대한 버티는 수), 같으면 모델 사전 확률이 높은 수를 결정적으로 고른다.
            # 단 사람 상대로는 먼 VCF 보다 눈에 보이는 열린 삼이 실제로 무섭다: 최장 수순보다 LOSS_BLOCK_SLACK 수 이내로
            # 짧은 수 중에 상대의 열린 삼 (두면 열린 사 / 사사가 되는 자리) 을 더 많이 없애는 수가 있으면 그 수를 먼저 고른다
            lens = loss_lengths()
            best = max(lens)
            near = [j for j in range(len(moves)) if lens[j] >= best - self.LOSS_BLOCK_SLACK]
            left = self.open_threats_left(to_move, [moves[j] for j in near])
            k = max(near, key=lambda j: (-left[moves[j]], lens[j], P[j]))
        else:
            live = [k for k in range(len(moves)) if not dead[k] and Nc[k] > 0] or list(range(len(moves)))
            q = lambda k: W[k] / max(Nc[k], 1)
            k = max(live, key=lambda k: (Nc[k], q(k)))
            if margin > 0 and len(live) > 1:  # q 는 -1 ~ 1 이라 승률 차이 margin = q 차이 2 × margin
                floor = max(2.0, self.MARGIN_VISITS * Nc[k])
                cands = [j for j in live if Nc[j] >= floor and q(j) >= q(k) - 2 * margin]
                k = (rng or random).choice(cands or [k])
            elif temperature > 0 and len(live) > 1:
                cands = [j for j in live if Nc[j] >= self.VISIT_FLOOR * Nc[k]]
                weights = [Nc[j] ** (1.0 / temperature) for j in cands]
                k = (rng or random).choices(cands, weights=weights)[0]
        total = max(sum(Nc), 1)
        if proven is not None:
            winrate = (proven + 1) / 2
        else:
            winrate = (W[k] / Nc[k] + 1) / 2 if Nc[k] > 0 else ((v0 or 0.0) + 1) / 2
        winrates = {m: 0.0 if dead[j] else float((W[j] / Nc[j] + 1) / 2)
                    for j, m in enumerate(moves) if Nc[j] > 0}
        return Result(moves[k], sims, seconds, float(winrate), float(Nc[k] / total), proven, visits, winrates)

    def open_threats_left(self, to_move: int, cands: list[int]) -> dict[int, int]:
        """cands 의 각 수를 둔 뒤 상대에게 남는 "열린 삼" 자리 수. 열린 삼 자리 = 상대가 두면 5목 자리가 둘 이상
        생기는 칸 (열린 사 / 사사, 흑이면 금수 제외). 내 돌은 상대 위협을 늘리지 못하므로 지금 판의 자리만 다시 본다"""
        b, opp = self.board, -to_move

        def is_threat(p: int) -> bool:
            if b[p] != 0:
                return False
            b[p] = opp
            ok = len(rules.win_points(b, opp)) >= 2 and not (opp == BLACK and rules.is_forbidden(b, p % N, p // N))
            b[p] = 0
            return ok

        threats = [p for p in range(N * N) if is_threat(p)]
        out = {}
        for m in cands:
            if not threats:
                out[m] = 0
                continue
            b[m] = to_move
            out[m] = sum(is_threat(p) for p in threats)
            b[m] = 0
        return out

    def any_legal(self, to_move: int) -> int:
        """확정 패배 등으로 후보가 없을 때: 모델 1순위 합법 수"""
        moves = self.nn_batch([self.board], [to_move])[0][0]
        if not moves:  # 둘 수 있는 칸이 없음 (흑이면 남은 빈칸이 전부 금수). engine.Game 은 이 판을 무승부로 끝낸다
            raise ValueError("둘 수 있는 칸이 없습니다 (남은 빈칸이 전부 금수)")
        return moves[0]

    def block_any(self, to_move: int) -> int:
        """상대 5목 자리 중 둘 수 있는 첫 칸 (흑이면 금수 제외). 없으면 모델 1순위 합법 수"""
        b = self.board
        for x, y in rules.win_points(b, -to_move):
            p = y * N + x
            if to_move == BLACK:
                b[p] = BLACK
                bad = rules.is_forbidden(b, x, y)
                b[p] = 0
                if bad:
                    continue
            return p
        return self.any_legal(to_move)

    @classmethod
    def loss_length(cls, node: Node, memo: dict[int, int]) -> int:
        """확정된 노드에서 게임이 끝날 때까지의 수 (반 수 단위, 확정 수순 기준). 미확정이면 0.
        proven == 1 (둘 차례가 이김): 바로 5목 1, VCF 면 그 수순 길이, 트리에서 증명됐으면 1 + 이기는 수 뒤 노드.
        proven == -1 (둘 차례가 짐): 가장 오래 버티는 자식 기준 1 + 그 자식 (자식이 없으면 2: 아무 수 뒤 상대 5목)"""
        key = id(node)
        if key in memo:
            return memo[key]
        memo[key] = 0  # 순환 방지 (트리라 없어야 하지만)
        if node.proven == 1:
            if node.refutation:
                n = len(node.refutation)
            elif node.win_move is not None and node.win_move in node.moves:
                child = node.children[node.moves.index(node.win_move)]
                n = 1 + cls.loss_length(child, memo) if child is not None and child.proven == -1 else 1
            else:
                n = 1
        elif node.proven == -1:
            lens = [cls.loss_length(c, memo) for c in node.children if c is not None and c.proven == 1]
            n = 1 + max(lens) if lens else 2
        else:
            n = 0
        memo[key] = n
        return n


class RustSearch(Search):
    """Search 와 같은 탐색을 Rust (omok_rules.Mcts) 로 돌린다. 트리 / 규칙 / VCF / VCT / MCTS-Solver / 정책 마스킹은 Rust,
    여기서는 신경망 평가 (evaluate) 와 마지막 수 고르기 (Search.pick, 난수) 만 한다.
    신경망 평가는 self.coreml 이 있으면 Core ML (맥의 Neural Engine, coreml_backend.py), 없으면 torch 모델.
    모델과의 약속: evaluate 가 판마다 "정책 logit 225 개 + 가치 (-1 ~ 1)" 를 둘 차례 기준으로 돌려주면 된다
    (모델 구조 / 입력 인코딩이 바뀌면 evaluate 만 고친다). 설정값은 Search 의 상수를 그대로 넘긴다"""

    @torch.inference_mode()
    def evaluate(self, boards: bytes, sides: list[int]) -> bytes:
        """boards: 판마다 225 바이트 (int8 실제 색), sides: 판마다 둘 차례 → 판마다 float32 226 개를 이은 bytes"""
        n, dev = len(sides), self.device
        if n == 0:
            return b""
        if self.coreml is not None:
            arr = self.coreml.evaluate(np.frombuffer(boards, dtype=np.int8).reshape(n, N * N), np.asarray(sides))
            if np.isfinite(arr).all():
                return arr.tobytes()
            if not self.coreml_fallbacks:
                print("경고: Core ML 출력에 inf/nan 이 있어 그 묶음을 torch 로 다시 계산했습니다 (이후에는 coreml_fallbacks 에만 셈)",
                      flush=True)
            self.coreml_fallbacks += 1
        side = torch.tensor(sides, dtype=torch.float32, device=dev).view(n, 1)
        cells = torch.from_numpy(np.frombuffer(boards, dtype=np.int8).copy()).to(dev)
        t = cells.view(n, N * N).float() * side  # +1 = 둘 차례
        x = encode(self.model.config, t.view(n, N, N), side.view(n) > 0)
        logits, value = self.model(x)  # 저정밀 (model.set_precision) 이어도 출력은 float32
        out = torch.cat([logits.float().view(n, N * N), value.float().sigmoid().view(n, 1) * 2 - 1], 1)
        arr = out.cpu().numpy()  # GPU → CPU 한 번만
        if not np.isfinite(arr).all():  # fp16 등에서 넘침: 그 판만 fp32 사본으로 다시 계산
            bad = np.nonzero(~np.isfinite(arr).all(1))[0]
            fb = getattr(self.model, "fp32_fallback", None)
            if fb is None:
                raise FloatingPointError(f"모델 출력에 inf/nan 이 있습니다 (판 {len(bad)}/{n} 개)")
            warn_nonfinite(self.model, len(bad), n)
            idx = torch.from_numpy(bad).to(dev)
            l2, v2 = fb(x[idx].float())
            arr[bad] = torch.cat([l2.float().view(-1, N * N), v2.float().sigmoid().view(-1, 1) * 2 - 1], 1).cpu().numpy()
        return arr.tobytes()

    def run(self, board: list[int], to_move: int, time_limit: float, max_sims: int = 1_000_000,
            temperature: float = 0.0, rng: random.Random | None = None,
            progress: Callable[[dict[int, int]], None] | None = None, progress_every: float = 0.1,
            margin: float = 0.0) -> Result:
        t0 = t_shown = time.perf_counter()
        self.board = list(board)
        tree = rules.Mcts(board, to_move, c_puct=self.C_PUCT, fpu_reduction=self.FPU_REDUCTION, top_k=self.TOP_K,
                          vcf_nodes=self.VCF_NODES, vcf_shallow_depth=self.VCF_SHALLOW_DEPTH, vcf_depth=self.vcf_depth,
                          vct_depth=self.vct_depth, vct_visits=float(self.VCT_VISITS), vct_nodes=self.VCT_NODES,
                          vct_vcf_depth=self.VCT_VCF_DEPTH, max_collisions=self.MAX_COLLISIONS,
                          near_radius=NEAR_RADIUS, near_until_stones=NEAR_UNTIL_STONES)
        if tree.root_pending:
            tree.feed(self.evaluate(*tree.select(1)))
        sims = 0
        if len(tree.root_stats()["moves"]) == 1:  # 둘 수가 하나뿐 (상대 사 막기): 승률만 잠깐 본다
            time_limit = min(time_limit, 0.1)
        while tree.root_proven is None and sims < max_sims and time.perf_counter() - t0 < time_limit:
            boards, sides = tree.select(min(self.BATCH, max_sims - sims))
            sims += tree.feed(self.evaluate(boards, sides))
            if progress is not None and time.perf_counter() - t_shown >= progress_every:
                t_shown = time.perf_counter()
                progress(dict(tree.root_visits()))
        seconds = time.perf_counter() - t0
        self.expanded, self.vct_calls, self.vct_hits = tree.expanded, tree.vct_calls, tree.vct_hits
        self.timings = tree.timings  # Rust 쪽 시간 (측정용)
        st = tree.root_stats()
        return self.pick(to_move, sims, seconds, temperature, rng, margin, st["proven"], st["win_move"], st["v0"],
                         st["moves"], st["priors"], st["visits"], st["values"], st["dead"], tree.loss_lengths)
