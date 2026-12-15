"""대국 엔진: 판 상태(Game) 와 수를 고르는 AI. GUI(play_gui.py) 와 대국 평가(arena.py) 가 같이 쓴다 (Qt 의존성 없음).

- 규칙: omok_rules (렌주, 거짓 금수 미적용). 흑은 정확히 5목, 백은 5목 이상 승리. 흑 금수: 장목 / 4-4 / 3-3
- AI: 빈 판이면 중앙. 그 외에는 아래 순서 (AI 가 흑이면 금수 칸 제외)
  1) 5목 완성  2) 상대 5목 자리 막기  3) 내 VCF 첫 수   ← 여기까지는 확정된 수라 항상 같은 수를 둔다
  (vct_depth > 0 이면 3-1) 내 VCT 첫 수, 그리고 탐색이 고른 수 뒤 상대 VCT 가 생기면 방문 순 다른 후보로 바꾼다)
  그다음은 설정에 따라
  - use_mcts (가치 헤드가 있는 모델만): search.py 의 PUCT 탐색으로 고른다. 온도는 방문 횟수에 적용
  - 아니면  4) 상대 VCF 가 있으면 모델 상위 후보 중 상대 VCF 를 없애는 수  5) 모델 수
     (4 에서 사(四)로 한 수 미루기만 하는 수는 제외: 상대가 막은 뒤에도 막을 수 있어야 안전한 수로 본다)
     4, 5 는 온도에 따라 모델 확률로 뽑는다 (0 = 항상 1순위. 상위 TOP_K 개, 누적 확률 TOP_P 안에서만 뽑음)
  use_search 를 끄면 1~4 없이 모델 수만 둔다.
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import omok_rules as rules
import torch

import coreml_backend
from model import dtype_name, pick_device, pick_dtype, predict, set_precision
from model_resnet import load_exported  # 구조 파일의 arch 에 따라 OmokCNN / OmokResNet 을 만든다
from opening_book import OpeningBook
from search import Result, RustSearch, Search, near_cells

N = 15
BLACK, WHITE, EMPTY = 1, -1, 0


WHITE_WIN_SEARCH_EMPTIES = 12  # 백 강제승 여부를 끝까지 따지는 빈칸 수 상한 (넘으면 따지지 않고 무승부로 봄)


def white_forces_win(board: list[int]) -> bool:
    """흑이 방금 패스한 판 (백 차례) 에서 백이 흑의 어떤 응수에도 이길 수 있는지, 남은 빈칸을 끝까지 따진다.
    규칙: 흑은 둘 칸이 없거나 원하면 패스, 백은 패스하면 연속 패스로 무승부 (= 이기려면 계속 둬야 함), 판이 차면 무승부.
    흑이 이길 수 없는 이유: 백은 언제든 패스해서 무승부로 만들 수 있다 → 결과는 백 승 / 무승부 둘 중 하나.
    빈칸이 WHITE_WIN_SEARCH_EMPTIES 보다 많으면 False (판이 거의 찼을 때만 불리므로 실제로는 오지 않음)"""
    b = list(board)
    if b.count(EMPTY) > WHITE_WIN_SEARCH_EMPTIES:
        return False
    memo: dict[tuple[tuple[int, ...], int], bool] = {}

    def white_turn() -> bool:
        key = (tuple(b), WHITE)
        if key not in memo:
            res = False
            for p in [q for q in range(N * N) if b[q] == EMPTY]:
                b[p] = WHITE
                res = rules.check_win(b, p % N, p // N) or (EMPTY in b and black_turn())
                b[p] = EMPTY
                if res:
                    break
            memo[key] = res
        return memo[key]

    def black_turn() -> bool:
        """백이 이기려면 흑의 모든 선택 (패스 포함) 뒤에도 이겨야 한다"""
        key = (tuple(b), BLACK)
        if key not in memo:
            res = white_turn()  # 흑 패스 (둘 칸이 없을 때도 이 경우)
            if res:
                forbidden = {y * N + x for x, y in rules.forbidden_points(b)}
                for p in [q for q in range(N * N) if b[q] == EMPTY and q not in forbidden]:
                    b[p] = BLACK
                    ok = not rules.check_win(b, p % N, p // N) and EMPTY in b and white_turn()
                    b[p] = EMPTY
                    if not ok:
                        res = False
                        break
            memo[key] = res
        return memo[key]

    return white_turn()


def latest_export(models_dir: Path) -> Path:
    dirs = sorted(p.parent for p in models_dir.glob("*/model_structure.json"))
    if not dirs:
        sys.exit(f"{models_dir} 에 export 된 모델(model_structure.json)이 없습니다")
    return dirs[-1]


class Game:
    def __init__(self) -> None:
        self.board = [EMPTY] * (N * N)  # 실제 색 (흑 1, 백 -1), 인덱스 = y*15+x
        self.moves: list[int] = []
        self.winner: int | None = None  # 1 / -1 / 0(무승부) / None(진행 중)

    @property
    def to_move(self) -> int:
        return BLACK if len(self.moves) % 2 == 0 else WHITE

    def is_forbidden(self, p: int) -> bool:
        """흑이 p 에 두면 금수인지"""
        b = list(self.board)
        b[p] = BLACK
        return rules.is_forbidden(b, p % N, p // N)

    # 빈칸이 이만큼 이하일 때만 "흑이 둘 곳이 전부 금수인지" 검사한다 (판이 거의 찼을 때만 생기는 일)
    NO_MOVE_CHECK_EMPTIES = 40

    def play(self, p: int) -> None:
        color = self.to_move
        self.board[p] = color
        self.moves.append(p)
        if rules.check_win(self.board, p % N, p // N):
            self.winner = color
        elif len(self.moves) == N * N:
            self.winner = 0
        elif color == WHITE and self.black_has_no_move():
            # 흑이 둘 수 있는 칸이 없음 (남은 빈칸이 전부 금수) → 흑은 패스. 렌주에서는 백이 계속 둘 수 있고, 연속 패스면 무승부.
            # 남은 칸이 몇 개뿐이라 끝까지 다 따져서 결과를 정한다: 백이 억지로 이길 수 있으면 백 승, 아니면 무승부
            self.winner = WHITE if white_forces_win(self.board) else 0

    def black_has_no_move(self) -> bool:
        """흑 차례 판에서 남은 빈칸이 전부 흑 금수인지 (빈칸이 많으면 검사하지 않고 False)"""
        empties = self.board.count(EMPTY)
        if empties == 0 or empties > self.NO_MOVE_CHECK_EMPTIES:
            return False
        return len(rules.forbidden_points(self.board)) == empties

    def undo(self) -> None:
        if self.moves:
            self.board[self.moves.pop()] = EMPTY
            self.winner = None

    def copy(self) -> "Game":
        g = Game()
        g.board, g.moves, g.winner = list(self.board), list(self.moves), self.winner
        return g


class AI:
    DEFEND_CANDIDATES = 20     # 상대 VCF 를 막을 후보로 검사할 모델 상위 수 개수
    VCF_NODES = 200_000        # 내 VCF 탐색 노드 제한
    DEFEND_VCF_NODES = 30_000  # 방어 후보 검사용 (후보마다 상대 VCF 탐색)
    DEFEND_SAMPLE = 3          # 온도 > 0 일 때 상대 VCF 를 막는 안전한 수를 몇 개까지 모아 뽑을지
    DEFEND_DEPTH = 3           # 방어 후보가 사일 때 "상대 강제 차단 → 다시 방어" 를 몇 번까지 따라갈지
    VCF_SHALLOW_DEPTH = 4      # VCF 를 먼저 얕게(공격 수 4개까지) 찾아 보는 깊이
    # VCT (vct_depth > 0 일 때, 루트): 내 VCT 가 있으면 두고, 탐색이 고른 수 뒤 상대 VCT 가 생기면 다른 수로 바꾼다
    # (탐색 트리 안의 VCT 는 search.Search.VCT_* 설정을 따른다)
    # 노드 제한은 VCT + 내부 VCF 노드 합. 제한에 걸리면 놓치는 쪽으로만 틀린다 (방어자 VCF 를 못 다 보면 위협 실패로 침)
    VCT_NODES = 300_000        # 내 VCT 탐색 노드 제한
    VCT_DEFEND_NODES = 150_000 # 수 하나 뒤 상대 VCT 검사 노드 제한
    VCT_DEFEND_CANDIDATES = 8  # 상대 VCT 를 피할 대안으로 검사할 수 (탐색 방문 순) 개수
    VCT_VCF_DEPTH = 12         # VCT 안에서 부르는 VCF 의 깊이 (공격 수 개수)
    # 루트 안전장치: 찾은 VCT 첫 수를 두기 전에, 방어 응수를 줄이지 않고 (빈칸 전부) 한 번 더 확인한다
    # (rules.verify_vct_move, 응수마다 노드 이만큼). 통과 못 하면 VCT 수를 두지 않고 탐색으로 넘어간다.
    # 내 VCT 탐색과 같은 한도여야 한다: 5만이면 진짜 VCT 도 응수 뒤 다시 찾지 못해 막힌 것으로 나왔다 (실제 국면 4/11).
    # 30만에서 실제 국면 127개 중 실패 0, 검증 시간 평균 24 ms / 최대 0.28 초
    VCT_VERIFY_NODES = 300_000

    TOP_K = 8                  # 샘플링 후보: 모델 상위 몇 수까지
    TOP_P = 0.95               # 샘플링 후보: 누적 확률 상한 (낮은 확률 꼬리 제거)

    # 난이도 (set_level). 사람이 세다고 느끼는 것은 탐색 횟수보다 VCF (긴 강제 수순) 쪽이라, 낮출 때는 VCF 부터 줄인다.
    # 5목 완성 / 상대 사 막기는 어느 단계에서나 한다 (이것까지 빼면 약한 게 아니라 이상하게 둔다).
    LEVELS = {
        # 최상: 상+ 에 탐색을 2,000회로 고정 (시간으로 끊지 않음, think_time 30초는 느린 기기에서 멈춰 버리지 않게 둔 안전 상한).
        # 모델은 bigep6_15 (15 x 192). 모델은 AI(model_dir) 를 만드는 쪽 (서버) 이 고른다
        "xhigh": {"vct_depth": 4, "max_sims": 2000, "think_time": 30.0},
        "high_plus": {"vct_depth": 4},                                  # 상+: 상 + VCT (자유 위협 4개까지, 루트 + 탐색 트리 안). 모델 sep_20815 기준으로 잼
        "high": {},                                                     # 상: 기본 설정 그대로 (탐색 + VCF 끝까지)
        "mid": {"max_sims": 300, "vcf_depth": 3, "margin": 0.08},       # 중: 탐색 300회, VCF 는 공격 수 3개까지, 승률 8%p 안에서 무작위
        "low": {"max_sims": 50, "vcf_depth": 2, "temperature": 1.0},    # 하: 탐색 50회, VCF 는 공격 수 2개까지, 온도 1 (방문 횟수로 뽑기)
        "lowest": {"use_mcts": False, "vcf_depth": 0, "temperature": 1.0},  # 최하: 탐색 / VCF 없이 모델 수를 온도 1 로 뽑기
        # 블라인드 (omok-web 의 돌 색을 가리는 판) 용. VCF 를 아예 끄고 탐색만 30회 한다. 수 고르기는 기본 설정 그대로
        "mcts30": {"max_sims": 30, "vcf_depth": 0},
    }

    def __init__(self, model_dir: Path) -> None:
        self.device = pick_device()
        # 추론 정밀도: CUDA bf16 / MPS fp16 / CPU fp32 (OMOK_DTYPE=fp32 등으로 바꿈, model.pick_dtype)
        self.model = set_precision(load_exported(model_dir, self.device), pick_dtype(self.device))
        self.dtype = dtype_name(self.model.infer_dtype)
        self.name = model_dir.name
        self.use_search = True     # 1~4 단계 (규칙 엔진의 확정 수 / VCF) 사용
        # 탐색 구현: 기본은 Rust 트리 (search.RustSearch). 환경 변수 OMOK_SEARCH=python 이면 예전 Python 트리 (비교용)
        impl = Search if os.environ.get("OMOK_SEARCH", "rust") == "python" else RustSearch
        self.search = impl(self.model, self.device) if self.model.value_head is not None else None
        # 탐색의 신경망 평가: 맥에서는 Core ML (Neural Engine) 이 기본 (OMOK_BACKEND, coreml_backend.py). 그 밖의 평가는 torch
        self.backend = f"{self.device.type} {self.dtype}"
        if self.search is not None and coreml_backend.wanted():
            if not isinstance(self.search, RustSearch):
                if os.environ.get("OMOK_BACKEND", "auto").lower() == "coreml":
                    raise ValueError("Core ML 평가는 Rust 트리 (OMOK_SEARCH=rust) 에서만 씁니다")
            else:
                self.search.coreml = coreml_backend.CoreMLModel(self.model, model_dir)
                self.backend = f"coreml {self.search.coreml.units} fp16"
        self.use_mcts = self.search is not None  # PUCT 탐색으로 수 고르기 (가치 헤드가 있는 모델만)
        # 탐색 시간 (초). Core ML (맥 Neural Engine) 로 서빙할 때 1초로 정했다: 15 x 192 + high_plus (VCT 4) 에서 약 2,800회
        # (1,600회에 0.6초, MPS fp16 이면 2.7초. docs/mac_mps_experiment.md)
        self.think_time = 1.0
        self.max_sims = 1_000_000  # 탐색 횟수 상한 (arena 에서 시간 대신 횟수로 맞출 때)
        self.last_result: Result | None = None  # 마지막 탐색 결과 (탐색을 안 쓴 수면 None)
        self.on_progress = None    # 탐색 중 progress_every 초마다 {수: 방문 횟수} 를 받을 함수 (GUI 가 생각 중인 곳을 그릴 때 씀)
        self.progress_every = 0.1  # on_progress 를 부르는 간격 (초)
        self.temperature = 0.0     # 0 = 항상 1순위
        self.vcf_depth = 20        # VCF 를 공격 수 몇 개까지 볼지 (20 = 끝까지, 0 = 안 봄)
        self.vct_depth = 0         # VCT 를 자유 위협 몇 개까지 볼지 (0 = 안 봄, 실험 중이라 기본은 끔)
        self.margin = 0.0          # 탐색 결과에서 최선과 승률 차이가 이 안인 수 중 하나를 고르게 뽑기 (0 = 끔)
        self.rng = random.Random()
        self.last_reason = ""
        # 오프닝 북 (opening_book.OpeningBook, make_opening_book.py 로 만듦). 있으면 북에 있는 판에서는 탐색 없이 북의 수를 둔다.
        # 난이도와 무관하게 켜지므로, 약한 단계에서는 넣지 않는다. book_sides: 북을 쓸 쪽 (흑 / 백)
        self.book: OpeningBook | None = None
        self.book_sides = (BLACK, WHITE)

    def set_level(self, level: str) -> None:
        """난이도 적용 (LEVELS). 새로 만든 AI 에 한 번 적용한다 — 적힌 항목만 덮어쓴다"""
        for name, value in self.LEVELS[level].items():
            setattr(self, name, value)

    def evaluate(self, game: Game) -> tuple[list[float], float | None]:
        """둘 차례 기준 (+1 = 둘 차례) 빈칸 확률 분포, 둘 차례인 쪽 승률 (가치 헤드 없으면 None)"""
        t = torch.tensor(game.board, dtype=torch.int8, device=self.device).view(1, N, N) * game.to_move
        probs, value = predict(self.model, t, torch.tensor([game.to_move == BLACK]))
        return probs[0].tolist(), None if value is None else value.item()

    def probs(self, game: Game) -> list[float]:
        return self.evaluate(game)[0]

    def ranked_moves(self, board: list[int], me: int) -> tuple[list[int], list[float]]:
        """모델 확률 순으로 정렬한 합법 수와 그 확률 (board: 실제 색, me: 둘 차례인 색)"""
        t = torch.tensor(board, dtype=torch.int8, device=self.device).view(1, N, N) * me
        p = predict(self.model, t, torch.tensor([me == BLACK]))[0][0].tolist()
        forbidden = {y * N + x for x, y in rules.forbidden_points(board)} if me == BLACK else set()
        near = near_cells(board)  # 초반에만 기존 돌 주변으로 후보 제한 (search.NEAR_RADIUS 주석 참고). 그 외에는 None
        return [i for i in sorted(range(N * N), key=lambda i: -p[i])
                if board[i] == EMPTY and i not in forbidden and (near is None or i in near)], p

    def legal_by_model(self, game: Game) -> tuple[list[int], list[float]]:
        """모델 확률 순으로 정렬한 합법 수와 그 확률"""
        return self.ranked_moves(game.board, game.to_move)

    def find_vcf(self, board: list[int], attacker: int, nodes: int) -> list[tuple[int, int]] | None:
        """VCF 수순 (없으면 None). 탐색이 깊이 우선이라 짧은 수순도 한참 뒤에 찾는 경우가 있어서,
        얕게 먼저 찾아 보고 없으면 끝까지 찾는다."""
        depth = self.vcf_depth
        if depth <= 0:
            return None
        shallow = min(self.VCF_SHALLOW_DEPTH, depth)
        seq = rules.find_vcf(board, attacker, max_depth=shallow, max_nodes=nodes)
        if seq or depth <= shallow:
            return seq
        return rules.find_vcf(board, attacker, max_depth=depth, max_nodes=nodes)

    def defend_candidates(self, ranked: list[int], opp_seq: list[tuple[int, int]]) -> list[int]:
        """상대 VCF 를 막을 후보: 모델 상위 수 + 상대 VCF 수순에 나오는 칸"""
        cands, legal = ranked[:self.DEFEND_CANDIDATES], set(ranked)
        return cands + [i for i in dict.fromkeys(y * N + x for x, y in opp_seq) if i in legal and i not in cands]

    def is_safe(self, board: list[int], me: int, i: int, depth: int, ranked: list[int], memo: dict) -> bool:
        """me 가 i 에 두면 상대 VCF 를 막을 수 있는지.
        i 가 사(四)면 상대가 그 자리를 막느라 VCF 가 잠깐 끊길 뿐, 막고 나면 되살아날 수 있다 (한 수 미루기).
        그래서 사인 경우에는 상대의 강제 차단까지 둔 뒤, 거기서 다시 막을 수 있는지를 depth 번까지 따라간다.
        ranked: 처음 국면의 모델 순위 (따라 들어간 국면의 후보 순서로도 그대로 씀 → 모델을 다시 부르지 않음)
        memo: 같은 국면을 다른 수순으로 다시 만나면 재사용 (choose 한 번 동안만 유효)"""
        b = list(board)
        b[i] = me
        key = (tuple(b), depth)
        if key not in memo:
            memo[key] = self._is_safe(b, me, depth, ranked, memo)
        return memo[key]

    def _is_safe(self, b: list[int], me: int, depth: int, ranked: list[int], memo: dict) -> bool:
        opp = -me
        if self.find_vcf(b, opp, self.DEFEND_VCF_NODES) is not None:
            return False
        mine = rules.win_points(b, me)
        if len(mine) != 1:  # 사가 아닌 수로 막았거나, 내 승리 칸이 둘 이상 (상대가 다 못 막음)
            return True
        x, y = mine[0]
        b[y * N + x] = opp  # 상대의 강제 차단
        if opp == BLACK and rules.is_forbidden(b, x, y):
            return True     # 막을 자리가 흑 금수 → 내 승리
        if self.find_vcf(b, me, self.DEFEND_VCF_NODES) is not None:
            return True     # 막게 한 뒤 내 VCF 가 생김
        opp_seq = self.find_vcf(b, opp, self.DEFEND_VCF_NODES)
        if opp_seq is None:
            return True
        if depth <= 0:
            return False
        forbidden = {fy * N + fx for fx, fy in rules.forbidden_points(b)} if me == BLACK else set()
        legal = [j for j in ranked if b[j] == EMPTY and j not in forbidden]
        return any(self.is_safe(b, me, j, depth - 1, ranked, memo) for j in self.defend_candidates(legal, opp_seq))

    def opponent_vct_after(self, board: list[int], me: int, p: int) -> list[tuple[int, int]] | None | bool:
        """me 가 p 에 둔 뒤 상대에게 VCT 가 있으면 그 수순, 없으면 None.
        p 가 이기는 수거나 사(四)면 False (상대가 막아야 하므로 이 검사로는 판단하지 않음)"""
        b = list(board)
        b[p] = me
        if rules.check_win(b, p % N, p // N) or rules.win_points(b, me):
            return False
        return rules.find_vct(b, -me, self.vct_depth, self.VCT_DEFEND_NODES, self.VCT_VCF_DEPTH)

    def avoid_opponent_vct(self, board: list[int], me: int, r: Result, legal: set[int]) -> tuple[int, str]:
        """탐색이 고른 수 뒤 상대에게 VCT 가 생기면, 방문 많은 순 후보 (+ 상대 VCT 수순의 칸) 중 VCT 가 안 생기는 수로 바꾼다.
        반환: (둘 수, last_reason 에 덧붙일 설명)"""
        seq = self.opponent_vct_after(board, me, r.move)
        if not seq:
            return r.move, ""
        ranked = [m for m, _ in sorted(r.visits.items(), key=lambda kv: -kv[1])
                  if m != r.move and m in legal and r.winrates.get(m, 1.0) > 0.0]
        cells = [y * N + x for x, y in seq[::2]]  # 상대 공격 수 자리
        cands = list(dict.fromkeys(ranked[:self.VCT_DEFEND_CANDIDATES] + [c for c in cells if c in legal]))
        for m in cands:
            if self.opponent_vct_after(board, me, m) is None:
                return m, f" → 상대 VCT 를 피해 {'방문 ' + str(r.visits[m]) + '회' if m in r.visits else 'VCT 수순 칸'} 수로 바꿈"
        return r.move, " (상대 VCT 를 피할 수 있는 후보 없음)"

    def sample(self, moves: list[int], p: list[float]) -> tuple[int, str]:
        """moves(확률 내림차순) 중 온도에 따라 하나 고름. 반환: (수, 설명)"""
        if self.temperature <= 0 or len(moves) == 1:
            return moves[0], "1순위"
        cands, total = [], sum(p[i] for i in moves) or 1.0
        acc = 0.0
        for i in moves[:self.TOP_K]:
            cands.append(i)
            acc += p[i] / total
            if acc >= self.TOP_P:
                break
        weights = [max(p[i], 1e-12) ** (1.0 / self.temperature) for i in cands]
        i = self.rng.choices(cands, weights=weights)[0]
        share = weights[cands.index(i)] / sum(weights)
        return i, f"{moves.index(i) + 1}순위, 뽑힐 확률 {share * 100:.0f}%"

    def choose(self, game: Game) -> int:
        self.last_result = None
        if not game.moves:
            self.last_reason = "첫 수: 중앙"
            return 7 * N + 7
        ranked, p = self.legal_by_model(game)
        if self.book is not None and game.to_move in self.book_sides:
            e = self.book.lookup(game.moves, self.rng)  # 대칭인 판은 같은 판이 되는 방향 중 무작위
            keep = [i for i, m in enumerate(e["choices"]) if m in ranked] if e is not None else []
            if keep:
                choices = [e["choices"][i] for i in keep]
                weights = [e["weights"][i] for i in keep] if e["weights"] is not None else None  # 없으면 모두 같은 확률
                alt = ""
                if len(choices) == 1:
                    e["move"] = choices[0]
                elif weights is None:
                    e["move"] = self.rng.choice(choices)
                    alt = f", 북의 수 {len(choices)}개 중 무작위"
                else:
                    e["move"] = self.rng.choices(choices, weights=weights)[0]
                    share = weights[choices.index(e["move"])] / sum(weights)
                    alt = f", 북의 수 {len(choices)}개 중 {share * 100:.0f}%"
                shift = f", 판을 ({e['shift'][0]:+}, {e['shift'][1]:+}) 옮겨 찾음" if e["shift"] != (0, 0) else ""
                self.last_reason = f"오프닝 북 (Rapfi 평가 {e['eval']}, 둘 차례 기준{shift}{alt})"
                return e["move"]
        mcts = self.use_mcts and self.search is not None
        if not self.use_search and not mcts:
            i, why = self.sample(ranked, p)
            self.last_reason = f"모델 ({why})"
            return i

        me, opp = game.to_move, -game.to_move
        legal = set(ranked)
        idx = lambda xy: xy[1] * N + xy[0]

        # 1. 바로 이기는 수
        for xy in rules.win_points(game.board, me):
            if idx(xy) in legal:
                self.last_reason = "5목 완성"
                return idx(xy)
        # 2. 상대 5목 자리 막기
        blocks = [idx(xy) for xy in rules.win_points(game.board, opp) if idx(xy) in legal]
        if blocks:
            self.last_reason = "상대 사 막기"
            return min(blocks, key=ranked.index)
        # 3. 내 VCF
        seq = self.find_vcf(game.board, me, self.VCF_NODES)
        if seq:
            self.last_reason = f"VCF 공격 (내 수 {len(seq) // 2 + 1}개로 승리)"
            return idx(seq[0])
        # 3-1. 내 VCT (사 / 삼급 위협을 이어 이기는 수순). 두기 전에 응수를 줄이지 않는 검증을 한 번 더 한다
        vct_note = ""
        if self.vct_depth > 0:
            seq = rules.find_vct(game.board, me, self.vct_depth, self.VCT_NODES, self.VCT_VCF_DEPTH)
            if seq and idx(seq[0]) in legal:
                x, y = seq[0]
                if rules.verify_vct_move(game.board, me, x, y, self.vct_depth, self.VCT_VERIFY_NODES, self.VCT_VCF_DEPTH):
                    self.last_reason = f"VCT 공격 (내 수 {len(seq) // 2 + 1}개로 승리)"
                    return idx(seq[0])
                vct_note = f" (VCT 수 ({x}, {y}) 는 검증에서 막혀 두지 않음)"
        # 탐색: 4, 5 단계 대신 PUCT 로 고른다 (상대 VCF 대응도 트리 안에서 처리)
        if mcts:
            self.search.vcf_depth = self.vcf_depth
            self.search.vct_depth = self.vct_depth
            r = self.last_result = self.search.run(game.board, me, self.think_time, self.max_sims,
                                                   temperature=self.temperature, rng=self.rng,
                                                   progress=self.on_progress, progress_every=self.progress_every,
                                                   margin=self.margin)
            name = "흑" if me == BLACK else "백"
            proven = {1: " — 승리 수순 찾음", -1: " — 막을 수 없음"}.get(r.proven, "")
            self.last_reason = (f"탐색 {r.sims:,}회 ({r.seconds:.1f}초): {name} 승률 {r.winrate * 100:.0f}%, "
                                f"방문 비율 {r.share * 100:.0f}%{proven}{vct_note}")
            move = r.move
            if self.vct_depth > 0 and r.proven is None:  # 확정 승패 판은 탐색이 고른 수 그대로 (패배면 가장 오래 버티는 수)
                move, note = self.avoid_opponent_vct(game.board, me, r, legal)
                self.last_reason += note
            return move
        # 4. 상대 VCF 막기: 모델 상위 후보 중 두고 나서 상대 VCF 가 사라지는 수 (사로 한 수 미루기만 하는 수는 제외)
        opp_seq = self.find_vcf(game.board, opp, self.VCF_NODES)
        if opp_seq:
            safe, memo = [], {}
            for i in self.defend_candidates(ranked, opp_seq):
                if self.is_safe(game.board, me, i, self.DEFEND_DEPTH, ranked, memo):
                    safe.append(i)
                    # "안전" 확인은 탐색 한도까지 다 돌아야 해서 비쌈 → 뽑기 후보는 3개까지만
                    if self.temperature <= 0 or len(safe) >= self.DEFEND_SAMPLE:
                        break
            if safe:
                safe.sort(key=ranked.index)
                i, _ = self.sample(safe, p)
                self.last_reason = f"상대 VCF 차단 (안전한 수 {len(safe)}개 중 모델 {ranked.index(i) + 1}순위)"
                return i
            i, why = self.sample(ranked, p)
            self.last_reason = f"상대 VCF 를 막을 수 없음 → 모델 ({why})"
            return i
        # 5. 모델
        i, why = self.sample(ranked, p)
        self.last_reason = f"모델 ({why})"
        return i
