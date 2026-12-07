"""대국 엔진: 판 상태(Game) 와 수를 고르는 AI. GUI(play_gui.py) 와 대국 평가(arena.py) 가 같이 쓴다 (Qt 의존성 없음).

- 규칙: omok_rules (렌주, 거짓 금수 미적용). 흑은 정확히 5목, 백은 5목 이상 승리. 흑 금수: 장목 / 4-4 / 3-3
- AI: 빈 판이면 중앙. 그 외에는 아래 순서 (AI 가 흑이면 금수 칸 제외)
  1) 5목 완성  2) 상대 5목 자리 막기  3) 내 VCF 첫 수   ← 여기까지는 확정된 수라 항상 같은 수를 둔다
  그다음은 설정에 따라
  - use_mcts (가치 헤드가 있는 모델만): search.py 의 PUCT 탐색으로 고른다. 온도는 방문 횟수에 적용
  - 아니면  4) 상대 VCF 가 있으면 모델 상위 후보 중 상대 VCF 를 없애는 수  5) 모델 수
     (4 에서 사(四)로 한 수 미루기만 하는 수는 제외: 상대가 막은 뒤에도 막을 수 있어야 안전한 수로 본다)
     4, 5 는 온도에 따라 모델 확률로 뽑는다 (0 = 항상 1순위. 상위 TOP_K 개, 누적 확률 TOP_P 안에서만 뽑음)
  use_search 를 끄면 1~4 없이 모델 수만 둔다.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import omok_rules as rules
import torch

from model import pick_device, predict
from model_resnet import load_exported  # 구조 파일의 arch 에 따라 OmokCNN / OmokResNet 을 만든다
from search import Result, Search, near_cells

N = 15
BLACK, WHITE, EMPTY = 1, -1, 0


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

    def play(self, p: int) -> None:
        color = self.to_move
        self.board[p] = color
        self.moves.append(p)
        if rules.check_win(self.board, p % N, p // N):
            self.winner = color
        elif len(self.moves) == N * N:
            self.winner = 0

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

    TOP_K = 8                  # 샘플링 후보: 모델 상위 몇 수까지
    TOP_P = 0.95               # 샘플링 후보: 누적 확률 상한 (낮은 확률 꼬리 제거)

    # 난이도 (set_level). 사람이 세다고 느끼는 것은 탐색 횟수보다 VCF (긴 강제 수순) 쪽이라, 낮출 때는 VCF 부터 줄인다.
    # 5목 완성 / 상대 사 막기는 어느 단계에서나 한다 (이것까지 빼면 약한 게 아니라 이상하게 둔다).
    LEVELS = {
        "high": {},                                                     # 상: 기본 설정 그대로 (탐색 + VCF 끝까지)
        "mid": {"max_sims": 300, "vcf_depth": 3, "margin": 0.08},       # 중: 탐색 300회, VCF 는 공격 수 3개까지, 승률 8%p 안에서 무작위
        "low": {"max_sims": 50, "vcf_depth": 2, "temperature": 1.0},    # 하: 탐색 50회, VCF 는 공격 수 2개까지, 온도 1 (방문 횟수로 뽑기)
        "lowest": {"use_mcts": False, "vcf_depth": 0, "temperature": 1.0},  # 최하: 탐색 / VCF 없이 모델 수를 온도 1 로 뽑기
        # 블라인드 (omok-web 의 돌 색을 가리는 판) 용. VCF 를 아예 끄고 탐색만 30회 한다. 수 고르기는 기본 설정 그대로
        "mcts30": {"max_sims": 30, "vcf_depth": 0},
    }

    def __init__(self, model_dir: Path) -> None:
        self.device = pick_device()
        self.model = load_exported(model_dir, self.device)
        self.name = model_dir.name
        self.use_search = True     # 1~4 단계 (규칙 엔진의 확정 수 / VCF) 사용
        self.search = Search(self.model, self.device) if self.model.value_head is not None else None
        self.use_mcts = self.search is not None  # PUCT 탐색으로 수 고르기 (가치 헤드가 있는 모델만)
        self.think_time = 1.0      # 탐색 시간 (초)
        self.max_sims = 1_000_000  # 탐색 횟수 상한 (arena 에서 시간 대신 횟수로 맞출 때)
        self.last_result: Result | None = None  # 마지막 탐색 결과 (탐색을 안 쓴 수면 None)
        self.on_progress = None    # 탐색 중 progress_every 초마다 {수: 방문 횟수} 를 받을 함수 (GUI 가 생각 중인 곳을 그릴 때 씀)
        self.progress_every = 0.1  # on_progress 를 부르는 간격 (초)
        self.temperature = 0.0     # 0 = 항상 1순위
        self.vcf_depth = 20        # VCF 를 공격 수 몇 개까지 볼지 (20 = 끝까지, 0 = 안 봄)
        self.margin = 0.0          # 탐색 결과에서 최선과 승률 차이가 이 안인 수 중 하나를 고르게 뽑기 (0 = 끔)
        self.rng = random.Random()
        self.last_reason = ""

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
        # 탐색: 4, 5 단계 대신 PUCT 로 고른다 (상대 VCF 대응도 트리 안에서 처리)
        if mcts:
            self.search.vcf_depth = self.vcf_depth
            r = self.last_result = self.search.run(game.board, me, self.think_time, self.max_sims,
                                                   temperature=self.temperature, rng=self.rng,
                                                   progress=self.on_progress, progress_every=self.progress_every,
                                                   margin=self.margin)
            name = "흑" if me == BLACK else "백"
            proven = {1: " — 승리 수순 찾음", -1: " — 막을 수 없음"}.get(r.proven, "")
            self.last_reason = (f"탐색 {r.sims:,}회 ({r.seconds:.1f}초): {name} 승률 {r.winrate * 100:.0f}%, "
                                f"방문 비율 {r.share * 100:.0f}%{proven}")
            return r.move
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
