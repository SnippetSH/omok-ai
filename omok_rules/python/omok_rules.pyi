from typing import Sequence, Union

Board = Union[Sequence[int], Sequence[Sequence[int]]]
"""길이 225 의 1차원 리스트 (인덱스 = y*15+x) 또는 15x15 리스트 (board[y][x]). 흑 1, 백 -1, 빈칸 0."""

BLACK: int
WHITE: int
EMPTY: int
SIZE: int

def check_win(board: Board, x: int, y: int) -> bool:
    """(x, y) 의 돌로 승리했는지. 흑은 정확히 5목, 백은 5목 이상. (x, y) 가 빈칸이면 ValueError."""

def check_33(board: Board, x: int, y: int) -> bool:
    """흑 3-3 패턴인지 (백이면 False)."""

def check_44(board: Board, x: int, y: int) -> bool:
    """흑 4-4 패턴인지 (한 줄 4-4 포함, 백이면 False)."""

def check_overline(board: Board, x: int, y: int) -> bool:
    """흑 장목(6목 이상)인지 (백이면 False)."""

def is_forbidden(board: Board, x: int, y: int) -> bool:
    """흑 금수인지: 장목 / 4-4 / 3-3 중 하나이고 5목이 아님 (백이면 False)."""

def forbidden_points(board: Board) -> list[tuple[int, int]]:
    """흑이 두면 금수인 빈칸 전체 [(x, y), ...] (5목이 되는 칸은 제외), y*15+x 오름차순.
    빈칸마다 흑을 놓고 is_forbidden 을 부른 것과 같은 결과를 한 번의 호출로 돌려준다."""

def win_points(board: Board, color: int) -> list[tuple[int, int]]:
    """color(1 흑 / -1 백) 가 한 수에 이길 수 있는 칸 [(x, y), ...]."""

def find_vcf(board: Board, attacker: int, max_depth: int = 20, max_nodes: int = 200_000) -> list[tuple[int, int]] | None:
    """attacker 차례의 VCF(연속 사로 이기는) 수순. 짝수 번째 = 공격 수, 홀수 번째 = 강제 방어. 없으면 None.
    첫 원소가 지금 둘 수. 흑 공격자는 금수를 두지 않고, 흑 방어자가 금수 자리를 막아야 하면 공격 성공으로 본다."""

def find_vct(board: Board, attacker: int, max_depth: int = 4, max_nodes: int = 100_000,
             vcf_depth: int = 12) -> list[tuple[int, int]] | None:
    """attacker 차례의 VCT(사 / 삼급 위협을 이어 이기는) 수순. 짝수 번째 = 공격 수, 홀수 번째 = 방어 응수 중 하나.
    없거나 제한 안에서 못 찾으면 None. 첫 원소가 지금 둘 수.
    삼급 위협 = 한 번 더 두면 VCF 가 생기는 수. 방어 응수는 그 VCF 수순을 깨는 칸 전부.
    제한 (깊이 / 노드) 은 놓치는 쪽으로만 작용한다: 방어자의 VCF 를 "없다" 고 확인하지 못하면 위협이 실패한 것으로 본다.
    max_depth: 자유 위협 수 상한 (0 = VCF 만), max_nodes: VCT + 내부 VCF 노드 합 상한, vcf_depth: 내부 VCF 깊이."""

def verify_vct_move(board: Board, attacker: int, x: int, y: int, max_depth: int = 4, max_nodes: int = 100_000,
                    vcf_depth: int = 12) -> bool:
    """attacker 가 (x, y) 에 두면 이기는지 find_vct 와 다른 방법으로 한 번 더 확인한다 (루트 안전장치).
    사면 강제 응수 뒤 다음 수로 이어 가고, 삼급 위협이면 방어자가 둘 수 있는 모든 칸에 두어 본 뒤
    공격자에게 VCT (응수마다 노드 max_nodes) 가 남아야 True. 위협이 아니거나 막히는 응수가 있으면 False."""

class Mcts:
    """PUCT 탐색 트리 (train/search.py 의 Search 를 옮긴 것). 트리 / 규칙 / VCF / VCT / MCTS-Solver 는 Rust,
    신경망 평가는 부르는 쪽이 한다. 설정값의 뜻은 search.Search 의 같은 이름 상수와 같다.

        t = Mcts(board, to_move, vct_depth=4)
        while 탐색할 동안:
            boards, sides = t.select(8)       # 평가할 잎 판 (루트가 평가 전이면 루트 판 하나)
            evals = 신경망(boards, sides)       # 판마다 float32 226 개: 정책 logit 225 + 가치 (-1 ~ 1), 둘 차례 기준
            sims += t.feed(evals)             # 판이 없어도 불러야 함
    """

    def __init__(self, board: Board, to_move: int, *, c_puct: float = 1.5, fpu_reduction: float = 0.2,
                 top_k: int = 30, vcf_nodes: int = 500, vcf_shallow_depth: int = 4, vcf_depth: int = 20,
                 vct_depth: int = 0, vct_visits: float = 16.0, vct_nodes: int = 6_000, vct_vcf_depth: int = 8,
                 max_collisions: int = 3, near_radius: int = 2, near_until_stones: int = 7) -> None: ...

    @property
    def root_pending(self) -> bool:
        """루트가 모델 평가를 기다리는지 (그러면 첫 select 가 루트 판 하나를 준다)."""
    @property
    def root_proven(self) -> int | None:
        """루트 확정 결과 (둘 차례 기준 1 승 / -1 패 / 0 무승부), 미확정이면 None."""
    @property
    def expanded(self) -> int: ...
    @property
    def vct_calls(self) -> int: ...
    @property
    def vct_hits(self) -> int: ...

    def select(self, n: int) -> tuple[bytes, list[int]]:
        """잎을 최대 n 개 모은다 → (판마다 225 바이트 int8 실제 색 을 이어 붙인 bytes, 판마다 둘 차례).
        규칙으로 확정된 잎은 바로 값을 올린다."""

    def feed(self, evals: bytes) -> int:
        """select 가 준 판들의 평가 (판마다 float32 226 개, 리틀 엔디언). 반환: 끝낸 시뮬레이션 수 (루트 평가는 0)."""

    def root_stats(self) -> dict:
        """dict(proven, win_move, v0, moves, priors, visits, values, dead) — values 는 자식별 값의 합 (W)."""

    def loss_lengths(self) -> list[int]:
        """루트 자식마다 확정 수순의 길이 (search.Search.loss_length 와 같음, 자식이 없으면 0)."""

    def root_visits(self) -> list[tuple[int, int]]:
        """방문한 루트 수 [(칸 번호, 방문 횟수), ...] (진행 표시용)."""
