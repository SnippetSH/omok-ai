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
    삼급 위협 = 한 번 더 두면 VCF 가 생기는 수. 방어 응수는 그 VCF 수순의 칸 + 방어자의 반격 사만 보므로
    드물게 놓친 방어가 있을 수 있다 (찾은 수순은 거의 확실하지만 증명은 아님).
    max_depth: 자유 위협 수 상한 (0 = VCF 만), max_nodes: VCT + 내부 VCF 노드 합 상한, vcf_depth: 내부 VCF 깊이."""
