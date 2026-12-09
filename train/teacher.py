"""Rapfi 를 선생으로 쓴다: 국면 하나를 주면 상위 후보 수와 그 평가값을 돌려준다 (label.py 가 쓴다).

arena_rapfi.Rapfi 는 대국용 (수 하나만 받음) 이고, 여기서는 Rapfi 가 생각하면서 찍는 MESSAGE 줄을 읽는다.
- YXBOARD ... DONE 으로 판을 놓고 (생각하지 않음), YXNBEST n 으로 상위 n 수를 찾게 한다.
- 탐색량은 노드 수 (INFO max_node) 로 정한다. 시간으로 정하면 여러 프로세스를 동시에 돌릴 때 라벨의 질이 달라진다.
- 출력 줄 (n >= 2):  MESSAGE (순위) 평가 | 깊이-선택깊이 | 수순
        (n == 1):  MESSAGE Depth 깊이-선택깊이 | Eval 평가 | Time .. | 수순
  평가는 둘 차례인 쪽 기준. 숫자거나, 강제 승패면 +M수 / -M수.
  좌표는 글자 = 가로 (A = 0), 숫자 = 세로 + 1 (K8 = 10,7).
- 노드 제한에 걸리면 깊이 도중에 끊긴다. 순위마다 마지막으로 찍힌 줄을 쓴다 (순위끼리 깊이가 하나 다를 수 있다).

평가 → 승률: sigmoid(평가 / EVAL_SCALE). Rapfi 의 평가망 (mix9svq) 은 승률을 내고 그것을 이 식의 역으로 평가값으로 바꿔 쓴다
(배율 200). label.py 가 라벨을 다 붙인 뒤 실제 대국 결과와 맞는지 (배율을 다시 맞춰 보면 얼마가 나오는지) 를 같이 찍는다.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

from arena_rapfi import MOVE_RE, Rapfi
from engine import N

EVAL_SCALE = 200.0
RANK_RE = re.compile(r"^MESSAGE \((\d+)\) (\S+) \| (\d+)-\d+ \| ([A-O]\d+)")
DEPTH_RE = re.compile(r"^MESSAGE Depth (\d+)-\d+ \| Eval (\S+) \| Time \S+ \| ([A-O]\d+)")


def winrate(ev: str | int, scale: float = EVAL_SCALE) -> float:
    """Rapfi 평가 (숫자 또는 +M수 / -M수) → 둘 차례인 쪽 승률 (0 ~ 1)"""
    s = str(ev)
    if "M" in s:
        return 0.0 if s.startswith("-") else 1.0
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, float(s) / scale))))


def cell(name: str) -> int:
    """K8 → 칸 번호 (y * 15 + x)"""
    return (int(name[1:]) - 1) * N + ord(name[0]) - ord("A")


class Teacher(Rapfi):
    def __init__(self, exe: Path, nodes: int, nbest: int = 3, threads: int = 1) -> None:
        super().__init__(exe, 0, 100, threads, nodes)  # 시간 제한 없음 (0), 기력 100, 노드 제한만
        self.nbest = nbest

    def analyze(self, moves: list[int]) -> tuple[list[tuple[int, str]], int]:
        """moves 뒤의 판 (다음 차례 = Rapfi) 에서 상위 수 → ([(칸, 평가 문자열)] 순위 순, 도달 깊이)"""
        mine = len(moves) % 2
        rows = [f"{m % N},{m // N},{1 if i % 2 == mine else 2}" for i, m in enumerate(moves)]
        self.send("\n".join(["YXBOARD", *rows, "DONE", f"YXNBEST {self.nbest}"]))
        found: dict[int, tuple[int, str]] = {}
        depth = 0

        def accept(line: str):
            nonlocal depth
            if m := RANK_RE.match(line):
                found[int(m.group(1))] = (cell(m.group(4)), m.group(2))
                depth = max(depth, int(m.group(3)))
            elif m := DEPTH_RE.match(line):
                found[1] = (cell(m.group(3)), m.group(2))
                depth = max(depth, int(m.group(1)))
            return MOVE_RE.match(line)

        x, y = map(int, self.read(accept).groups())
        self.settle()
        if 1 not in found:  # 줄을 하나도 못 읽음 (둘 수가 하나뿐일 때 등): 고른 수만 평가 없이
            return [(y * N + x, "0")], 0
        out, seen = [], set()
        for k in sorted(found):  # 순위가 도중에 바뀌어 같은 수가 두 순위에 남을 수 있다 → 앞 순위만
            if found[k][0] not in seen:
                seen.add(found[k][0])
                out.append(found[k])
        return out, depth
