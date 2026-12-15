"""오프닝 북: 판 모양 → 둘 수. make_opening_book.py 가 Rapfi 로 만든 파일을 읽어 AI.choose 가 쓴다.

- 키는 수순이 아니라 판 모양 (흑 돌 집합, 백 돌 집합) 이고, 8가지 대칭 중 가장 작은 모양 (표준형) 으로 맞춘다.
  수순이 달라도 같은 판이면 같은 항목, 돌려 놓은 판도 같은 항목이다.
- 수도 표준형 좌표로 저장하고, 찾을 때 원래 방향으로 되돌린다.

- 흑 북 / 백 북 (make_opening_book.py --side) 을 같이 쓰려면 load 에 여러 파일을 준다. 같은 판이 여러 북에 있으면
  그 판에서 둘 차례인 쪽의 북 (우리 차례 국면 = Rapfi 가 길게 생각한 수) 을 쓴다.

파일 (json): {"config": {"side": "black" | "white", ...}, "positions": {키: {"move": 표준형 좌표의 칸 번호, "eval": Rapfi Eval (둘 차례 기준),
"to_move": "black" | "white", ...}}}  (config 에 side 가 없으면 흑 북)
항목에는 "alts": [같은 판의 다른 수...] 와 "weights": [move, alts 순서대로 뽑힐 비중 (0 이상)...] 가 더 있을 수 있다.
weights 는 make_opening_book.py 가 쓰지 않는다 (북을 읽은 쪽이 메모리에서 붙인다). 없으면 모두 같은 확률, 0 이면 그 수는 안 둔다.
키 = "흑 칸 번호들(쉼표)/백 칸 번호들(쉼표)", 칸 번호 = y * 15 + x.
"""
from __future__ import annotations

import json
from pathlib import Path

N = 15


def transform(p: int, t: int) -> int:
    """칸 p 에 대칭 t (0~7) 적용: bit0 = 좌우, bit1 = 상하, bit2 = 대각선 (x, y 교환). 이 순서로 적용한다"""
    x, y = p % N, p // N
    if t & 1:
        x = N - 1 - x
    if t & 2:
        y = N - 1 - y
    if t & 4:
        x, y = y, x
    return y * N + x


def inverse(p: int, t: int) -> int:
    """transform(·, t) 의 역 (교환 → 상하 → 좌우 순으로 되돌림)"""
    x, y = p % N, p // N
    if t & 4:
        x, y = y, x
    if t & 2:
        y = N - 1 - y
    if t & 1:
        x = N - 1 - x
    return y * N + x


def canonical(moves: list[int]) -> tuple[str, int]:
    """(표준형 키, 그 키를 만든 대칭 t). 같은 키를 만드는 t 가 여럿이면 (대칭인 판) 아무거나 — 어느 쪽이든 같은 판이다"""
    best = None
    for t in range(8):
        pts = [transform(m, t) for m in moves]
        key = (tuple(sorted(pts[0::2])), tuple(sorted(pts[1::2])))
        if best is None or key < best[0]:
            best = (key, t)
    (b, w), t = best
    return f"{','.join(map(str, b))}/{','.join(map(str, w))}", t


def canonical_all(moves: list[int]) -> tuple[str, list[int]]:
    """(표준형 키, 그 키를 만드는 대칭 t 전부). 대칭인 판 (천원 하나뿐인 판 등) 은 t 가 여럿이다.
    첫 번째 t 는 canonical() 이 고르는 t 와 같다"""
    keys = []
    for t in range(8):
        pts = [transform(m, t) for m in moves]
        keys.append(((tuple(sorted(pts[0::2])), tuple(sorted(pts[1::2]))), t))
    best = min(k for k, _ in keys)
    b, w = best
    return f"{','.join(map(str, b))}/{','.join(map(str, w))}", [t for k, t in keys if k == best]


def entry_choices(e: dict, place) -> dict:
    """항목의 수 (move, alts) 를 place 로 실제 좌표로 옮긴 {"choices": [...], "weights": [...] | None}.
    place 가 None 을 주는 수와 비중이 0 인 수는 비중과 함께 뺀다. 항목에 weights 가 없으면 None"""
    moves, weights = [e["move"], *e.get("alts", [])], e.get("weights")
    pairs = [(place(m), w) for m, w in zip(moves, [1] * len(moves) if weights is None else weights, strict=True) if w > 0]
    pairs = [(m, w) for m, w in pairs if m is not None]
    return {"choices": [m for m, _ in pairs], "weights": None if weights is None else [w for _, w in pairs]}


class OpeningBook:
    def __init__(self, positions: dict[str, dict], config: dict | None = None) -> None:
        self.positions = positions
        self.config = config or {}

    @classmethod
    def load(cls, *paths: str | Path) -> "OpeningBook":
        positions: dict[str, dict] = {}
        primary: set[str] = set()  # 자기 북의 쪽이 둘 차례인 항목 (다른 북의 같은 판보다 우선)
        configs = []
        for path in paths:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
            side = d.get("config", {}).get("side", "black")
            configs.append(d.get("config", {}))
            for k, e in d["positions"].items():
                own = e.get("to_move") == side
                if k not in positions or (own and k not in primary):
                    positions[k] = e
                if own:
                    primary.add(k)
        return cls(positions, configs[0] if len(configs) == 1 else {"books": configs})

    def lookup(self, moves: list[int], rng=None) -> dict | None:
        """이 수순의 판이 북에 있으면 {"move": 실제 좌표의 칸 번호, "choices": [move, 대안 수...], "weights": [...] | None,
        "eval": ..., "shift": (dx, dy)}, 없으면 None. 대안 수 (alts) 는 백 북의 첫 수처럼 같은 판에서 북이 펼쳐 둔 다른 수
        (엔진이 무작위로 고른다). weights 는 choices 와 짝이 맞는 비중이고 (합은 1 이 아니어도 됨), 비중이 0 인 수는 choices 에 없다.
        그대로 없으면 평행 이동해서 찾는다 (translated_lookup). shift 는 판을 옮긴 양 (그대로 찾았으면 (0, 0)).
        rng (random.Random) 를 주면 대칭인 판에서 같은 판을 만드는 대칭 중 하나를 무작위로 골라 수를 되돌린다
        (예: 천원만 있는 판에서 바로 옆 네 칸 중 하나). 판이 같으니 실력은 그대로이고, 사람과 둘 때 매번 같은 방향이 되지 않게 한다"""
        if not moves:
            return None
        key, ts = canonical_all(moves)
        t = rng.choice(ts) if rng is not None else ts[0]
        e = self.positions.get(key)
        if e is not None:
            return {**e, "move": inverse(e["move"], t), **entry_choices(e, lambda m: inverse(m, t)), "shift": (0, 0)}
        return self.translated_lookup(moves, rng)

    # 평행 이동 조회의 가장자리 조건: 돌 (과 북의 수) 마다, 네 방향 각각 실제 판에서 벽까지의 거리가
    # min(EDGE_MARGIN, 북 판에서의 거리) 이상일 때만 쓴다. 즉 옮긴 탓에 벽이 EDGE_MARGIN 칸 안으로 더 가까워지면 안 쓴다.
    # 북은 판 한가운데에서 만들었으므로, 벽이 가까워지면 줄이 막혀 위협이 달라져 북의 수가 최선이 아닐 수 있다
    EDGE_MARGIN = 4

    def translated_lookup(self, moves: list[int], rng=None) -> dict | None:
        """판을 평행 이동해 북에서 찾는다. 북의 모든 판에는 흑 첫 수인 천원이 있으므로, 흑 돌 하나씩을 천원 자리로
        옮겨 본다 (어느 돌이 천원에 해당하는지 모르므로 전부. 대칭은 canonical 이 처리). 렌주 금수는 돌의 상대 위치로만
        정해지므로 옮겨도 같다. 가장자리 조건 (EDGE_MARGIN) 을 못 맞추면 None"""
        c, k = N // 2, self.EDGE_MARGIN

        def edges(x: int, y: int) -> tuple[int, int, int, int]:
            return x, y, N - 1 - x, N - 1 - y

        def safe(x: int, y: int, dx: int, dy: int) -> bool:
            """실제 판 (x, y) 와 북 판 (x + dx, y + dy) 를 비교: 북 판 안이고, 벽이 더 가까워지지 않음"""
            sx, sy = x + dx, y + dy
            if not (0 <= sx < N and 0 <= sy < N):
                return False
            return all(g >= min(k, s) for g, s in zip(edges(x, y), edges(sx, sy)))

        for b in dict.fromkeys(moves[0::2]):
            dx, dy = c - b % N, c - b // N
            if dx == 0 and dy == 0:
                continue  # 그대로 찾는 것은 lookup 이 이미 해 봄
            if not all(safe(m % N, m // N, dx, dy) for m in moves):
                continue
            shifted = [(m // N + dy) * N + m % N + dx for m in moves]
            key, ts = canonical_all(shifted)
            t = rng.choice(ts) if rng is not None else ts[0]
            e = self.positions.get(key)
            if e is None:
                continue

            def place(p: int) -> int | None:
                """북의 수를 실제 판의 칸으로. 판 밖이거나 가장자리 조건을 못 맞추면 None"""
                m = inverse(p, t)
                x, y = m % N - dx, m // N - dy
                return y * N + x if 0 <= x < N and 0 <= y < N and safe(x, y, dx, dy) else None

            move = place(e["move"])
            if move is None:
                continue
            return {**e, "move": move, **entry_choices(e, place), "shift": (dx, dy)}
        return None

    def __len__(self) -> int:
        return len(self.positions)
