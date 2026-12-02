"""학습한 모델과 대국하는 간단한 GUI (PySide6).

- 규칙: omok_rules (렌주, 거짓 금수 미적용). 흑은 정확히 5목, 백은 5목 이상 승리. 흑 금수: 장목 / 4-4 / 3-3
- AI: 빈 판이면 중앙. 그 외에는 아래 순서 ("수읽기" 끄면 모델 1순위만 사용, AI 가 흑이면 금수 칸 제외)
  1) 5목 완성  2) 상대 5목 자리 막기  3) 내 VCF 첫 수
  4) 상대 VCF 가 있으면 모델 상위 후보 중 상대 VCF 를 없애는 수  5) 모델 수
  1~3 은 강제 수라 항상 같은 수를 둔다. 4, 5 는 "랜덤성(온도)" 에 따라 모델 확률로 뽑는다
  (온도 0 = 항상 1순위, 클수록 낮은 순위 수도 자주 나옴. 상위 TOP_K 개, 누적 확률 TOP_P 안에서만 뽑음)
- "확률 보기": 지금 둘 차례 기준 모델의 확률 분포를 판 위에 표시

사용 (train 폴더에서)
    uv run python play_gui.py                     # models/ 안의 가장 최근 export 폴더 사용
    uv run python play_gui.py --model models/20261202_224817
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import omok_rules as rules
import torch
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QHBoxLayout, QLabel, QMainWindow,
                               QPushButton, QRadioButton, QSlider, QVBoxLayout, QWidget)

from model import load_exported, predict_probs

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


class AI:
    DEFEND_CANDIDATES = 20     # 상대 VCF 를 막을 후보로 검사할 모델 상위 수 개수
    VCF_NODES = 200_000        # 내 VCF 탐색 노드 제한
    DEFEND_VCF_NODES = 30_000  # 방어 후보 검사용 (후보마다 상대 VCF 탐색)
    DEFEND_SAMPLE = 3          # 온도 > 0 일 때 상대 VCF 를 막는 안전한 수를 몇 개까지 모아 뽑을지

    TOP_K = 8                  # 샘플링 후보: 모델 상위 몇 수까지
    TOP_P = 0.95               # 샘플링 후보: 누적 확률 상한 (낮은 확률 꼬리 제거)

    def __init__(self, model_dir: Path) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_exported(model_dir, self.device)
        self.name = model_dir.name
        self.use_search = True
        self.temperature = 0.0     # 0 = 항상 1순위
        self.rng = random.Random()
        self.last_reason = ""

    def probs(self, game: Game) -> list[float]:
        """둘 차례 기준 (+1 = 둘 차례) 빈칸 확률 분포"""
        t = torch.tensor(game.board, dtype=torch.int8, device=self.device).view(1, N, N) * game.to_move
        return predict_probs(self.model, t)[0].tolist()

    def legal_by_model(self, game: Game) -> tuple[list[int], list[float]]:
        """모델 확률 순으로 정렬한 합법 수와 그 확률"""
        p = self.probs(game)
        out = []
        for i in sorted(range(N * N), key=lambda i: -p[i]):
            if game.board[i] == EMPTY and not (game.to_move == BLACK and game.is_forbidden(i)):
                out.append(i)
        return out, p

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
        if not game.moves:
            self.last_reason = "첫 수: 중앙"
            return 7 * N + 7
        ranked, p = self.legal_by_model(game)
        if not self.use_search:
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
        seq = rules.find_vcf(game.board, me, max_nodes=self.VCF_NODES)
        if seq:
            self.last_reason = f"VCF 공격 (내 수 {len(seq) // 2 + 1}개로 승리)"
            return idx(seq[0])
        # 4. 상대 VCF 막기: 모델 상위 후보 중 두고 나서 상대 VCF 가 사라지는 수
        opp_seq = rules.find_vcf(game.board, opp, max_nodes=self.VCF_NODES)
        if opp_seq:
            cands = ranked[:self.DEFEND_CANDIDATES]
            cands += [idx(xy) for xy in opp_seq if idx(xy) in legal and idx(xy) not in cands]
            safe = []
            for i in cands:
                b = list(game.board)
                b[i] = me
                if rules.find_vcf(b, opp, max_nodes=self.DEFEND_VCF_NODES) is None:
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


class BoardView(QWidget):
    MARGIN, CELL = 36, 38

    def __init__(self, window: "MainWindow") -> None:
        super().__init__()
        self.w = window
        size = self.MARGIN * 2 + self.CELL * (N - 1)
        self.setFixedSize(size, size)
        self.setMouseTracking(True)
        self.hover: int | None = None

    def cell_center(self, i: int) -> QPointF:
        return QPointF(self.MARGIN + (i % N) * self.CELL, self.MARGIN + (i // N) * self.CELL)

    def cell_at(self, pos) -> int | None:
        x = round((pos.x() - self.MARGIN) / self.CELL)
        y = round((pos.y() - self.MARGIN) / self.CELL)
        return y * N + x if 0 <= x < N and 0 <= y < N else None

    def mouseMoveEvent(self, e) -> None:
        h = self.cell_at(e.position())
        if h != self.hover:
            self.hover = h
            self.update()

    def leaveEvent(self, e) -> None:
        self.hover = None
        self.update()

    def mousePressEvent(self, e) -> None:
        i = self.cell_at(e.position())
        if i is not None and e.button() == Qt.MouseButton.LeftButton:
            self.w.human_move(i)

    def paintEvent(self, e) -> None:
        g, m, c = self.w.game, self.MARGIN, self.CELL
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        qp.fillRect(self.rect(), QColor("#dcb56f"))

        qp.setPen(QPen(QColor("#5a4220"), 1))
        for k in range(N):
            qp.drawLine(m, m + k * c, m + (N - 1) * c, m + k * c)
            qp.drawLine(m + k * c, m, m + k * c, m + (N - 1) * c)
        qp.setBrush(QColor("#5a4220"))
        for sx, sy in ((3, 3), (11, 3), (7, 7), (3, 11), (11, 11)):
            qp.drawEllipse(self.cell_center(sy * N + sx), 3.5, 3.5)
        qp.setFont(QFont("Segoe UI", 8))
        for k in range(N):
            qp.drawText(QRectF(m + k * c - 10, 4, 20, 20), Qt.AlignmentFlag.AlignCenter, str(k))
            qp.drawText(QRectF(4, m + k * c - 10, 20, 20), Qt.AlignmentFlag.AlignCenter, str(k))

        # 모델 확률 표시
        probs = self.w.shown_probs
        if probs is not None:
            top = sorted(range(N * N), key=lambda i: -probs[i])[:5]
            peak = max(probs) or 1.0
            qp.setPen(Qt.PenStyle.NoPen)
            for i, p in enumerate(probs):
                if g.board[i] == EMPTY and p > 0.005:
                    qp.setBrush(QColor(220, 40, 40, int(40 + 180 * p / peak)))
                    r = 4 + 12 * (p / peak) ** 0.5
                    qp.drawEllipse(self.cell_center(i), r, r)
            qp.setPen(QColor("#202020"))
            qp.setFont(QFont("Segoe UI", 7, QFont.Weight.Bold))
            for i in top:
                if g.board[i] == EMPTY:
                    pt = self.cell_center(i)
                    qp.drawText(QRectF(pt.x() - 18, pt.y() + 8, 36, 12), Qt.AlignmentFlag.AlignCenter, f"{probs[i] * 100:.0f}%")

        # 돌
        rad = c * 0.45
        for i, v in enumerate(g.board):
            if v == EMPTY:
                continue
            pt = self.cell_center(i)
            grad = QRadialGradient(pt + QPointF(-rad * 0.3, -rad * 0.3), rad * 1.3)
            if v == BLACK:
                grad.setColorAt(0, QColor("#666")); grad.setColorAt(1, QColor("#050505"))
            else:
                grad.setColorAt(0, QColor("#fff")); grad.setColorAt(1, QColor("#c8c8c8"))
            qp.setPen(QPen(QColor("#00000060"), 1))
            qp.setBrush(QBrush(grad))
            qp.drawEllipse(pt, rad, rad)
        if g.moves:
            pt = self.cell_center(g.moves[-1])
            qp.setPen(QPen(QColor("#e53e3e"), 2))
            qp.setBrush(Qt.BrushStyle.NoBrush)
            qp.drawEllipse(pt, rad * 0.35, rad * 0.35)

        # 마우스 위치 미리보기 / 금수 표시
        if self.hover is not None and g.board[self.hover] == EMPTY and self.w.is_human_turn():
            pt = self.cell_center(self.hover)
            if g.to_move == BLACK and g.is_forbidden(self.hover):
                qp.setPen(QPen(QColor("#d62828"), 3))
                d = rad * 0.5
                qp.drawLine(pt + QPointF(-d, -d), pt + QPointF(d, d))
                qp.drawLine(pt + QPointF(-d, d), pt + QPointF(d, -d))
            else:
                qp.setPen(Qt.PenStyle.NoPen)
                qp.setBrush(QColor(0, 0, 0, 90) if g.to_move == BLACK else QColor(255, 255, 255, 140))
                qp.drawEllipse(pt, rad, rad)
        qp.end()


class MainWindow(QMainWindow):
    def __init__(self, ai: AI) -> None:
        super().__init__()
        self.ai = ai
        self.game = Game()
        self.human = BLACK
        self.shown_probs: list[float] | None = None
        self.setWindowTitle(f"오목 vs AI ({ai.name}, {ai.device.type})")

        self.view = BoardView(self)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setMinimumWidth(220)

        rb_black, rb_white = QRadioButton("흑 (선공)"), QRadioButton("백 (후공)")
        rb_black.setChecked(True)
        # QButtonGroup 은 id -1 을 "자동 지정"으로 취급하므로 색(1/-1)을 id 로 쓰지 않고 0/1 로 둔다
        self.color_group = QButtonGroup(self)
        self.color_group.addButton(rb_black, 0)
        self.color_group.addButton(rb_white, 1)
        new_btn, undo_btn = QPushButton("새 게임"), QPushButton("무르기")
        new_btn.clicked.connect(self.new_game)
        undo_btn.clicked.connect(self.undo)
        self.prob_box = QCheckBox("모델 확률 보기")
        self.prob_box.toggled.connect(self.refresh)
        self.search_box = QCheckBox("수읽기 (VCF) 사용")
        self.search_box.setChecked(True)
        self.search_box.toggled.connect(lambda on: setattr(self.ai, "use_search", on))
        # 랜덤성(온도): 0.0 ~ 2.0, 0.1 단위
        self.temp_label = QLabel()
        self.temp_slider = QSlider(Qt.Orientation.Horizontal)
        self.temp_slider.setRange(0, 20)
        self.temp_slider.valueChanged.connect(self.set_temperature)
        self.temp_slider.setValue(7)
        self.set_temperature(self.temp_slider.value())

        side = QVBoxLayout()
        side.addWidget(QLabel("<b>내 돌</b> (새 게임에 적용)"))
        side.addWidget(rb_black)
        side.addWidget(rb_white)
        side.addSpacing(8)
        side.addWidget(new_btn)
        side.addWidget(undo_btn)
        side.addSpacing(8)
        side.addWidget(self.prob_box)
        side.addWidget(self.search_box)
        side.addSpacing(8)
        side.addWidget(self.temp_label)
        side.addWidget(self.temp_slider)
        side.addSpacing(12)
        side.addWidget(self.status)
        side.addStretch(1)
        side.addWidget(QLabel("<small>규칙: 렌주 (흑 장목·4-4·3-3 금수)<br>× 표시 = 흑 금수 자리</small>"))

        root = QWidget()
        lay = QHBoxLayout(root)
        lay.addWidget(self.view)
        lay.addLayout(side)
        self.setCentralWidget(root)
        self.new_game()

    def set_temperature(self, v: int) -> None:
        t = v / 10
        self.ai.temperature = t
        desc = "항상 1순위" if t == 0 else "약간" if t <= 0.5 else "보통" if t <= 1.0 else "많이"
        self.temp_label.setText(f"랜덤성 (온도): <b>{t:.1f}</b> — {desc}")

    def is_human_turn(self) -> bool:
        return self.game.winner is None and self.game.to_move == self.human

    def new_game(self) -> None:
        self.game = Game()
        self.human = BLACK if self.color_group.checkedId() == 0 else WHITE
        self.refresh()
        self.schedule_ai()

    def undo(self) -> None:
        # 내 차례로 돌아올 때까지 되돌림 (AI 수 + 내 수)
        if not self.game.moves:
            return
        self.game.undo()
        while self.game.moves and self.game.to_move != self.human:
            self.game.undo()
        self.refresh()
        self.schedule_ai()

    def human_move(self, i: int) -> None:
        g = self.game
        if not self.is_human_turn() or g.board[i] != EMPTY:
            return
        if g.to_move == BLACK and g.is_forbidden(i):
            self.status.setText("<span style='color:#c0392b'>금수 자리입니다 (장목 / 4-4 / 3-3).</span>")
            return
        g.play(i)
        self.refresh()
        self.schedule_ai()

    def schedule_ai(self) -> None:
        if self.game.winner is None and self.game.to_move != self.human:
            QTimer.singleShot(150, self.ai_move)

    def ai_move(self) -> None:
        g = self.game
        if g.winner is not None or g.to_move == self.human:
            return
        g.play(self.ai.choose(g))
        self.refresh()

    def refresh(self) -> None:
        g = self.game
        self.shown_probs = self.ai.probs(g) if self.prob_box.isChecked() and g.winner is None and g.moves else None
        name = {BLACK: "흑", WHITE: "백"}
        if g.winner is None:
            who = "당신" if g.to_move == self.human else "AI"
            text = f"{len(g.moves) + 1}수째 — <b>{name[g.to_move]}</b> 차례 ({who})"
        elif g.winner == 0:
            text = "<b>무승부</b>"
        else:
            text = f"<b>{name[g.winner]} 승리!</b> ({'당신' if g.winner == self.human else 'AI'})"
        if g.moves:
            last = g.moves[-1]
            text += f"<br>마지막 수: ({last % N}, {last // N})"
            if len(g.moves) % 2 == (0 if self.human == BLACK else 1) and self.ai.last_reason:
                text += f"<br><small>AI 판단: {self.ai.last_reason}</small>"
        self.status.setText(text)
        self.view.update()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None, help="export 폴더 (model_structure.json + model_weights.pt)")
    args = p.parse_args()
    model_dir = Path(args.model) if args.model else latest_export(Path(__file__).parent / "models")
    app = QApplication(sys.argv)
    win = MainWindow(AI(model_dir))
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
