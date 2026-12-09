"""학습한 모델과 대국하는 간단한 GUI (PySide6). 판 상태와 AI 의 수 선택은 engine.py, 탐색은 search.py.

- "수읽기 (VCF)": 5목 완성 / 상대 사 막기 / 내 VCF / 상대 VCF 차단을 규칙 엔진으로 처리 (끄면 모델 수만)
- "VCT 사용": 사 또는 삼급 위협을 이어 이기는 수순을 루트와 탐색 트리 안에서 찾음 (--vct-depth 깊이, 0 으로 띄우면 4)
- "탐색 (MCTS)": 가치 헤드가 있는 모델(config v2)이면 PUCT 탐색으로 수를 고름
- "제한 방식" 버튼: 탐색을 시간(0.2 ~ 5.0초)으로 끊을지, 횟수(100 ~ 4000회, 100 단위)로 끊을지 고름
- "랜덤성(온도)": 0 = 항상 1순위. 탐색을 쓰면 방문 횟수에, 아니면 모델 확률에 적용
- "확률 보기": 지금 둘 차례 기준 모델의 확률 분포를 판 위에 표시
- 상태 표시의 "모델 평가" 는 수읽기 없는 모델 승률, "AI 판단" 의 승률은 탐색을 거친 값
- AI 는 별도 스레드에서 생각한다 (그동안 새 게임 / 무르기는 잠김)
- 탐색 중에는 0.1초마다 "지금 탐색이 많이 들여다본 수" 를 초록 점으로 표시 (크기 = 방문 비율)
- 기보 저장: 판이 끝나면 (또는 끝나기 전에 새 게임 / 창 닫기) --log-dir 에 한 판씩 json 으로 남긴다
  (설정, 시작 국면, 수순, AI 수마다 이유 / 탐색 승률 / 탐색 횟수)
- --start: 이 국면에서 시작 (새 게임도 이 국면으로, 무르기는 이 국면까지만)

사용 (train 폴더에서)
    uv run python play_gui.py                     # models/ 안의 가장 최근 export 폴더 사용
    uv run python play_gui.py --model models/20261202_224817
    uv run python play_gui.py --vct-depth 4 --start "7,7 8,8 8,9 6,9 5,10 9,8"   # x,y 를 둔 순서대로 (흑부터)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QHBoxLayout, QLabel, QMainWindow,
                               QPushButton, QRadioButton, QSlider, QVBoxLayout, QWidget)

from engine import AI, BLACK, EMPTY, WHITE, Game, N, latest_export
from opening_book import OpeningBook


class Thinker(QThread):
    """AI 의 수 계산을 UI 스레드 밖에서 돌린다 (탐색은 한 수에 몇 초씩 걸릴 수 있음)"""
    done = Signal(int)
    progress = Signal(object)  # 탐색 중간 상태 {수: 방문 횟수}

    def __init__(self, ai: AI, game: Game) -> None:
        super().__init__()
        self.ai, self.game = ai, game

    def run(self) -> None:
        self.ai.on_progress = self.progress.emit
        try:
            move = self.ai.choose(self.game)
        finally:
            self.ai.on_progress = None
        self.done.emit(move)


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

        # 탐색이 지금 들여다보는 수 (방문 비율)
        visits = self.w.thinking
        if visits:
            total, peak = sum(visits.values()), max(visits.values())
            qp.setPen(Qt.PenStyle.NoPen)
            for i, n in visits.items():
                if g.board[i] == EMPTY:
                    qp.setBrush(QColor(20, 150, 60, int(70 + 150 * n / peak)))
                    r = 2.5 + 7.5 * (n / peak) ** 0.5
                    qp.drawEllipse(self.cell_center(i), r, r)
            qp.setPen(QColor("#0b5d24"))
            qp.setFont(QFont("Segoe UI", 7, QFont.Weight.Bold))
            for i, n in visits.items():
                if g.board[i] == EMPTY and n >= 0.1 * total:
                    pt = self.cell_center(i)
                    qp.drawText(QRectF(pt.x() - 18, pt.y() - 21, 36, 12), Qt.AlignmentFlag.AlignCenter, f"{n / total * 100:.0f}%")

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
    SIMS_TIME_CAP = 60.0  # 횟수로 제한할 때의 시간 상한 (초). GPU 를 다른 작업이 쓰고 있어 느릴 때 끝없이 기다리지 않게

    def __init__(self, ai: AI, start_moves: list[int] | None = None, log_dir: Path | None = None) -> None:
        super().__init__()
        self.ai = ai
        self.start_moves = list(start_moves or [])
        self.log_dir = log_dir
        self.game = Game()
        self.human = BLACK
        self.ai_log: list[dict] = []   # 이번 판 AI 수마다 {ply, move, reason, winrate, sims, seconds}
        self.undos = 0
        self.saved_path: Path | None = None  # 이번 판을 저장한 파일 (저장 전이면 None)
        self.thinker: Thinker | None = None  # AI 가 생각 중이면 그 스레드
        self.shown_probs: list[float] | None = None
        self.thinking: dict[int, int] | None = None  # AI 가 탐색 중일 때 {수: 방문 횟수} (초록 점으로 표시)
        self.setWindowTitle(f"오목 vs AI ({ai.name}, {ai.backend})")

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
        self.new_btn, self.undo_btn = new_btn, undo_btn = QPushButton("새 게임"), QPushButton("무르기")
        new_btn.clicked.connect(self.new_game)
        undo_btn.clicked.connect(self.undo)
        self.prob_box = QCheckBox("모델 확률 보기")
        self.prob_box.toggled.connect(self.refresh)
        self.search_box = QCheckBox("수읽기 (VCF) 사용")
        self.search_box.setChecked(True)
        self.search_box.toggled.connect(lambda on: setattr(self.ai, "use_search", on))
        # VCT: 켜면 --vct-depth 의 깊이 (0 으로 띄웠으면 4) 로 본다
        self.vct_on_depth = self.ai.vct_depth or 4
        self.vct_box = QCheckBox(f"VCT 사용 (깊이 {self.vct_on_depth})")
        self.vct_box.setChecked(self.ai.vct_depth > 0)
        self.vct_box.toggled.connect(lambda on: setattr(self.ai, "vct_depth", self.vct_on_depth if on else 0))
        # 오프닝 북: --book 으로 띄웠을 때만 켤 수 있다 (켜면 북에 있는 판에서는 탐색 없이 북의 수)
        self.book = self.ai.book
        self.book_box = QCheckBox(f"오프닝 북 사용 ({len(self.book):,}국면)" if self.book else "오프닝 북 (--book 으로 띄우면 사용)")
        self.book_box.setChecked(self.book is not None)
        self.book_box.setEnabled(self.book is not None)
        self.book_box.toggled.connect(lambda on: setattr(self.ai, "book", self.book if on else None))
        self.mcts_box = QCheckBox("탐색 (MCTS) 사용")
        self.mcts_box.setChecked(self.ai.use_mcts)
        self.mcts_box.setEnabled(self.ai.search is not None)  # 가치 헤드가 없는 모델은 탐색 불가
        self.mcts_box.toggled.connect(lambda on: setattr(self.ai, "use_mcts", on))
        # 탐색 제한: 시간 (0.2 ~ 5.0 초, 0.1 단위) 또는 횟수 (100 ~ 4000 회, 100 단위). 버튼으로 전환
        self.limit_btn = QPushButton()
        self.limit_btn.setCheckable(True)  # 눌린 상태 = 횟수로 제한
        self.limit_label = QLabel()
        self.time_slider = QSlider(Qt.Orientation.Horizontal)
        self.time_slider.setRange(2, 50)
        self.time_slider.setValue(10)
        self.sims_slider = QSlider(Qt.Orientation.Horizontal)
        self.sims_slider.setRange(1, 40)
        self.sims_slider.setPageStep(5)
        self.sims_slider.setValue(10)
        for w in (self.limit_btn, self.time_slider, self.sims_slider):
            w.setEnabled(self.ai.search is not None)
        self.limit_btn.toggled.connect(self.apply_limit)
        self.time_slider.valueChanged.connect(self.apply_limit)
        self.sims_slider.valueChanged.connect(self.apply_limit)
        self.apply_limit()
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
        side.addWidget(self.vct_box)
        side.addWidget(self.book_box)
        side.addWidget(self.mcts_box)
        side.addWidget(self.limit_btn)
        side.addWidget(self.limit_label)
        side.addWidget(self.time_slider)
        side.addWidget(self.sims_slider)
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

    def apply_limit(self, *_) -> None:
        """제한 방식 버튼 / 슬라이더 값을 AI 에 반영 (다음 수부터 적용)"""
        by_sims = self.limit_btn.isChecked()
        self.limit_btn.setText("제한 방식: 횟수  (누르면 시간)" if by_sims else "제한 방식: 시간  (누르면 횟수)")
        self.time_slider.setVisible(not by_sims)
        self.sims_slider.setVisible(by_sims)
        if by_sims:
            sims = self.sims_slider.value() * 100
            self.ai.think_time, self.ai.max_sims = self.SIMS_TIME_CAP, sims
            self.limit_label.setText(f"생각 횟수: <b>{sims:,}</b>회")
        else:
            t = self.time_slider.value() / 10
            self.ai.think_time, self.ai.max_sims = t, 1_000_000
            self.limit_label.setText(f"생각 시간: <b>{t:.1f}</b>초")

    def is_human_turn(self) -> bool:
        return self.game.winner is None and self.game.to_move == self.human

    def new_game(self) -> None:
        if hasattr(self, "game") and self.saved_path is None:
            self.save_game()  # 끝나지 않은 판도 남긴다
        self.game = Game()
        for m in self.start_moves:
            self.game.play(m)
        self.ai_log, self.undos, self.saved_path = [], 0, None
        self.human = BLACK if self.color_group.checkedId() == 0 else WHITE
        self.refresh()
        self.schedule_ai()

    def undo(self) -> None:
        # 내 차례로 돌아올 때까지 되돌림 (AI 수 + 내 수). 시작 국면 밑으로는 안 내려감
        start = len(self.start_moves)
        if len(self.game.moves) <= start:
            return
        self.game.undo()
        while len(self.game.moves) > start and self.game.to_move != self.human:
            self.game.undo()
        self.ai_log = [e for e in self.ai_log if e["ply"] < len(self.game.moves)]
        self.undos += 1
        self.saved_path = None  # 끝난 판을 무르고 이어 두면 새로 저장
        self.refresh()
        self.schedule_ai()

    def save_game(self) -> None:
        """이번 판을 log_dir 에 json 하나로 저장 (시작 국면 뒤로 둔 수가 없으면 저장 안 함)"""
        g = self.game
        if self.log_dir is None or len(g.moves) <= len(self.start_moves):
            return
        xy = lambda m: [m % N, m // N]
        name = {BLACK: "흑", WHITE: "백"}
        result = ("진행 중" if g.winner is None else "무승부" if g.winner == 0 else
                  f"{name[g.winner]} 승 ({'사람' if g.winner == self.human else 'AI'})")
        rec = {
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": self.ai.name, "vct_depth": self.ai.vct_depth, "book": self.ai.book is not None, "temperature": self.ai.temperature,
            "limit": (f"{self.ai.max_sims}회" if self.limit_btn.isChecked() else f"{self.ai.think_time}초"),
            "use_search": self.ai.use_search, "use_mcts": self.ai.use_mcts,
            "human": name[self.human], "start_moves": [xy(m) for m in self.start_moves],
            "moves": [xy(m) for m in g.moves], "winner": g.winner, "result": result, "undos": self.undos,
            "ai_moves": self.ai_log,
        }
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / time.strftime("%Y%m%d_%H%M%S.json")
        path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        self.saved_path = path

    def human_move(self, i: int) -> None:
        g = self.game
        if not self.is_human_turn() or g.board[i] != EMPTY:
            return
        if g.to_move == BLACK and g.is_forbidden(i):
            self.status.setText("<span style='color:#c0392b'>금수 자리입니다 (장목 / 4-4 / 3-3).</span>")
            return
        g.play(i)
        if g.winner is not None:
            self.save_game()
        self.refresh()
        self.schedule_ai()

    def schedule_ai(self) -> None:
        if self.game.winner is None and self.game.to_move != self.human:
            QTimer.singleShot(150, self.ai_move)

    def ai_move(self) -> None:
        g = self.game
        if g.winner is not None or g.to_move == self.human or self.thinker is not None:
            return
        # 생각하는 동안 판이 바뀌면 안 되므로 새 게임 / 무르기를 잠그고, 판의 복사본을 넘긴다
        self.new_btn.setEnabled(False)
        self.undo_btn.setEnabled(False)
        self.thinker = Thinker(self.ai, g.copy())
        self.thinker.done.connect(self.ai_done)
        self.thinker.progress.connect(self.ai_progress)
        self.thinker.start()
        self.refresh()

    def ai_progress(self, visits: dict[int, int]) -> None:
        if self.thinker is not None:
            self.thinking = visits
            self.view.update()

    def ai_done(self, move: int) -> None:
        self.thinker.wait()
        self.thinker = None
        self.thinking = None
        self.new_btn.setEnabled(True)
        self.undo_btn.setEnabled(True)
        r = self.ai.last_result
        self.ai_log.append({"ply": len(self.game.moves), "move": [move % N, move // N], "reason": self.ai.last_reason,
                            "winrate": None if r is None else round(r.winrate, 4),
                            "sims": None if r is None else r.sims, "seconds": None if r is None else round(r.seconds, 2)})
        self.game.play(move)
        if self.game.winner is not None:
            self.save_game()
        self.refresh()

    def closeEvent(self, e) -> None:
        if self.thinker is not None:  # 생각 중인 스레드가 끝난 뒤 닫는다
            self.thinker.done.disconnect()
            self.thinker.progress.disconnect()
            self.thinker.wait()
        if self.saved_path is None:
            self.save_game()
        super().closeEvent(e)

    def refresh(self) -> None:
        g = self.game
        self.shown_probs = self.ai.probs(g) if self.prob_box.isChecked() and g.winner is None and g.moves else None
        name = {BLACK: "흑", WHITE: "백"}
        if g.winner is None:
            who = "당신" if g.to_move == self.human else "AI 생각 중…" if self.thinker is not None else "AI"
            text = f"{len(g.moves) + 1}수째 — <b>{name[g.to_move]}</b> 차례 ({who})"
            value = self.ai.evaluate(g)[1]
            if value is not None:
                text += f"<br>모델 평가: {name[g.to_move]} 승률 {value * 100:.0f}%"
        elif g.winner == 0:
            text = "<b>무승부</b>"
        else:
            text = f"<b>{name[g.winner]} 승리!</b> ({'당신' if g.winner == self.human else 'AI'})"
        if g.moves:
            last = g.moves[-1]
            text += f"<br>마지막 수: ({last % N}, {last // N})"
            if len(g.moves) % 2 == (0 if self.human == BLACK else 1) and self.ai.last_reason:
                text += f"<br><small>AI 판단: {self.ai.last_reason}</small>"
        if self.saved_path is not None:
            text += f"<br><small>기보 저장: {self.saved_path.name}</small>"
        self.status.setText(text)
        self.view.update()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None, help="export 폴더 (model_structure.json + model_weights.pt)")
    p.add_argument("--vct-depth", type=int, default=0,
                   help="AI 의 VCT 깊이 (자유 위협 수, 0 = 꺼진 채로 시작). 화면의 'VCT 사용' 으로 켜고 끈다 (0 으로 띄우면 켤 때 깊이 4). "
                        "켜면 루트에서 내 VCT / 상대 VCT 회피, 탐색 트리 안에서도 VCT 검사")
    p.add_argument("--book", nargs="*", default=None, help="오프닝 북 (make_opening_book.py 의 json, 흑 북 / 백 북 여러 개 가능)")
    p.add_argument("--start", default="", help='시작 국면: 둔 순서대로 "x,y x,y ..." (흑부터)')
    p.add_argument("--log-dir", default=str(Path(__file__).parent.parent / "scratch" / "gui_games"),
                   help="기보 저장 폴더 (빈 문자열이면 저장 안 함)")
    args = p.parse_args()
    model_dir = Path(args.model) if args.model else latest_export(Path(__file__).parent / "models")
    start, check = [], Game()
    for tok in args.start.split():
        x, y = map(int, tok.split(","))
        m = y * N + x
        if not (0 <= x < N and 0 <= y < N) or check.board[m] != EMPTY or check.winner is not None:
            sys.exit(f"--start 의 수 {tok} 를 둘 수 없습니다")
        check.play(m)
        start.append(m)
    app = QApplication(sys.argv)
    ai = AI(model_dir)
    ai.vct_depth = args.vct_depth
    if args.book:
        ai.book = OpeningBook.load(*args.book)
    win = MainWindow(ai, start, Path(args.log_dir) if args.log_dir else None)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
