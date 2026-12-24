"""화면 부품: 피아노 롤, 건반, 슬라이더 줄, 선택 버튼."""
from __future__ import annotations

from bisect import bisect_left
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QButtonGroup, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
                               QSlider, QVBoxLayout, QWidget)

from .keymap import is_black, pitch_name

BG, SURFACE, RAISED, BORDER = "#15171c", "#1d2027", "#282c35", "#323743"
TEXT, MUTED, ACCENT, PEDAL = "#eceef2", "#a0a7b4", "#ff8a65", "#7aa7ff"

CHECK = (Path(__file__).parent / "assets" / "check.svg").as_posix()

STYLE = f"""
* {{ font-family: "Segoe UI Variable Text", "Segoe UI", "Malgun Gothic"; font-size: 13px; color: {TEXT}; }}
QMainWindow, QWidget#root {{ background: {BG}; }}
QToolTip {{ background: {RAISED}; border: 1px solid {BORDER}; padding: 4px; }}
QWidget#card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; }}
QLabel {{ background: transparent; }}
QLabel#brand {{ font-size: 18px; font-weight: 700; }}
QLabel#title {{ font-size: 20px; font-weight: 600; }}
QLabel#section {{ font-size: 14px; font-weight: 600; }}
QLabel#muted, QLabel#value {{ color: {MUTED}; }}
QLabel#status {{ color: {MUTED}; background: {SURFACE}; border: 1px solid {BORDER};
    border-radius: 13px; padding: 4px 12px; }}
QPushButton {{ background: {RAISED}; border: 1px solid {BORDER}; border-radius: 8px; padding: 8px 14px; }}
QPushButton:hover {{ background: #323743; }}
QPushButton:focus {{ border-color: {TEXT}; }}
QPushButton:disabled {{ color: #666d7a; background: {SURFACE}; }}
QPushButton#primary {{ background: {ACCENT}; color: #20100a; border: 1px solid {ACCENT}; font-weight: 600; padding: 10px 20px; }}
QPushButton#primary:hover {{ background: #ffa385; }}
QPushButton#primary:focus {{ border-color: {TEXT}; }}
QPushButton#primary:disabled {{ background: {RAISED}; color: #666d7a; border-color: {BORDER}; }}
QPushButton#segment {{ padding: 6px 4px; border-radius: 6px; background: transparent; border: 1px solid transparent; color: {MUTED}; }}
QPushButton#segment:hover {{ color: {TEXT}; }}
QPushButton#segment:focus {{ border-color: {MUTED}; }}
QPushButton#segment:checked {{ background: #3b414f; color: {TEXT}; }}
QPushButton#link {{ background: transparent; border: 1px solid transparent; color: {MUTED}; padding: 4px 0; text-align: left; }}
QPushButton#link:hover {{ color: {TEXT}; }}
QPushButton#link:focus {{ border-color: {MUTED}; }}
QWidget#segments {{ background: {BG}; border-radius: 8px; }}
QSlider {{ background: transparent; min-height: 20px; }}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::sub-page:horizontal:disabled {{ background: {BORDER}; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; background: {TEXT}; }}
QSlider::handle:horizontal:focus {{ background: {ACCENT}; }}
QSlider::handle:horizontal:disabled {{ background: #666d7a; }}
QCheckBox {{ spacing: 8px; background: transparent; padding: 2px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1px solid #5b6372; background: {BG}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url("{CHECK}"); }}
QCheckBox:focus {{ color: {ACCENT}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 30px; margin: 1px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; height: 0; }}
QMessageBox {{ background: {SURFACE}; }}
"""


class PianoRoll(QWidget):
    """음표가 오른쪽에서 왼쪽으로 흐르는 피아노 롤. 아래 줄은 페달입니다."""

    WINDOW = 8.0
    LANE = 26

    def __init__(self):
        super().__init__()
        self.notes, self.starts, self.spans = [], [], []
        self.longest = 0.0
        self.position = 0.0
        self.low, self.high = 36, 96
        self.message = "MIDI 파일을 여기에 끌어다 놓으세요"
        self.setMinimumHeight(220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_performance(self, perf):
        self.notes = perf.notes if perf else []
        self.starts = [n.start for n in self.notes]
        self.longest = max((n.duration for n in self.notes), default=0.0)
        self.spans, start = [], None
        for t, down in perf.pedal if perf else []:
            if down:
                start = t
            elif start is not None:
                self.spans.append((start, t))
                start = None
        if self.notes:
            self.low = min(n.pitch for n in self.notes) - 2
            self.high = max(n.pitch for n in self.notes) + 2
        self.update()

    def set_position(self, position):
        if position != self.position:
            self.position = position
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        if not self.notes:
            p.setPen(QColor(MUTED))
            font = QFont(self.font())
            font.setPixelSize(16)
            p.setFont(font)
            p.drawText(self.rect(), Qt.AlignCenter, self.message)
            return
        body = h - self.LANE - 6
        head = w * 0.25
        scale = w / self.WINDOW
        first = self.position - head / scale
        last = first + self.WINDOW
        row = body / (self.high - self.low + 1)

        p.setPen(QPen(QColor("#262a33"), 1))
        for pitch in range(self.low, self.high + 1):
            if pitch % 12 == 0:
                y = body - (pitch - self.low) * row
                p.drawLine(QPointF(0, y), QPointF(w, y))
        font = QFont(self.font())
        font.setPixelSize(11)
        p.setFont(font)

        p.setPen(Qt.NoPen)
        i = bisect_left(self.starts, first - self.longest)
        while i < len(self.notes) and self.starts[i] < last:
            n = self.notes[i]
            i += 1
            if n.end < first:
                continue
            x = (n.start - first) * scale
            y = body - (n.pitch - self.low + 1) * row
            color = QColor("#c96a4b" if is_black(n.pitch) else ACCENT)
            if n.start <= self.position < n.end:
                color = QColor("#fff1ea")
            elif n.end <= self.position:
                color.setAlpha(90)
            p.setBrush(color)
            p.drawRoundedRect(QRectF(x, y + 0.5, max(3.0, n.duration * scale - 1), max(2.5, row - 1)), 2, 2)

        top = h - self.LANE
        p.setBrush(QColor(BG))
        p.drawRoundedRect(QRectF(0, top, w, self.LANE), 6, 6)
        for a, b in self.spans:
            if b < first or a > last:
                continue
            color = QColor(PEDAL)
            color.setAlpha(255 if a <= self.position < b else 130)
            p.setBrush(color)
            p.drawRoundedRect(QRectF((a - first) * scale, top + 9, max(2.0, (b - a) * scale), 8), 3, 3)

        p.setPen(QPen(QColor(TEXT), 1.5))
        p.drawLine(QPointF(head, 0), QPointF(head, h))
        p.setPen(QColor(MUTED))
        for pitch in range(self.low, self.high + 1):
            if pitch % 12 == 0:
                p.drawText(QPointF(6, body - (pitch - self.low) * row - 3), pitch_name(pitch))


class Keyboard(QWidget):
    def __init__(self):
        super().__init__()
        self.active = frozenset()
        self.low, self.high = 36, 96
        self.setFixedHeight(58)

    def set_range(self, low, high):
        self.low, self.high = low, high
        self.update()

    def set_active(self, active):
        if active != self.active:
            self.active = active
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        whites = [k for k in range(self.low, self.high + 1) if not is_black(k)]
        width = self.width() / len(whites)
        shown = {_fold(a, self.low, self.high) for a in self.active}
        p.setPen(Qt.NoPen)
        for i, k in enumerate(whites):
            p.setBrush(QColor(ACCENT if k in shown else "#dfe2e8"))
            p.drawRoundedRect(QRectF(i * width + 0.5, 0, width - 1, self.height()), 2, 2)
        for i, k in enumerate(whites):
            if is_black(k + 1) and k + 1 <= self.high:
                p.setBrush(QColor("#e0623b" if k + 1 in shown else "#1b1d23"))
                p.drawRoundedRect(QRectF((i + 1) * width - width * 0.3, 0, width * 0.6,
                                         self.height() * 0.62), 2, 2)


def _fold(p, low, high):
    while p < low:
        p += 12
    while p > high:
        p -= 12
    return p


class SliderRow(QWidget):
    changed = Signal(int)

    def __init__(self, name, low, high, default, fmt, tip=""):
        super().__init__()
        self.fmt, self.default = fmt, default
        self.label, self.value = QLabel(name), QLabel()
        self.value.setObjectName("value")
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(low, high)
        self.slider.setAccessibleName(name)
        if tip:
            self.setToolTip(tip)
        top = QHBoxLayout()
        top.addWidget(self.label)
        top.addStretch()
        top.addWidget(self.value)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        box.addLayout(top)
        box.addWidget(self.slider)
        self.slider.valueChanged.connect(self._update)
        self.slider.setValue(default)
        self._update(default)

    def _update(self, v):
        self.value.setText(self.fmt(v))
        self.changed.emit(v)

    def mouseDoubleClickEvent(self, _):
        self.slider.setValue(self.default)

    def get(self):
        return self.slider.value()

    def set(self, v):
        self.slider.setValue(int(v))


class Segments(QWidget):
    changed = Signal(object)

    def __init__(self, options, default):
        super().__init__()
        self.setObjectName("segments")
        self.setAttribute(Qt.WA_StyledBackground)
        box = QHBoxLayout(self)
        box.setContentsMargins(3, 3, 3, 3)
        box.setSpacing(2)
        self.group = QButtonGroup(self)
        self.buttons = {}
        for key, text, tip in options:
            b = QPushButton(text)
            b.setObjectName("segment")
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            self.group.addButton(b)
            self.buttons[key] = b
            box.addWidget(b)
            b.toggled.connect(lambda on, k=key: on and self.changed.emit(k))
        self.buttons[default].setChecked(True)

    def get(self):
        return next(k for k, b in self.buttons.items() if b.isChecked())

    def set(self, key):
        if key in self.buttons:
            self.buttons[key].setChecked(True)
