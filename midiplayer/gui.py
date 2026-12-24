"""midiplayer 메인 창."""
from __future__ import annotations

import json
import os
import sys
import threading

from pathlib import Path

from PySide6.QtCore import QObject, QStandardPaths, Qt, QTimer, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (QApplication, QCheckBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QMainWindow, QMessageBox, QPushButton, QScrollArea, QSizePolicy,
                               QSlider, QVBoxLayout, QWidget)

from . import winput
from .engine import Performance, Project, Settings
from .keymap import key_range
from .midi_io import save_midi
from .player import Player, RobloxOutput, SynthOutput
from .widgets import STYLE, Keyboard, PianoRoll, Segments, SliderRow

HOTKEYS = {0x75: "F6", 0x76: "F7", 0x77: "F8"}
ASSETS = Path(__file__).parent / "assets"


def clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


def label(text, name="", wrap=False):
    w = QLabel(text)
    if name:
        w.setObjectName(name)
    w.setWordWrap(wrap)
    return w


def card():
    w = QWidget()
    w.setObjectName("card")
    w.setAttribute(Qt.WA_StyledBackground)
    box = QVBoxLayout(w)
    box.setContentsMargins(16, 14, 16, 14)
    box.setSpacing(10)
    return w, box


class Bridge(QObject):
    """다른 스레드의 알림을 화면 스레드로 옮깁니다."""
    state = Signal(str, str)
    hotkey = Signal(str)
    loaded = Signal(int, object, str)
    rendered = Signal(int, object, str)


class SeekSlider(QSlider):
    """누른 위치로 바로 이동하는 재생 막대."""

    def mousePressEvent(self, e):
        self.setSliderDown(True)
        self._move(e)

    def mouseMoveEvent(self, e):
        self._move(e)

    def mouseReleaseEvent(self, e):
        self._move(e)
        self.setSliderDown(False)

    def _move(self, e):
        ratio = min(1.0, max(0.0, (e.position().x() - 7) / max(1, self.width() - 14)))
        self.setSliderPosition(round(ratio * self.maximum()))


class MainWindow(QMainWindow):
    def __init__(self, settings_path: Path | None = None, hotkeys: bool = True):
        super().__init__()
        self.setWindowTitle("midiplayer")
        self.setAcceptDrops(True)
        self.resize(1080, 720)
        self.setMinimumSize(900, 560)
        self.settings_path = settings_path or Path(QStandardPaths.writableLocation(
            QStandardPaths.AppDataLocation)) / "settings.json"
        self.project: Project | None = None
        self.performance: Performance | None = None
        self.output_kind = ""
        self.state = "stopped"
        self.ticket = 0

        self.bridge = Bridge()
        self.bridge.state.connect(self._on_state)
        self.bridge.hotkey.connect(self._on_hotkey)
        self.bridge.loaded.connect(self._on_loaded)
        self.bridge.rendered.connect(self._on_rendered)
        self.player = Player(self.bridge.state.emit)

        self._build()
        self._load_settings()
        self.delay = QTimer(self, singleShot=True, interval=250)
        self.delay.timeout.connect(self._render)
        self._connect_settings()
        self.frame = QTimer(self, interval=16)
        self.frame.timeout.connect(self._tick)
        self.watch = QTimer(self, interval=700)
        self.watch.timeout.connect(self._update_status)
        self.watch.start()

        self.hotkeys = None
        if hotkeys:
            self.hotkeys = winput.Hotkeys(HOTKEYS, self.bridge.hotkey.emit)
            self.hotkeys.start()
            self.hotkeys.ready.wait(1)
        self._refresh_buttons()
        self._update_status()

    # ---------- 화면 구성 ----------
    def _build(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(18, 14, 18, 18)
        outer.setSpacing(12)

        header = QHBoxLayout()
        header.addWidget(label("midiplayer", "brand"))
        header.addStretch()
        self.status = label("", "status")
        header.addWidget(self.status)
        self.open_button = QPushButton("MIDI 열기")
        self.open_button.setShortcut("Ctrl+O")
        self.open_button.setToolTip("Ctrl+O")
        self.open_button.clicked.connect(self._choose_file)
        self.export_button = QPushButton("MIDI로 저장")
        self.export_button.setToolTip("휴머나이즈와 페달이 적용된 결과를 MIDI 파일로 저장합니다")
        self.export_button.clicked.connect(self._export)
        header.addSpacing(6)
        header.addWidget(self.open_button)
        header.addWidget(self.export_button)
        outer.addLayout(header)

        columns = QHBoxLayout()
        columns.setSpacing(14)
        outer.addLayout(columns, 1)

        left, box = card()
        columns.addWidget(left, 1)
        self.title = label("재생할 곡이 없습니다", "title")
        self.title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.info = label("파일만 넣으면 휴머나이즈와 페달이 자동으로 적용됩니다.", "muted", True)
        box.addWidget(self.title)
        box.addWidget(self.info)
        self.roll = PianoRoll()
        self.keyboard = Keyboard()
        box.addWidget(self.roll, 1)
        box.addWidget(self.keyboard)

        seek_row = QHBoxLayout()
        self.now = label("0:00", "muted")
        self.total = label("0:00", "muted")
        self.seek = SeekSlider(Qt.Horizontal)
        self.seek.setRange(0, 1000)
        self.seek.setAccessibleName("재생 위치")
        self.seek.sliderReleased.connect(self._seek_released)
        self.seek.actionTriggered.connect(lambda _: QTimer.singleShot(0, self._seek_key))
        seek_row.addWidget(self.now)
        seek_row.addWidget(self.seek, 1)
        seek_row.addWidget(self.total)
        box.addLayout(seek_row)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        self.play_button = QPushButton("로블록스에서 연주 (F6)")
        self.play_button.setObjectName("primary")
        self.play_button.clicked.connect(lambda: self._toggle("roblox"))
        self.preview_button = QPushButton("미리 듣기 (F7)")
        self.preview_button.clicked.connect(lambda: self._toggle("synth"))
        self.stop_button = QPushButton("정지 (F8)")
        self.stop_button.clicked.connect(self._stop)
        controls.addWidget(self.play_button)
        controls.addWidget(self.preview_button)
        controls.addWidget(self.stop_button)
        controls.addStretch()
        box.addLayout(controls)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(330)
        panel = QWidget()
        side = QVBoxLayout(panel)
        side.setContentsMargins(0, 0, 6, 0)
        side.setSpacing(12)
        scroll.setWidget(panel)
        columns.addWidget(scroll)

        percent = lambda v: f"{v}%"
        w, box = card()
        box.addWidget(label("휴머나이즈", "section"))
        self.humanize = SliderRow("강도", 0, 150, 100, lambda v: "끔" if v == 0 else percent(v),
                                  "0이면 원본 그대로 연주합니다. 더블클릭하면 기본값으로 돌아갑니다.")
        self.auto_strength = QCheckBox("사람이 친 MIDI면 약하게")
        self.auto_strength.setToolTip("이미 사람이 연주한 MIDI를 감지하면 강도를 자동으로 낮춥니다")
        self.auto_strength.setChecked(True)
        self.more = QPushButton("세부 조절 펼치기")
        self.more.setObjectName("link")
        self.more.setCheckable(True)
        self.detail = QWidget()
        detail = QVBoxLayout(self.detail)
        detail.setContentsMargins(0, 0, 0, 0)
        detail.setSpacing(10)
        self.tempo = SliderRow("템포 흔들림", 0, 200, 100, percent, "프레이즈에 따라 빨라지고 느려지는 정도")
        self.timing = SliderRow("음별 타이밍", 0, 200, 100, percent, "화음 속 음들이 조금씩 어긋나는 정도")
        self.articulation = SliderRow("음 길이 변화", 0, 200, 100, percent, "음을 짧게 끊거나 이어 치는 정도")
        self.reseed = QPushButton("다른 느낌으로 다시 만들기")
        self.reseed.setToolTip("같은 설정에서 다른 연주를 새로 만듭니다")
        self.seed = 1
        for row in (self.tempo, self.timing, self.articulation, self.reseed):
            detail.addWidget(row)
        self.detail.hide()
        self.more.toggled.connect(self._toggle_detail)
        for item in (self.humanize, self.auto_strength, self.more, self.detail):
            box.addWidget(item)
        side.addWidget(w)

        w, box = card()
        box.addWidget(label("서스테인 페달", "section"))
        self.pedal = Segments([("auto", "자동", "MIDI에 페달이 있으면 그대로, 없으면 AI가 만듭니다"),
                               ("ai", "AI", "항상 AI가 페달을 만듭니다"),
                               ("midi", "원본", "MIDI에 기록된 페달만 씁니다"),
                               ("off", "끄기", "페달을 쓰지 않습니다")], "auto")
        self.density = SliderRow("AI 페달 양", -100, 100, 0,
                                 lambda v: "기본" if v == 0 else f"{v:+d}", "왼쪽은 담백하게, 오른쪽은 풍성하게")
        self.pedal_toggle = QCheckBox("누를 때마다 켜고 꺼지는 게임")
        self.pedal_toggle.setToolTip("기본은 스페이스바를 누르는 동안 페달이 유지되는 방식입니다")
        for item in (self.pedal, self.density, self.pedal_toggle):
            box.addWidget(item)
        side.addWidget(w)

        w, box = card()
        box.addWidget(label("연주", "section"))
        self.keys = Segments([("61", "61건반", "대부분의 로블록스 피아노"),
                              ("88", "88건반", "Ctrl 키로 양 끝 음역을 지원하는 피아노")], "61")
        self.speed = SliderRow("속도", 50, 200, 100, percent)
        self.transpose = SliderRow("조옮김", -12, 12, 0, lambda v: "없음" if v == 0 else f"{v:+d} 반음")
        self.auto_octave = QCheckBox("음역에 맞춰 옥타브 자동 이동")
        self.auto_octave.setChecked(True)
        self.focus_only = QCheckBox("로블록스 창에서만 입력")
        self.focus_only.setChecked(True)
        self.focus_only.setToolTip("다른 창으로 전환하면 연주를 잠시 멈춰 엉뚱한 곳에 글자가 입력되지 않습니다")
        self.countdown = QCheckBox("시작 전 3초 기다리기")
        self.countdown.setChecked(True)
        for item in (self.keys, self.speed, self.transpose, self.auto_octave, self.focus_only,
                     self.countdown):
            box.addWidget(item)
        side.addWidget(w)

        self.track_card, box = card()
        box.addWidget(label("트랙", "section"))
        self.track_box = QVBoxLayout()
        self.track_box.setSpacing(4)
        box.addLayout(self.track_box)
        self.track_card.hide()
        side.addWidget(self.track_card)
        side.addStretch()

    def _toggle_detail(self, on):
        self.detail.setVisible(on)
        self.more.setText("세부 조절 접기" if on else "세부 조절 펼치기")

    # ---------- 설정 ----------
    def _sliders(self):
        return {"humanize": self.humanize, "tempo": self.tempo, "timing": self.timing,
                "articulation": self.articulation, "density": self.density, "speed": self.speed}

    def _checks(self):
        return {"auto_strength": self.auto_strength, "pedal_toggle": self.pedal_toggle,
                "auto_octave": self.auto_octave, "focus_only": self.focus_only,
                "countdown": self.countdown}

    def _connect_settings(self):
        soon = lambda *_: self.delay.start()
        for row in (*self._sliders().values(), self.transpose):
            row.changed.connect(soon)
        for item in (self.auto_strength, self.auto_octave):
            item.toggled.connect(soon)
        self.pedal.changed.connect(soon)
        self.keys.changed.connect(lambda k: self.keyboard.set_range(*key_range(int(k))))
        self.keys.changed.connect(soon)
        self.pedal.changed.connect(lambda k: self.density.setEnabled(k in ("auto", "ai")))
        self.reseed.clicked.connect(self._new_seed)

    def _new_seed(self):
        self.seed += 1
        self.delay.start()

    def settings(self) -> Settings:
        s = {k: v.get() / 100 for k, v in self._sliders().items()}
        return Settings(keys=int(self.keys.get()), speed=s["speed"], transpose=self.transpose.get(),
                        auto_octave=self.auto_octave.isChecked(), humanize=s["humanize"],
                        tempo=s["tempo"], timing=s["timing"], articulation=s["articulation"],
                        auto_strength=self.auto_strength.isChecked(), pedal_mode=self.pedal.get(),
                        pedal_density=s["density"], seed=self.seed)

    def _load_settings(self):
        try:
            data = json.loads(self.settings_path.read_text("utf-8"))
            for name, row in self._sliders().items():
                if name != "speed":           # 속도와 조옮김은 곡마다 다르므로 저장하지 않습니다
                    row.set(data.get(name, row.default))
            for name, box in self._checks().items():
                box.setChecked(bool(data.get(name, box.isChecked())))
            self.pedal.set(data.get("pedal"))
            self.keys.set(data.get("keys"))
        except (OSError, ValueError, TypeError, AttributeError):
            pass                              # 첫 실행이거나 파일이 손상됨: 기본값 사용
        self.keyboard.set_range(*key_range(int(self.keys.get())))
        self.density.setEnabled(self.pedal.get() in ("auto", "ai"))

    def _save_settings(self):
        data = {k: v.get() for k, v in self._sliders().items() if k != "speed"}
        data.update({k: v.isChecked() for k, v in self._checks().items()})
        data.update(pedal=self.pedal.get(), keys=self.keys.get())
        try:
            self.settings_path.parent.mkdir(parents=True, exist_ok=True)
            self.settings_path.write_text(json.dumps(data, indent=2), "utf-8")
        except OSError:
            pass

    # ---------- 파일 ----------
    def _choose_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "MIDI 열기", "", "MIDI 파일 (*.mid *.midi)")
        if path:
            self.open_file(path)

    def dragEnterEvent(self, e):
        if any(u.toLocalFile().lower().endswith((".mid", ".midi")) for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        for url in e.mimeData().urls():
            if url.toLocalFile().lower().endswith((".mid", ".midi")):
                self.open_file(url.toLocalFile())
                return

    def open_file(self, path: str):
        self._stop()
        self.ticket += 1
        ticket = self.ticket
        self.info.setText("불러오는 중...")

        def job():
            try:
                self.bridge.loaded.emit(ticket, Project(path), "")
            except Exception as exc:
                self.bridge.loaded.emit(ticket, None, str(exc))
        threading.Thread(target=job, daemon=True).start()

    def _on_loaded(self, ticket, project, error):
        if ticket != self.ticket:
            return
        if error:
            self._describe()
            self._warn("파일을 열 수 없습니다", error)
            return
        self.project, self.performance = project, None
        self.roll.set_performance(None)
        self.roll.message = "연주를 준비하는 중..."
        self.player.position = 0.0
        self.title.setText(Path(project.path).stem)
        self.speed.set(100)
        self.transpose.set(0)
        while self.track_box.count():
            self.track_box.takeAt(0).widget().deleteLater()
        for t in project.song.tracks:
            box = QCheckBox(f"{t.name}  ({t.count}음{', 드럼' if t.is_drum else ''})")
            box.setToolTip(t.name)
            box.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            box.setChecked(t.index in project.enabled)
            box.toggled.connect(lambda on, i=t.index: self._toggle_track(i, on))
            self.track_box.addWidget(box)
        self.track_card.setVisible(len(project.song.tracks) > 1)
        self._render()

    def _toggle_track(self, index, on):
        (self.project.enabled.add if on else self.project.enabled.discard)(index)
        self.delay.start()

    def _export(self):
        if not self.performance:
            return
        base = Path(self.project.path)
        path, _ = QFileDialog.getSaveFileName(self, "MIDI로 저장",
                                              str(base.with_name(base.stem + "_midiplayer.mid")),
                                              "MIDI 파일 (*.mid)")
        if not path:
            return
        try:
            save_midi(path, self.performance.notes, self.performance.pedal)
        except (OSError, ValueError) as exc:
            self._warn("저장하지 못했습니다", str(exc))

    def _warn(self, title, text):
        QMessageBox.warning(self, title, text)

    # ---------- 연주 만들기 ----------
    def _render(self):
        if not self.project:
            return
        self.ticket += 1
        ticket, project, settings = self.ticket, self.project, self.settings()

        def job():
            try:
                self.bridge.rendered.emit(ticket, project.render(settings), "")
            except Exception as exc:
                self.bridge.rendered.emit(ticket, None, str(exc))
        threading.Thread(target=job, daemon=True).start()

    def _on_rendered(self, ticket, perf, error):
        if ticket != self.ticket:
            return
        old = self.performance
        self.performance = perf
        self.roll.message = error or self.roll.message
        self.roll.set_performance(perf)
        if perf is None:
            self._stop()
            self.info.setText(error)
        else:
            self._describe()
            self.total.setText(clock(perf.duration))
            ratio = self.player.position / old.duration if old and old.duration else 0.0
            position = ratio * perf.duration
            if self.player.running:            # 연주 중 설정을 바꾸면 같은 곳에서 이어집니다
                paused = self.player.paused
                self._start(self.output_kind, position, countdown=self.state == "countdown")
                if paused:
                    self.player.toggle_pause()
            else:
                self.player.position = position
        self._refresh_buttons()
        self._tick()

    def _describe(self):
        p = self.performance
        if not p or not self.project:
            self.info.setText("파일만 넣으면 휴머나이즈와 페달이 자동으로 적용됩니다.")
            return
        song = self.project.song
        kind = "박자에 딱 맞춘 MIDI" if song.grid_ratio >= 0.85 else "사람이 연주한 MIDI"
        pedal = {"ai": "AI 페달", "midi": "원본 페달", "off": "페달 없음"}[p.pedal_source]
        parts = [f"{song.bpm * self.speed.get() / 100:.0f} BPM", f"{len(p.notes):,}음", kind,
                 f"휴머나이즈 {p.strength * 100:.0f}%", pedal]
        if p.transpose:
            parts.append(f"조옮김 {p.transpose:+d}")
        if p.dropped:
            parts.append(f"겹쳐서 뺀 음 {p.dropped}개")
        self.info.setText("  ·  ".join(parts))

    # ---------- 재생 ----------
    def _toggle(self, kind):
        if not self.performance:
            return
        if self.player.running and self.output_kind == kind:
            self.player.toggle_pause()
            return
        position = self.player.position
        if position >= self.performance.duration - 0.2:
            position = 0.0
        self._start(kind, position, countdown=self.countdown.isChecked())

    def _start(self, kind, position, countdown):
        self.player.stop()
        try:
            if kind == "synth":
                output, wait = SynthOutput(winput.Synth()), 0.0
            else:
                focus = winput.roblox_focused if self.focus_only.isChecked() else None
                output = RobloxOutput(winput.send_keys, focus,
                                      pedal_toggle=self.pedal_toggle.isChecked())
                wait = 3.0 if countdown else 0.0
        except OSError as exc:
            self._warn("재생할 수 없습니다", str(exc))
            return
        self.output_kind = kind
        self.player.play(self.performance, output, position, wait)
        self.frame.start()

    def _stop(self):
        self.player.stop()
        self.player.position = 0.0
        self._tick()

    def _on_hotkey(self, name):
        if name == "F8":
            self._stop()
        else:
            self._toggle("roblox" if name == "F6" else "synth")

    def _on_state(self, state, detail):
        if state in ("stopped", "error") and self.player.running:
            return                             # 이전 연주가 끝났다는 늦은 알림
        self.state, self.state_detail = state, detail
        if state in ("stopped", "error"):
            self.frame.stop()
            if self.performance and self.player.position >= self.performance.duration - 0.2:
                self.player.position = 0.0
            self._tick()
        self._refresh_buttons()
        self._update_status()
        if state == "error":
            self._warn("연주를 멈췄습니다", detail)

    def _refresh_buttons(self):
        ready = self.performance is not None
        for b in (self.play_button, self.preview_button, self.export_button, self.seek):
            b.setEnabled(ready)
        self.stop_button.setEnabled(self.player.running)
        texts = {"roblox": "로블록스에서 연주", "synth": "미리 듣기"}
        for kind, button, key in (("roblox", self.play_button, "F6"),
                                  ("synth", self.preview_button, "F7")):
            text = texts[kind]
            if self.player.running and self.output_kind == kind:
                text = "계속하기" if self.player.paused else "일시정지"
            button.setText(f"{text} ({key})")

    def _update_status(self):
        if self.player.running:
            text = {"countdown": f"{getattr(self, 'state_detail', '')}초 뒤 시작, 로블록스 창을 클릭하세요",
                    "waiting": "로블록스 창을 클릭하면 연주를 이어 갑니다",
                    "paused": "일시정지됨",
                    "playing": "미리 듣는 중" if self.output_kind == "synth" else "연주 중"
                    }.get(self.state, "")
        elif self.hotkeys and self.hotkeys.failed:
            text = f"단축키 {', '.join(self.hotkeys.failed)}를 다른 프로그램이 쓰고 있습니다"
        else:
            text = "피아노 앞에 앉은 뒤 F6을 누르세요" if self.performance else "MIDI 파일을 넣어 주세요"
        self.status.setText(text)

    def _seek_released(self):
        if self.performance:
            self.player.seek(self.seek.sliderPosition() / 1000 * self.performance.duration)
            self._tick()

    def _seek_key(self):
        if not self.seek.isSliderDown():
            self._seek_released()

    def _tick(self):
        position = self.player.position
        duration = self.performance.duration if self.performance else 0.0
        self.roll.set_position(position)
        self.keyboard.set_active(self.player.active)
        self.now.setText(clock(position))
        if not self.seek.isSliderDown():
            self.seek.setValue(round(1000 * position / duration) if duration else 0)

    def closeEvent(self, e):
        self.player.stop()
        if self.hotkeys:
            self.hotkeys.close()
        self._save_settings()
        super().closeEvent(e)


def main():
    sys.setswitchinterval(0.001)               # 화면 갱신이 연주 타이밍을 방해하지 않게
    app = QApplication(sys.argv)
    app.setApplicationName("midiplayer")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    icon = ASSETS / "icon.ico"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    window = MainWindow()
    window.show()
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        window.open_file(sys.argv[1])
    with winput.HighResTimer():
        code = app.exec()
    return code
