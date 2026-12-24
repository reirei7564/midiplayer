"""실제 키 입력 없이 Windows 연동 부분을 확인합니다."""
import ctypes
import os

import pytest

winput = pytest.importorskip("midiplayer.winput")


def test_scan_codes_match_windows():
    for char, scan in winput.SCAN.items():
        if len(char) == 1:
            assert winput.user32.MapVirtualKeyW(scan, 1) == ord(char.upper()), char


def test_input_struct_size():
    assert ctypes.sizeof(winput._Input) == (40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)


def test_gui_loads_and_renders(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from midiplayer.gui import MainWindow
    from midiplayer.midi_io import save_midi
    from tests.make_demo import demo_notes
    app = QApplication.instance() or QApplication([])
    midi = tmp_path / "곡 이름.mid"
    save_midi(str(midi), demo_notes(1), [])
    window = MainWindow(tmp_path / "settings.json", hotkeys=False)
    window.humanize.set(80)
    window.open_file(str(midi))
    for _ in range(200):
        QTest.qWait(20)
        if window.performance:
            break
    assert window.performance and window.title.text() == "곡 이름"
    assert window.play_button.isEnabled()
    window.close()
    again = MainWindow(tmp_path / "settings.json", hotkeys=False)
    assert again.humanize.get() == 80
    again.close()
    app.processEvents()
