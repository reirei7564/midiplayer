"""Windows 키 입력, 활성 창 확인, 전역 단축키, 내장 신디사이저."""
from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
from ctypes import wintypes

if sys.platform != "win32":
    raise ImportError("midiplayer는 Windows에서만 동작합니다.")

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
winmm = ctypes.WinDLL("winmm")

ULONG_PTR = ctypes.c_size_t


class _KeyInput(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class _MouseInput(ctypes.Structure):   # INPUT 공용체 크기를 맞추기 위해 필요
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class _Union(ctypes.Union):
    _fields_ = [("ki", _KeyInput), ("mi", _MouseInput)]


class _Input(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _Union)]


user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_Input), ctypes.c_int]
user32.SendInput.restype = wintypes.UINT
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

# 물리적 키 위치(스캔 코드)로 보내므로 자판 배열이나 한/영 상태의 영향을 덜 받습니다
SCAN = {c: s for row, first in (("1234567890", 0x02), ("qwertyuiop", 0x10),
                                ("asdfghjkl", 0x1E), ("zxcvbnm", 0x2C))
        for s, c in enumerate(row, first)}
SCAN.update(space=0x39, shift=0x2A, ctrl=0x1D, alt=0x38)


def send_keys(actions: list[tuple[str, bool]]) -> None:
    """[(키, 누름 여부), ...]를 한 번의 호출로 보냅니다."""
    if not actions:
        return
    batch = (_Input * len(actions))()
    for item, (name, down) in zip(batch, actions):
        item.type = 1
        item.u.ki = _KeyInput(0, SCAN[name], 0x0008 | (0 if down else 0x0002), 0, 0)
    sent = user32.SendInput(len(batch), batch, ctypes.sizeof(_Input))
    if sent != len(batch):
        raise OSError("키 입력이 차단되었습니다. 로블록스가 관리자 권한으로 실행 중이라면 "
                      "midiplayer도 관리자 권한으로 실행해 주세요.")


def foreground_process() -> str:
    """활성 창의 실행 파일 이름(소문자)."""
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(user32.GetForegroundWindow(), ctypes.byref(pid))
    handle = kernel32.OpenProcess(0x1000, False, pid.value)
    if not handle:
        return ""
    try:
        buffer = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buffer))
        if not kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            return ""
        return os.path.basename(buffer.value).lower()
    finally:
        kernel32.CloseHandle(handle)


_focus = (0.0, False)


def roblox_focused() -> bool:
    """연주 루프에서 매번 부르므로 결과를 50ms 동안 다시 씁니다."""
    global _focus
    now = time.perf_counter()
    if now - _focus[0] > 0.05:
        _focus = (now, foreground_process().startswith(("roblox", "windows10universal")))
    return _focus[1]


class HighResTimer:
    def __enter__(self):
        winmm.timeBeginPeriod(1)

    def __exit__(self, *_):
        winmm.timeEndPeriod(1)


class Hotkeys(threading.Thread):
    """F6~F8 같은 전역 단축키. 콜백은 이 스레드에서 호출됩니다."""

    def __init__(self, keys: dict[int, str], callback):
        super().__init__(daemon=True)
        self.keys, self.callback = keys, callback
        self.failed: list[str] = []
        self.ready = threading.Event()
        self._tid = 0

    def run(self):
        self._tid = kernel32.GetCurrentThreadId()
        ids = {}
        for i, (vk, name) in enumerate(self.keys.items(), 1):
            if user32.RegisterHotKey(None, i, 0x4000, vk):
                ids[i] = name
            else:
                self.failed.append(name)
        self.ready.set()
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == 0x0312 and msg.wParam in ids:
                self.callback(ids[msg.wParam])
        for i in ids:
            user32.UnregisterHotKey(None, i)

    def close(self):
        if self._tid:
            user32.PostThreadMessageW(self._tid, 0x0012, 0, 0)


class Synth:
    """미리 듣기용 Windows 기본 MIDI 신디사이저."""

    def __init__(self):
        self.handle = ctypes.c_void_p()
        if winmm.midiOutOpen(ctypes.byref(self.handle), ctypes.c_uint(0xFFFFFFFF),
                             ctypes.c_size_t(0), ctypes.c_size_t(0), 0):
            raise OSError("미리 듣기용 MIDI 장치를 열 수 없습니다.")

    def _send(self, status, a, b):
        winmm.midiOutShortMsg(self.handle, ctypes.c_uint(status | a << 8 | b << 16))

    def note(self, pitch, velocity):
        self._send(0x90, pitch, velocity)

    def pedal(self, down):
        self._send(0xB0, 64, 127 if down else 0)

    def silence(self):
        self.pedal(False)
        self._send(0xB0, 123, 0)

    def close(self):
        self.silence()
        winmm.midiOutClose(self.handle)
