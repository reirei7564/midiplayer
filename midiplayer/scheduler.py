"""음표와 페달을 실제 키 입력 순서로 바꿉니다.

로블록스는 화면 프레임마다 입력을 읽고, 흰건반과 검은건반이 같은 물리 키를
나눠 씁니다(t = C4, Shift+t = C#4). 그래서 아래 문제를 미리 정리합니다.

- 같은 키를 다시 누르기 전에 최소 한 프레임 이상 뗀다.
- 너무 짧은 음도 게임이 인식할 만큼 누른다.
- Shift/Ctrl은 필요한 음을 묶어 한 번만 누른다.
"""
from __future__ import annotations

from dataclasses import dataclass

from .keymap import Key, build_keymap, fold, key_range
from .midi_io import Note

MIN_HOLD = 0.030
MIN_GAP = 0.022
CHORD_WINDOW = 0.004


@dataclass(frozen=True)
class Event:
    time: float
    kind: str                      # "release" | "press" | "pedal"
    keys: tuple[Key, ...] = ()
    pitches: tuple[int, ...] = ()
    down: bool = False


_ORDER = {"release": 0, "pedal": 1, "press": 2}


@dataclass
class _Hold:
    key: Key
    pitch: int
    start: float
    end: float


def build_events(notes: list[Note], pedal: list[tuple[float, bool]], keys: int = 61,
                 fold_octaves: bool = True) -> tuple[list[Event], int]:
    """(이벤트 목록, 연주하지 못하고 뺀 음 수)를 돌려줍니다."""
    table = build_keymap(keys)
    low, high = key_range(keys)
    dropped = 0
    by_key: dict[str, list[_Hold]] = {}
    for n in sorted(notes, key=lambda n: (n.start, n.pitch)):
        pitch = n.pitch
        if not low <= pitch <= high:
            if not fold_octaves:
                dropped += 1
                continue
            pitch = fold(pitch, low, high)
        key = table[pitch]
        start = max(0.0, n.start)
        by_key.setdefault(key.char, []).append(
            _Hold(key, pitch, start, max(n.end, start + MIN_HOLD)))

    # 화음을 묶으며 앞당겨지는 시간까지 더해 떼는 간격을 확보합니다
    gap = MIN_GAP + CHORD_WINDOW
    holds: list[_Hold] = []
    for queue in by_key.values():
        kept: list[_Hold] = []
        for h in queue:
            if kept:
                prev = kept[-1]
                if h.start - prev.start < MIN_HOLD + gap:
                    if h.pitch == prev.pitch:        # 사실상 같은 음: 길이만 합침
                        prev.end = max(prev.end, h.end)
                        continue
                    # C와 C#이 동시에 나오는 경우: 뒤 음을 최소한으로 미룹니다
                    h.start = prev.start + MIN_HOLD + gap
                    if h.start - 0.08 > prev.start:
                        dropped += 1
                        continue
                    h.end = max(h.end, h.start + MIN_HOLD)
                prev.end = min(prev.end, h.start - gap)
            kept.append(h)
        holds.extend(kept)

    events: list[Event] = [Event(h.end, "release", (h.key,), (h.pitch,)) for h in holds]
    holds.sort(key=lambda h: h.start)
    i = 0
    while i < len(holds):
        j = i
        while j < len(holds) and holds[j].start - holds[i].start <= CHORD_WINDOW:
            j += 1
        for modifier in ("", "shift", "ctrl"):
            group = [h for h in holds[i:j] if h.key.modifier == modifier]
            if group:
                events.append(Event(holds[i].start, "press", tuple(h.key for h in group),
                                    tuple(h.pitch for h in group)))
        i = j
    events += [Event(max(0.0, t), "pedal", down=d) for t, d in clean_pedal(pedal)]
    events.sort(key=lambda e: (e.time, _ORDER[e.kind]))
    return events, dropped


def clean_pedal(pedal: list[tuple[float, bool]], min_up: float = 0.045,
                min_down: float = 0.06) -> list[tuple[float, bool]]:
    """중복을 없애고, 게임이 놓칠 만큼 짧은 페달 동작을 정리합니다."""
    spans: list[list[float]] = []
    start = None
    last = 0.0
    for t, down in sorted(pedal, key=lambda p: p[0]):
        last = t
        if down and start is None:
            start = t
        elif not down and start is not None:
            spans.append([start, t])
            start = None
    if start is not None:
        spans.append([start, max(last, start) + 1.0])
    out: list[list[float]] = []
    for a, b in spans:
        if out and a - out[-1][1] < min_up:
            a = out[-1][1] + min_up         # 떼는 시간을 확보
        if b - a >= min_down:
            out.append([a, b])
        elif out and b - out[-1][1] < 2 * min_up:
            out[-1][1] = max(out[-1][1], b)
    return [e for a, b in out for e in ((a, True), (b, False))]
