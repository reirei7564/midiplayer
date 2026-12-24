"""음높이 -> 로블록스 피아노 키 변환 (Virtual Piano 배열)."""
from __future__ import annotations

from dataclasses import dataclass

WHITE_KEYS = "1234567890qwertyuiopasdfghjklzxcvbnm"
LOW_CTRL_KEYS = "1234567890qwert"     # A0(21) ~ B1(35)
HIGH_CTRL_KEYS = "yuiopasdfghj"       # C#7(97) ~ C8(108)
BLACK = {1, 3, 6, 8, 10}
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


@dataclass(frozen=True)
class Key:
    char: str
    modifier: str = ""   # "", "shift", "ctrl"


def is_black(pitch: int) -> bool:
    return pitch % 12 in BLACK


def pitch_name(pitch: int) -> str:
    return f"{NAMES[pitch % 12]}{pitch // 12 - 1}"


def key_range(keys: int) -> tuple[int, int]:
    return (21, 108) if keys == 88 else (36, 96)


def build_keymap(keys: int = 61) -> dict[int, Key]:
    table: dict[int, Key] = {}
    pitch = 36
    for char in WHITE_KEYS:
        table[pitch] = Key(char)
        if is_black(pitch + 1) and pitch + 1 <= 96:
            table[pitch + 1] = Key(char, "shift")
            pitch += 2
        else:
            pitch += 1
    if keys == 88:
        table.update({21 + i: Key(c, "ctrl") for i, c in enumerate(LOW_CTRL_KEYS)})
        table.update({97 + i: Key(c, "ctrl") for i, c in enumerate(HIGH_CTRL_KEYS)})
    return table


def fold(pitch: int, low: int, high: int) -> int:
    """건반 밖의 음을 옥타브 단위로 안쪽에 옮깁니다."""
    while pitch < low:
        pitch += 12
    while pitch > high:
        pitch -= 12
    return pitch


def best_transpose(pitches: list[int], keys: int) -> int:
    """건반을 벗어나는 음이 가장 적은 옥타브 이동. 조성은 바꾸지 않습니다."""
    low, high = key_range(keys)
    def cost(shift):
        return sum(not low <= p + shift <= high for p in pitches), abs(shift)
    return min((-24, -12, 0, 12, 24), key=cost)
