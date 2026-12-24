"""학습한 모델로 서스테인 페달을 만듭니다."""
from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np

from .features import PEDAL_FRACTIONS, pedal_features
from .midi_io import Note
from .nn import BiGRU

MODELS = Path(__file__).parent / "models"
STATE_THRESHOLD = 0.4        # 검증 자료에서 고른 값 (training/evaluate.py)
CHANGE_THRESHOLD = 0.25
LIFT = 0.09               # 화음이 바뀔 때 페달을 떼고 있는 시간
RELEASE_TAIL = 0.4        # 소리가 모두 끝난 뒤 페달을 유지하는 시간


@cache
def _model() -> BiGRU:
    return BiGRU(MODELS / "pedal.npz")


def predict(start, end, pitch):
    x, times, interval = pedal_features(start, end, pitch)
    return 1 / (1 + np.exp(-_model()(x))), times, interval


def decode(prob, times, interval, state_threshold=STATE_THRESHOLD,
           change_threshold=CHANGE_THRESHOLD) -> list[tuple[float, bool]]:
    """확률을 페달 이벤트로. 상태 확률은 히스테리시스로, 밟아 바꾸기는 별도 출력으로 정합니다."""
    events: list[tuple[float, bool]] = []
    down = False
    on, off = state_threshold + 0.04, state_threshold - 0.04
    for g in range(len(times)):
        points = times[g] + interval[g] * PEDAL_FRACTIONS
        state = prob[g, :-1]
        was_down, lifted = down, False
        for t, p in zip(points, state):
            if not down and p > on:
                down = True
                events.append((float(t), True))
            elif down and p < off:
                down, lifted = False, True
                events.append((float(t), False))
        if was_down and down and not lifted and prob[g, -1] > change_threshold:
            # 화음이 바뀌며 짧게 뗐다 밟는 동작: 상태 확률이 가장 낮은 때에 넣습니다
            early = interval[g] * PEDAL_FRACTIONS <= max(0.2, interval[g] * 0.1)
            k = int(np.argmin(np.where(early, state, 2.0)))
            t = float(points[k])
            width = min(LIFT, 0.5 * float(interval[g]))
            events += [(t, False), (t + width, True)]
    events.sort(key=lambda e: e[0])
    return events


def generate(notes: list[Note], density: float = 0.0) -> list[tuple[float, bool]]:
    """density: -1(담백하게) ~ +1(풍성하게)."""
    if not notes:
        return []
    notes = sorted(notes, key=lambda n: (n.start, n.pitch))
    start = np.array([n.start for n in notes])
    end = np.maximum([n.end for n in notes], start + 0.02)
    pitch = np.array([n.pitch for n in notes])
    prob, times, interval = predict(start, end, pitch)
    threshold = float(np.clip(STATE_THRESHOLD - 0.3 * density, 0.1, 0.9))
    events = decode(prob, times, interval, threshold)
    return _release_in_silence(events, start, end)


def _release_in_silence(events, start, end):
    """긴 쉼표와 곡 끝에서는 페달을 뗍니다."""
    silent = []
    reach = end[0]
    for s, e in zip(start[1:], end[1:]):
        if s - reach > 2 * RELEASE_TAIL:
            silent.append((float(reach) + RELEASE_TAIL, float(s)))
        reach = max(reach, e)
    silent.append((float(reach) + RELEASE_TAIL, float("inf")))
    out, down = [], False
    i = 0
    for t, d in events + [(float("inf"), False)]:
        while i < len(silent) and silent[i][0] <= t:
            a, b = silent[i]
            if down:
                out.append((a, False))
                if t > b:
                    out.append((b, True))
                else:
                    down = False
            i += 1
        if t == float("inf"):
            break
        if d != down:
            out.append((t, d))
            down = d
    return out
