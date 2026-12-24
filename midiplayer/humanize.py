"""실제 피아니스트 연주로 학습한 모델로 기계적인 MIDI를 사람처럼 바꿉니다."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from .features import group_onsets, note_features
from .midi_io import Note
from .nn import BiGRU

MODELS = Path(__file__).parent / "models"
SCALE = np.array([0.15, 0.03, 0.5, 1.0])   # 템포, 타이밍(초), 길이, 세기
VELOCITY_UNIT = 16.0

# 평가 자료의 잔차에서 잰 값 (training/evaluate.py)
TEMPO_RHO = 0.75        # 이웃한 화음끼리 템포 흔들림이 이어지는 정도
TIMING_COMMON = 0.26    # 타이밍 오차 중 화음 전체가 함께 움직이는 비율


@dataclass
class HumanizeSettings:
    amount: float = 1.0        # 전체 강도 (0 = 원본 그대로)
    tempo: float = 1.0         # 템포 흔들림
    timing: float = 1.0        # 음별 미세 타이밍
    articulation: float = 1.0  # 음 길이
    seed: int | None = None


@cache
def _model() -> BiGRU:
    return BiGRU(MODELS / "humanizer.npz")


def predict(notes: list[Note]) -> tuple[np.ndarray, np.ndarray]:
    """음마다 (평균, 표준편차) 4개씩: 템포, 타이밍, 길이, 세기."""
    start = np.array([n.start for n in notes])
    end = np.array([n.end for n in notes])
    pitch = np.array([n.pitch for n in notes])
    out = _model()(note_features(start, end, pitch))
    return out[:, :4] * SCALE, np.exp(np.clip(out[:, 4:], -5, 1.5)) * SCALE


def _ar_noise(rng, n: int, rho: float) -> np.ndarray:
    white = rng.standard_normal(n)
    out = np.empty(n)
    value = white[0]
    k = math.sqrt(1 - rho * rho)
    for i in range(n):
        value = rho * value + k * white[i] if i else value
        out[i] = value
    return out


def _smooth_over_time(values, times, width):
    """시간 간격을 고려한 부드러운 평균."""
    out = np.empty_like(values)
    for i, t in enumerate(times):
        a, b = np.searchsorted(times, (t - 3 * width, t + 3 * width))
        w = np.exp(-0.5 * ((times[a:b] - t) / width) ** 2)
        out[i] = (w @ values[a:b]) / w.sum()
    return out


def humanize(notes: list[Note], settings: HumanizeSettings, prediction=None):
    """(새 음 목록, 원래 시각 -> 새 시각 함수)를 돌려줍니다."""
    notes = sorted(notes, key=lambda n: (n.start, n.pitch))
    if settings.amount <= 0 or len(notes) < 2:
        return [Note(**vars(n)) for n in notes], lambda t: t
    mean, sigma = prediction if prediction is not None else predict(notes)
    rng = np.random.default_rng(settings.seed)
    start = np.array([n.start for n in notes])
    length = np.array([n.duration for n in notes])
    ids = group_onsets(start)
    groups = ids[-1] + 1
    first = np.searchsorted(ids, np.arange(groups))
    count = np.bincount(ids)
    times = start[first]

    # 1) 템포: 화음 사이 간격을 늘이고 줄입니다
    dev = np.bincount(ids, mean[:, 0]) / count
    spread = np.bincount(ids, sigma[:, 0]) / count
    dev = dev + 0.35 * spread * _ar_noise(rng, groups, TEMPO_RHO)
    dev = _smooth_over_time(dev, times, 0.35)
    gaps = np.diff(times)
    weight = np.minimum(gaps, 2.0)
    if weight.sum() > 0:
        dev -= (dev[:-1] @ weight) / weight.sum()          # 곡 전체 빠르기는 유지
    dev = np.clip(dev * settings.amount * settings.tempo, -0.45, 0.45)
    new_gaps = np.where(gaps < 2.0, gaps * np.exp(dev[:-1]), gaps + 2.0 * (np.exp(dev[:-1]) - 1))
    new_times = times[0] + np.concatenate([[0.0], np.cumsum(new_gaps)])

    # 2) 미세 타이밍: 화음이 함께 움직이는 성분 + 음마다 다른 성분
    common = _ar_noise(rng, groups, 0.3)[ids]
    own = rng.standard_normal(len(notes))
    noise = math.sqrt(TIMING_COMMON) * common + math.sqrt(1 - TIMING_COMMON) * own
    shift = (mean[:, 1] + 0.6 * sigma[:, 1] * np.clip(noise, -2, 2)) * settings.amount * settings.timing
    # 빠른 음에서 순서가 뒤집히지 않도록 앞뒤 간격의 1/3로 제한
    room = np.minimum(np.append(new_gaps, 1.0), np.insert(new_gaps, 0, 1.0))[ids] / 3
    shift = np.clip(shift, -np.minimum(room, 0.07), np.minimum(room, 0.07))
    offset = start - times[ids]
    new_start = np.maximum(0.0, new_times[ids] + offset + shift)

    # 3) 음 길이
    art = mean[:, 2] + 0.35 * sigma[:, 2] * rng.standard_normal(len(notes))
    art = np.clip(art, -1.2, 0.35) * min(settings.amount, 1.0) * settings.articulation
    new_length = np.maximum(length * np.exp(dev[ids] + art), np.minimum(length, 0.05))

    # 4) 세기 (미리 듣기와 MIDI 내보내기에만 쓰입니다)
    velocity = np.array([n.velocity for n in notes], float)
    delta = (mean[:, 3] + 0.3 * sigma[:, 3] * rng.standard_normal(len(notes))) * VELOCITY_UNIT
    if velocity.std() < 6:
        velocity = 70 + delta * min(settings.amount, 1.2)
    else:
        velocity = velocity + 0.25 * delta * settings.amount
    velocity = np.clip(velocity, 20, 120).round().astype(int)

    out = [Note(float(s), float(s + d), n.pitch, int(v), n.track)
           for n, s, d, v in zip(notes, new_start, new_length, velocity)]
    out.sort(key=lambda n: (n.start, n.pitch))
    last: dict[int, Note] = {}
    for n in out:                                # 같은 건반이 겹치지 않게
        prev = last.get(n.pitch)
        if prev and prev.end > n.start:
            prev.end = max(prev.start + 0.02, n.start)
        last[n.pitch] = n

    def remap(t: float) -> float:
        if t <= times[0]:
            return t
        if t >= times[-1]:
            return float(new_times[-1] + t - times[-1])
        return float(np.interp(t, times, new_times))

    return out, remap
