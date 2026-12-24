"""모델 입력 특징. 학습과 연주가 반드시 같은 코드를 쓰도록 한곳에 둡니다."""
from __future__ import annotations

import numpy as np

GROUP_GAP = 0.03          # 이 간격 안에서 시작한 음은 한 화음으로 봅니다
PEDAL_POINTS = 8          # 화음 사이 구간마다 페달 상태를 예측하는 지점 수
PEDAL_FRACTIONS = ((np.arange(PEDAL_POINTS) + 0.5) / PEDAL_POINTS) ** 2
MAX_INTERVAL = 4.0        # 마지막 화음이나 긴 쉼표의 구간 길이 상한

NOTE_FEATURES = 27
GROUP_FEATURES = 38


def _log_time(x):
    return np.log(np.clip(x, 0.01, 8.0)) / 1.5 + 0.8


def group_onsets(start: np.ndarray) -> np.ndarray:
    """정렬된 시작 시각마다 화음 번호를 돌려줍니다."""
    ids = np.zeros(len(start), np.int64)
    anchor, g = start[0] if len(start) else 0.0, 0
    for i, t in enumerate(start):
        if t - anchor > GROUP_GAP:
            g += 1
            anchor = t
        ids[i] = g
    return ids


def _group_times(start, ids):
    n = ids[-1] + 1
    times = np.full(n, np.inf)
    np.minimum.at(times, ids, start)
    return times


def note_features(start, end, pitch) -> np.ndarray:
    """휴머나이즈 모델 입력: (시작, 음높이)순으로 정렬된 음마다 한 줄."""
    ids = group_onsets(start)
    times = _group_times(start, ids)
    n, g = len(start), len(times)
    gap_prev = np.diff(times, prepend=times[0] - 1.0)
    gap_next = np.diff(times, append=times[-1] + 1.0)
    size = np.bincount(ids, minlength=g)
    low, high = np.full(g, 200.0), np.full(g, -1.0)
    np.minimum.at(low, ids, pitch)
    np.maximum.at(high, ids, pitch)
    prev_high = np.concatenate([high[:1], high[:-1]])
    prev_low = np.concatenate([low[:1], low[:-1]])
    next_high = np.concatenate([high[1:], high[-1:]])
    duration = end - start
    density = (np.searchsorted(start, times + 1.0) - np.searchsorted(start, times - 1.0)) / 2.0

    x = np.zeros((n, NOTE_FEATURES), np.float32)
    x[np.arange(n), pitch.astype(int) % 12] = 1.0
    x[:, 12] = (pitch - 64) / 20
    x[:, 13] = _log_time(gap_prev[ids])
    x[:, 14] = _log_time(gap_next[ids])
    x[:, 15] = _log_time(duration)
    x[:, 16] = np.clip(duration / gap_next[ids], 0, 4) / 2
    x[:, 17] = np.log2(size[ids]) / 2
    x[:, 18] = pitch >= high[ids]
    x[:, 19] = pitch <= low[ids]
    x[:, 20] = (high[ids] - pitch) / 24
    x[:, 21] = np.clip(high - prev_high, -24, 24)[ids] / 12
    x[:, 22] = np.clip(low - prev_low, -24, 24)[ids] / 12
    x[:, 23] = np.clip(next_high - high, -24, 24)[ids] / 12
    x[:, 24] = np.log1p(density[ids]) / 3
    x[:, 25] = np.concatenate([[1.0], (np.diff(ids) > 0).astype(float)])
    x[:, 26] = np.clip(times[-1] - times[ids], 0, 8) / 8   # 곡 끝의 리타르단도
    return x


def pedal_features(start, end, pitch):
    """페달 모델 입력: 화음마다 한 줄. (특징, 화음 시각, 구간 길이)를 돌려줍니다."""
    ids = group_onsets(start)
    times = _group_times(start, ids)
    g = len(times)
    last_end = float(end.max())
    interval = np.diff(times, append=max(last_end, times[-1] + 0.1))
    interval_c = np.minimum(interval, MAX_INTERVAL)
    pc = pitch.astype(int) % 12
    x = np.zeros((g, GROUP_FEATURES), np.float32)
    np.add.at(x, (ids, pc), 1.0)
    size = np.bincount(ids, minlength=g)
    low, high = np.full(g, 200.0), np.full(g, -1.0)
    np.minimum.at(low, ids, pitch)
    np.maximum.at(high, ids, pitch)
    longest = np.zeros(g)
    np.maximum.at(longest, ids, end - start)
    total = np.zeros(g)
    np.add.at(total, ids, end - start)

    # 이전 화음에서 아직 눌려 있는 음
    held_count = np.zeros(g)
    active: list[int] = []
    first = np.searchsorted(ids, np.arange(g))
    for i in range(g):
        active = [k for k in active if end[k] > times[i] + 0.02]
        for k in active:
            x[i, 12 + pc[k]] = 1.0
        held_count[i] = len(active)
        active.extend(range(first[i], first[i] + size[i]))

    x[:, 24] = (low - 48) / 20
    x[:, 25] = (high - 70) / 20
    x[:, 26] = np.log2(size) / 2
    x[:, 27] = _log_time(np.concatenate([[1.0], interval[:-1]]))
    x[:, 28] = _log_time(interval)
    x[:, 29] = _log_time(longest)
    x[:, 30] = np.clip(longest / interval_c, 0, 4) / 2
    x[:, 31] = np.clip(total / size / interval_c, 0, 4) / 2
    x[:, 32] = np.log1p(held_count) / 2
    x[:, 33] = np.clip(np.diff(low, prepend=low[0]), -24, 24) / 12
    prev_chroma = np.vstack([np.zeros((1, 12)), (x[:-1, :12] + x[:-1, 12:24]) > 0])
    chroma = (x[:, :12] + x[:, 12:24]) > 0
    union = np.maximum((prev_chroma + chroma > 0).sum(1), 1)
    x[:, 34] = 1 - (prev_chroma * chroma).sum(1) / union          # 화성 변화량
    # 반음 충돌: 이전 화음이 페달로 남으면 탁해지는 정도
    clash = (prev_chroma * (np.roll(chroma, 1, 1) | np.roll(chroma, -1, 1))).sum(1)
    x[:, 35] = np.clip(clash, 0, 4) / 2
    x[:, 36] = low < 52
    density = (np.searchsorted(start, times + 1.0) - np.searchsorted(start, times - 1.0)) / 2.0
    x[:, 37] = np.log1p(density) / 3
    x[:, :12] = np.minimum(x[:, :12], 2.0)
    return x, times, interval_c
