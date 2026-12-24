"""ASAP 데이터셋에서 학습 자료를 만듭니다.

사용법: python training/prepare.py <asap-dataset 폴더> <출력.npz 폴더>

- 휴머나이즈: 악보 MIDI와 실제 연주를 박 단위로 맞춘 뒤 음끼리 짝지어
  템포 흔들림/미세 타이밍/음 길이/세기의 차이를 정답으로 씁니다.
- 페달: 연주에 기록된 서스테인 페달(CC64)을 정답으로 씁니다.
"""
import csv
import hashlib
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from midiplayer.features import (PEDAL_FRACTIONS, note_features,  # noqa: E402
                                 pedal_features)
from midiplayer.midi_io import load_midi  # noqa: E402


def split_of(piece: str) -> str:
    """같은 곡이 학습과 평가에 동시에 들어가지 않도록 곡 이름으로 나눕니다."""
    h = int(hashlib.md5(piece.encode()).hexdigest(), 16) % 100
    return "test" if h < 12 else "val" if h < 22 else "train"


def arrays(song):
    notes = sorted(song.notes, key=lambda n: (n.start, n.pitch))
    return (np.array([n.start for n in notes]), np.array([n.end for n in notes]),
            np.array([n.pitch for n in notes]), np.array([n.velocity for n in notes], float))


def smooth(values, weights, sigma):
    idx = np.arange(len(values))
    k = np.exp(-0.5 * ((idx[:, None] - idx[None]) / sigma) ** 2) * weights[None]
    return (k @ values) / k.sum(1)


def warp(x, src, dst):
    """구간 선형 보간. 바깥쪽은 끝 구간의 기울기로 이어 갑니다."""
    i = np.clip(np.searchsorted(src, x, "right") - 1, 0, len(src) - 2)
    return dst[i] + (x - src[i]) * (dst[i + 1] - dst[i]) / (src[i + 1] - src[i])


def humanize_example(score, perf, sb, pb):
    keep = np.concatenate([[True], (np.diff(sb) > 1e-3) & (np.diff(pb) > 1e-3)])
    sb, pb = sb[keep], pb[keep]
    if len(sb) < 16 or (np.diff(sb) <= 0).any() or (np.diff(pb) <= 0).any():
        return None
    s_on, s_end, s_pitch, _ = score
    p_on, p_end, p_pitch, p_vel = perf
    log_ratio = np.log(np.diff(pb) / np.diff(sb))
    base = smooth(log_ratio, np.diff(sb), 8.0)
    # 실제 연주 속도에 맞춘 '기계적인' 시간축
    nb = np.concatenate([[0.0], np.cumsum(np.diff(sb) * np.exp(base))])
    n_on, n_end = warp(s_on, sb, nb), warp(s_end, sb, nb)
    expected = warp(s_on, sb, pb)
    beat = np.clip(np.searchsorted(sb, s_on + 1e-4, "right") - 1, 0, len(sb) - 2)
    tempo = (log_ratio - base)[beat]
    beat_len = np.diff(pb)[beat]

    match = np.full(len(s_on), -1)
    for pitch in np.unique(s_pitch):
        si, pi = np.where(s_pitch == pitch)[0], np.where(p_pitch == pitch)[0]
        if not len(pi):
            continue
        dist = np.abs(expected[si][:, None] - p_on[pi][None])
        best_p, best_s = dist.argmin(1), dist.argmin(0)
        for a, b in enumerate(best_p):
            if best_s[b] == a and dist[a, b] < min(0.3, 0.6 * beat_len[si[a]]):
                match[si[a]] = pi[b]
    ok = match >= 0
    if ok.mean() < 0.8:
        return None
    m = match[ok]
    y = np.zeros((len(s_on), 4), np.float32)
    y[:, 0] = np.clip(tempo, -0.7, 0.7)
    y[ok, 1] = p_on[m] - expected[ok]
    y[ok, 1] = np.clip(y[ok, 1], -0.15, 0.15)
    nominal = np.maximum(n_end - n_on, 0.02)
    y[ok, 2] = np.clip(np.log(np.maximum(p_end[m] - p_on[m], 0.01)
                              / (nominal[ok] * np.exp(tempo[ok]))), -2.5, 1.0)
    y[ok, 3] = (p_vel[m] - p_vel[m].mean()) / 16.0
    order = np.lexsort((s_pitch, n_on))
    x = note_features(n_on[order], np.maximum(n_end, n_on + 0.02)[order], s_pitch[order])
    # 악보 길이 + 연주 타이밍: 사용자 MIDI처럼 길이가 기계적인 페달 입력
    legato = (np.where(ok, p_on[match], expected), warp(s_end, sb, pb), s_pitch)
    return x, y[order], ok[order], legato, float(ok.mean())


def pedal_state(events, times):
    t = np.array([e[0] for e in events])
    s = np.array([0] + [int(e[1]) for e in events])
    return s[np.searchsorted(t, times, "right")]


def pedal_example(start, end, pitch, events):
    order = np.lexsort((pitch, start))
    start, pitch = start[order], pitch[order]
    end = np.maximum(end[order], start + 0.02)
    x, times, interval = pedal_features(start, end, pitch)
    grid = times[:, None] + interval[:, None] * PEDAL_FRACTIONS[None]
    y = pedal_state(events, grid).astype(np.float32)
    ups = np.array([t for t, d in events if not d])
    # 화음 직전 40ms부터 다음 화음 직전까지 페달을 뗐는가
    a = np.searchsorted(ups, times - 0.04)
    b = np.searchsorted(ups, times + interval - 0.04)
    change = (b > a).astype(np.float32)
    return x, np.concatenate([y, change[:, None]], 1), interval.astype(np.float32)


def work(args):
    root, row, info = args
    try:
        perf_song = load_midi(os.path.join(root, row["midi_performance"]))
        perf = arrays(perf_song)
        out = {"name": row["midi_performance"], "human": None, "pedal": [],
               "split": split_of(row["composer"] + "/" + row["title"]),
               "perf": perf[:3], "events": perf_song.pedal}
        legato = None
        if info and info["score_and_performance_aligned"]:
            sb = np.array(info["midi_score_beats"], float)
            pb = np.array(info["performance_beats"], float)
            if len(sb) == len(pb):
                score = arrays(load_midi(os.path.join(root, row["midi_score"])))
                res = humanize_example(score, perf, sb, pb)
                if res:
                    x, y, ok, legato, rate = res
                    out["human"] = (x, y, ok)
                    out["rate"] = rate
        if len(perf_song.pedal) >= 10:
            out["pedal"].append(pedal_example(*perf[:3], perf_song.pedal))
            if legato is not None:
                out["pedal"].append(pedal_example(*legato, perf_song.pedal))
        return out
    except Exception as exc:
        return {"name": row["midi_performance"], "error": repr(exc)}


if __name__ == "__main__":
    root, dest = sys.argv[1], Path(sys.argv[2])
    dest.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(root, "metadata.csv"), encoding="utf-8")))
    notes = json.load(open(os.path.join(root, "asap_annotations.json"), encoding="utf-8"))
    jobs = [(root, r, notes.get(r["midi_performance"])) for r in rows]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 4) - 2)) as pool:
        items = list(pool.map(work, jobs, chunksize=4))
    errors = [i for i in items if "error" in i]
    items = [i for i in items if "error" not in i]
    pickle.dump(items, open(dest / "data.pkl", "wb"), 4)
    for split in ("train", "val", "test"):
        part = [i for i in items if i["split"] == split]
        print(split, "연주", len(part), "| 정렬 성공", sum(i["human"] is not None for i in part),
              "| 페달", sum(bool(i["pedal"]) for i in part),
              "| 음표", sum(len(i["perf"][0]) for i in part))
    print("평균 짝맞춤 비율", np.mean([i["rate"] for i in items if "rate" in i]))
    print("오류", len(errors), errors[:3])
