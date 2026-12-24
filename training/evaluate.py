"""학습에 쓰지 않은 곡으로 두 모델을 평가합니다.

사용법: python training/evaluate.py <prepare 출력 폴더>
"""
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from midiplayer import humanize as hz  # noqa: E402
from midiplayer import pedal as pd  # noqa: E402

FPS = 50


def human_job(item):
    x, y, ok = item["human"]
    out = hz._model()(x)
    return (out[:, :4] * hz.SCALE, np.exp(np.clip(out[:, 4:], -5, 1.5)) * hz.SCALE, y, ok, x[:, 25])


def lag1(v):
    v = v - v.mean()
    return float((v[1:] * v[:-1]).sum() / (v * v).sum())


def human_report(items, pool):
    res = list(pool.map(human_job, items, chunksize=2))
    mean, sigma, y, ok = (np.concatenate([r[i] for r in res]) for i in range(4))
    print("\n[휴머나이즈] 처음 보는 곡, 음", len(y))
    for k, name in enumerate(["템포 흔들림", "미세 타이밍", "음 길이", "세기"]):
        m = np.ones(len(y), bool) if k == 0 else ok
        a, b, s = y[m, k], mean[m, k], sigma[m, k]
        print(f"  {name}: 상관 {np.corrcoef(a, b)[0, 1]:.3f}  "
              f"R2 {1 - ((a - b) ** 2).sum() / (a ** 2).sum():.3f}  "
              f"표준화 잔차 {np.std((a - b) / s):.2f}  실제 표준편차 {a.std():.4f}")
    rho, common = [], []
    for mean, sigma, y, ok, new in res:
        g = np.cumsum(new > 0.5) - 1
        r = (y[:, 0] - mean[:, 0]) / sigma[:, 0]
        rho.append(lag1(np.bincount(g, r) / np.bincount(g)))
        z = np.where(ok, (y[:, 1] - mean[:, 1]) / sigma[:, 1], np.nan)
        pair = np.where((g[1:] == g[:-1]) & ok[1:] & ok[:-1])[0]
        if len(pair) > 50:
            common.append(np.corrcoef(z[pair], z[pair + 1])[0, 1])
    print(f"  잔차: 템포 이웃 상관 {np.mean(rho):.2f}, 화음 안 타이밍 공통 비율 {np.mean(common):.2f}")


def sample(events, n):
    t = np.arange(n) / FPS
    e = np.array([x[0] for x in events])
    s = np.array([0] + [int(x[1]) for x in events])
    return s[np.searchsorted(e, t, "right")] if len(e) else np.zeros(n, int)


def counts(events, truth, n):
    """프레임 (TP, FP, FN, 정답수)과 페달 떼기 (맞음, 예측, 정답) 수."""
    a, b = sample(events, n), sample(truth, n)
    ups_a = np.array([t for t, d in events if not d])
    ups_b = np.array([t for t, d in truth if not d])
    hit = i = j = 0
    while i < len(ups_a) and j < len(ups_b):
        diff = ups_a[i] - ups_b[j]
        if abs(diff) <= 0.12:
            hit, i, j = hit + 1, i + 1, j + 1
        elif diff < 0:
            i += 1
        else:
            j += 1
    return np.array([(a & b).sum(), (a & ~b & 1).sum(), (b & ~a & 1).sum(), (a == b).sum(), n,
                     hit, len(ups_a), len(ups_b)], float)


def summary(c):
    tp, fp, fn, same, n, hit, pa, pb = c
    frame = 2 * tp / max(2 * tp + fp + fn, 1)
    change = 2 * hit / max(pa + pb, 1)
    return frame, same / n, change


def pedal_job(args):
    item, grid = args
    s, e, p = item["perf"]
    order = np.lexsort((p, s))
    s, p, e = s[order], p[order], np.maximum(e[order], s[order] + 0.02)
    out = pd.predict(s, e, p)
    n = int(e.max() * FPS)
    return np.stack([counts(pd._release_in_silence(pd.decode(*out, a, b), s, e), item["events"], n)
                     for a, b in grid])


def pedal_report(val, test, pool):
    grid = [(a, b) for a in (0.4, 0.5, 0.6) for b in (0.25, 0.35, 0.45, 0.55)]
    c = sum(pool.map(pedal_job, [(i, grid) for i in val], chunksize=2))
    scores = [summary(x) for x in c]
    best = max(range(len(grid)), key=lambda k: scores[k][0] + scores[k][2])
    for g, s in zip(grid, scores):
        print("   검증", g, "F1 %.3f 정확도 %.3f 떼기F1 %.3f" % s)
    print("  고른 임계값", grid[best])
    c = sum(pool.map(pedal_job, [(i, [grid[best]]) for i in test], chunksize=2))[0]
    print("\n[페달] 처음 보는 곡", len(test), "개 연주")
    print("  midiplayer    F1 %.3f 정확도 %.3f 떼기F1 %.3f" % summary(c))
    n = [int(i["perf"][1].max() * FPS) for i in test]
    c = sum(counts([(0.0, True)], i["events"], m) for i, m in zip(test, n))
    print("  항상 밟기     F1 %.3f 정확도 %.3f 떼기F1 %.3f" % summary(c))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    items = pickle.load(open(Path(sys.argv[1]) / "data.pkl", "rb"))
    val = [i for i in items if i["split"] == "val"]
    test = [i for i in items if i["split"] == "test"]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 4) - 2)) as pool:
        if "--pedal-only" not in sys.argv:
            human_report([i for i in test if i["human"] is not None], pool)
        has = lambda i: len(i["events"]) >= 10
        pedal_report(list(filter(has, val)), list(filter(has, test)), pool)
