"""휴머나이즈/페달 모델 학습.

사용법: python training/train.py <human|pedal> <prepare 출력 폴더> <모델.npz> [초]
"""
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LAYERS = 2
# (은닉 크기, 드롭아웃, 입력 드롭아웃): 검증 손실이 가장 낮았던 조합
CONFIG = {"human": (128, 0.25, 0.0), "pedal": (128, 0.25, 0.0)}
if os.environ.get("CONFIG"):      # 비교 실험용: CONFIG=96,0.45,0.15
    h, d, n = os.environ["CONFIG"].split(",")
    CONFIG = dict.fromkeys(CONFIG, (int(h), float(d), float(n)))


class Net(nn.Module):
    def __init__(self, inputs, outputs, hidden, dropout, noise):
        super().__init__()
        self.inp = nn.Dropout(noise)
        self.gru = nn.GRU(inputs, hidden, LAYERS, batch_first=True, bidirectional=True,
                          dropout=dropout)
        self.head = nn.Linear(2 * hidden, outputs)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.head(self.drop(self.gru(self.inp(x))[0]))


def chunks(seqs, length, batch, rng, augment):
    """여러 곡에서 무작위로 자른 조각을 묶습니다. 짧은 곡은 0으로 채우고 가립니다."""
    sizes = np.array([len(s[0]) for s in seqs])
    p = np.sqrt(sizes) / np.sqrt(sizes).sum()
    while True:
        xs, ys, ws = [], [], []
        for i in rng.choice(len(seqs), batch, p=p):
            x, y, w = seqs[i]
            a = rng.integers(0, max(1, len(x) - length + 1))
            x, y, w = x[a:a + length], y[a:a + length], w[a:a + length]
            if augment:
                x = augment(x.copy(), rng)
            pad = length - len(x)
            if pad:
                x, y, w = (np.pad(v, ((0, pad), (0, 0))) for v in (x, y, w))
            xs.append(x), ys.append(y), ws.append(w)
        yield [torch.from_numpy(np.stack(v)).to(DEVICE, non_blocking=True) for v in (xs, ys, ws)]


def augment_human(x, rng):
    k = int(rng.integers(-5, 7))
    x[:, :12] = np.roll(x[:, :12], k, 1)
    x[:, 12] += k / 20
    x[:, 13:16] += rng.normal(0, 0.12)
    return x


def augment_pedal(x, rng):
    k = int(rng.integers(-5, 7))
    x[:, :12] = np.roll(x[:, :12], k, 1)
    x[:, 12:24] = np.roll(x[:, 12:24], k, 1)
    x[:, 24:26] += k / 20
    x[:, 27:30] += rng.normal(0, 0.12)
    return x


def human_loss(out, y, w):
    """평균과 분산을 함께 예측하는 가우시안 우도."""
    mean, log_s = out[..., :4], out[..., 4:].clamp(-5, 1.5)
    scale = out.new_tensor([0.15, 0.03, 0.5, 1.0])
    err = (mean - y / scale) * torch.exp(-log_s)
    return ((0.5 * err ** 2 + log_s) * w).sum() / w.sum()


def pedal_loss(out, y, w):
    bce = nn.functional.binary_cross_entropy_with_logits(out, y, reduction="none")
    return (bce * w).sum() / w.sum()


def load(kind, items, split):
    seqs = []
    for it in items:
        if it["split"] != split:
            continue
        if kind == "human" and it["human"] is not None:
            x, y, ok = it["human"]
            w = np.repeat(ok[:, None], 4, 1).astype(np.float32)
            w[:, 0] = 1.0
            seqs.append((x, y, w))
        elif kind == "pedal":
            for x, y, interval in it["pedal"]:
                w = np.repeat(np.sqrt(np.clip(interval, 0.05, 2))[:, None], y.shape[1], 1)
                w[:, -1] = 0.5
                seqs.append((x, y, w.astype(np.float32)))
    return seqs


@torch.no_grad()
def evaluate(model, seqs, loss_fn):
    model.eval()
    total = weight = 0.0
    for x, y, w in seqs:
        x, y, w = (torch.from_numpy(v)[None].to(DEVICE) for v in (x, y, w))
        s = float(w.sum())
        total += float(loss_fn(model(x), y, w)) * s
        weight += s
    model.train()
    return total / weight


def main():
    kind, src, dest = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    budget = float(sys.argv[4]) if len(sys.argv) > 4 else 600
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    items = pickle.load(open(src / "data.pkl", "rb"))
    train, val = load(kind, items, "train"), load(kind, items, "val")
    inputs = train[0][0].shape[1]
    outputs = 8 if kind == "human" else train[0][1].shape[1]
    loss_fn = human_loss if kind == "human" else pedal_loss
    augment = augment_human if kind == "human" else augment_pedal
    model = Net(inputs, outputs, *CONFIG[kind]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=0.02)
    stream = chunks(train, 400, 48, rng, augment)
    begin, step, best = time.time(), 0, 1e9
    while (used := (time.time() - begin) / budget) < 1:
        for group in opt.param_groups:   # 짧은 예열 후 코사인 감소
            group["lr"] = 2e-3 * min(1, (step + 1) / 200) * (0.02 + 0.98 * (np.cos(np.pi * used) + 1) / 2)
        x, y, w = next(stream)
        loss = loss_fn(model(x), y, w)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 400 == 0:
            v = evaluate(model, val, loss_fn)
            mark = ""
            if v < best:
                best, mark = v, " *"
                state = {k: t.detach().cpu().numpy().astype(np.float16)
                         for k, t in model.state_dict().items()}
                np.savez_compressed(dest, **state)
            print(f"{time.time() - begin:6.0f}s step {step} train {loss.item():.4f} val {v:.4f}{mark}",
                  flush=True)
    print("best", best)


if __name__ == "__main__":
    main()
