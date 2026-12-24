"""PyTorch 없이 양방향 GRU를 계산하는 가벼운 추론기."""
from __future__ import annotations

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def _gru(x, w_ih, w_hh, b_ih, b_hh):
    hidden = w_hh.shape[1]
    # 입력 항은 한 번에 계산하고 순환 항만 시간순으로 돕니다
    xi = x @ w_ih.T + b_ih
    w_gate, w_new = w_hh[: 2 * hidden], w_hh[2 * hidden:]
    b_gate, b_new = b_hh[: 2 * hidden], b_hh[2 * hidden:]
    h = np.zeros(hidden, np.float32)
    out = np.empty((len(x), hidden), np.float32)
    for t in range(len(x)):
        gates = _sigmoid(xi[t, : 2 * hidden] + w_gate @ h + b_gate)
        reset, update = gates[:hidden], gates[hidden:]
        new = np.tanh(xi[t, 2 * hidden:] + reset * (w_new @ h + b_new))
        h = (1 - update) * new + update * h
        out[t] = h
    return out


class BiGRU:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.w = {k: data[k].astype(np.float32) if data[k].dtype.kind == "f" else data[k]
                      for k in data.files}
        self.layers = sum(k.startswith("gru.weight_ih_l") and not k.endswith("reverse")
                          for k in self.w)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        w, h = self.w, np.asarray(x, np.float32)
        for layer in range(self.layers):
            parts = []
            for suffix in ("", "_reverse"):
                args = [w[f"gru.{n}_l{layer}{suffix}"]
                        for n in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")]
                parts.append(_gru(h[::-1], *args)[::-1] if suffix else _gru(h, *args))
            h = np.concatenate(parts, 1)
        return h @ w["head.weight"].T + w["head.bias"]
