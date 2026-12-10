"""输入闸门与隐藏层剪枝：训练应自动压低无用特征、剪掉多余神经元。"""

import numpy as np
import pandas as pd
import torch

from qqqnn.models.nn import MLP, MultiTaskNet
from qqqnn.tracking import NullTracker

PARAMS = dict(hidden=[16, 8], dropout=0.1, lr=0.001, weight_decay=0.001, max_epochs=200, patience=20,
              batch_size=64, seeds=[0], label_smoothing=0.0, loss_weights={"up": 1, "crash": 0.5, "vol": 0.5},
              gates=dict(input=True, hidden=True, l1_input=0.05, l1_hidden=0.05, prune_threshold=0.1, lr=0.01))


def _data(n=2000, k=8, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.standard_normal((n, k)), columns=[f"f{i}" for i in range(k)],
                     index=pd.date_range("2000-01-07", periods=n, freq="W-FRI"))
    logit = 2.0 * X.f0 - 1.5 * X.f1
    Y = pd.DataFrame({"y_up": (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float),
                      "y_crash": (rng.random(n) < 0.1).astype(float),
                      "y_vol": np.exp(-4 + 0.3 * X.f0.abs() + 0.1 * rng.standard_normal(n)), "y_ret": 0.0},
                     index=X.index)
    return X, Y


def test_gates_keep_signal_and_suppress_noise():
    X, Y = _data()
    m = MLP(PARAMS)
    m.fit(X[:1600], Y[:1600], X[1600:], Y[1600:], NullTracker(), "t")
    g = m.gate_summary()["input_gate"]
    assert g[:2].min() > 3 * g[2:].max()


def test_prune_masks_small_neurons_and_keeps_shapes():
    net = MultiTaskNet(5, [6, 4], 0.0, input_gate=True, hidden_gate=True)
    with torch.no_grad():
        net.gammas[0].copy_(torch.tensor([1.0, 0.01, 1.0, 0.02, 0.5, 1.0]))
    assert net.prune(0.1) == [4, 4]
    out, acts = net(torch.randn(3, 5), return_acts=True)
    assert out.shape == (3, 3) and acts[1][:, [1, 3]].abs().sum() == 0
    snap = net.snapshot(torch.randn(3, 5))
    assert [w.shape for w in snap["W"]] == [(6, 5), (4, 6), (3, 4)] and len(snap["acts"]) == 4


def test_gates_off_by_default():
    net = MultiTaskNet(5, [6, 4], 0.0)
    assert net.input_gates() is None and float(net.penalty(1.0, 1.0)) == 0.0
