"""多任务小型神经网络 + 深度集成。

结构：输入 → 共享隐藏层（Linear-ReLU-Dropout）×N → 三个输出头（上涨 logit、大跌 logit、对数波动率）
防过拟合：小容量、dropout、AdamW 权重衰减、按验证损失早停、标签平滑、多随机种子集成。
每个 epoch 都写一次训练进度，前端据此画实时损失曲线。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from qqqnn.models.base import Model, Prep, register

torch.set_num_threads(4)


class MultiTaskNet(nn.Module):
    def __init__(self, n_in: int, hidden: list[int], dropout: float):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, 3)  # [up_logit, crash_logit, log_vol]

    def forward(self, x):
        return self.head(self.body(x))


def _tensors(Z: np.ndarray, Y: pd.DataFrame):
    x = torch.tensor(Z)
    y = torch.tensor(np.column_stack([Y["y_up"], Y["y_crash"], np.log(Y["y_vol"])]), dtype=torch.float32)
    return x, y


@register("mlp")
class MLP(Model):
    def _loss(self, out, y, vol_mean):
        p = self.params
        w = p["loss_weights"]
        ls = p.get("label_smoothing", 0.0)
        up_t = y[:, 0] * (1 - ls) + 0.5 * ls
        bce = nn.functional.binary_cross_entropy_with_logits
        l_up = bce(out[:, 0], up_t)
        l_crash = bce(out[:, 1], y[:, 1])
        l_vol = nn.functional.mse_loss(out[:, 2] + vol_mean, y[:, 2])
        return w["up"] * l_up + w["crash"] * l_crash + w["vol"] * l_vol, l_up

    def fit(self, Xtr, Ytr, Xva, Yva, tracker, fold):
        p = self.params
        self.prep = Prep().fit(Xtr)
        xtr, ytr = _tensors(self.prep.transform(Xtr), Ytr)
        xva, yva = _tensors(self.prep.transform(Xva), Yva)
        self.vol_mean = float(ytr[:, 2].mean())  # 波动率头预测相对均值的偏差，训练更稳
        self.nets = []
        for seed in p["seeds"]:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = MultiTaskNet(xtr.shape[1], p["hidden"], p["dropout"])
            opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
            best, best_state, best_epoch, wait = np.inf, None, 0, 0
            for epoch in range(p["max_epochs"]):
                net.train()
                order = rng.permutation(len(xtr))  # 只在训练集内部打乱小批次顺序，不跨时间切分
                tot = 0.0
                for i in range(0, len(order), p["batch_size"]):
                    b = order[i:i + p["batch_size"]]
                    loss, _ = self._loss(net(xtr[b]), ytr[b], self.vol_mean)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    tot += loss.item() * len(b)
                net.eval()
                with torch.no_grad():
                    vloss, vup = self._loss(net(xva), yva, self.vol_mean)
                vloss = float(vloss)
                tracker.log(kind="epoch", model="mlp", fold=fold, seed=seed, epoch=epoch,
                            train_loss=tot / len(xtr), val_loss=vloss, val_up_loss=float(vup))
                if vloss < best - 1e-5:
                    best, best_epoch, wait = vloss, epoch, 0
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    wait += 1
                    if wait >= p["patience"]:
                        break
            net.load_state_dict(best_state)
            net.eval()
            self.nets.append(net)
            tracker.log(kind="seed_done", model="mlp", fold=fold, seed=seed,
                        best_epoch=best_epoch, best_val_loss=best)

    def predict(self, X):
        x = torch.tensor(self.prep.transform(X))
        with torch.no_grad():
            outs = torch.stack([net(x) for net in self.nets]).numpy()  # [种子, 样本, 3]
        p_up = 1 / (1 + np.exp(-outs[:, :, 0]))
        p_crash = 1 / (1 + np.exp(-outs[:, :, 1]))
        log_vol = outs[:, :, 2] + self.vol_mean
        return pd.DataFrame({
            "p_up": p_up.mean(0), "p_crash": p_crash.mean(0),
            "vol": np.exp(log_vol.mean(0)), "p_up_std": p_up.std(0),
        }, index=X.index)
