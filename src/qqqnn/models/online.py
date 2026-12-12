"""逐周训练：先训练底模，再每周热启动微调（用于逐周训练实验与训练回放视频）。

和 MLP 的区别：
- pretrain：在底模截止日之前的数据上训练一次。overfit=True 时关掉 dropout、权重衰减、标签平滑和早停，
  一直训练到 max_epochs（即「先过拟合」）
- finetune：每周拿到新一周的标签后，在「最近 recent_weeks 周 + 同样多的随机旧样本（回放）」上
  用较小的学习率训练 finetune_epochs 个 epoch；可选输入噪声 noise_x、标签翻转 flip_p（即「加污染」）
- 标准化参数 Prep 只在底模训练时拟合一次，避免周与周之间尺度漂移
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from qqqnn.models.base import Prep, register, to_weekly
from qqqnn.models.nn import MLP, _tensors


@register("mlp_online")
class OnlineMLP(MLP):
    params_from = "mlp"

    def pretrain(self, Xtr, Ytr, Xva, Yva, tracker, overfit: bool = False) -> None:
        if not overfit:
            self.fit(Xtr, Ytr, Xva, Yva, tracker, "底模")
            return
        p = self.params
        self.prep = Prep().fit(Xtr)
        xtr, ytr = _tensors(self.prep.transform(Xtr), to_weekly(Xtr, Ytr), self._n_path())
        self.vol_mean = float(ytr[:, 2].mean())
        saved = {k: p.get(k) for k in ("dropout", "weight_decay", "label_smoothing")}
        p.update(dropout=0.0, weight_decay=0.0, label_smoothing=0.0)
        self.nets = []
        for seed in p["seeds"]:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net, opt = self._make_net(xtr.shape[1])
            for epoch in range(p["overfit_epochs"]):
                tot = self._epoch(net, opt, xtr, ytr, rng)
                tracker.log(kind="epoch", model="mlp", fold="底模（过拟合）", seed=seed, epoch=epoch,
                            train_loss=tot, val_loss=float("nan"), val_up_loss=float("nan"))
            net.prune(self._gates().get("prune_threshold", 0.0))
            net.eval()
            self.nets.append(net)
        p.update(saved)

    def _epoch(self, net, opt, x, y, rng, noise_x: float = 0.0) -> float:
        p = self.params
        net.train()
        order = rng.permutation(len(x))
        tot = 0.0
        for i in range(0, len(order), p["batch_size"]):
            b = order[i:i + p["batch_size"]]
            xb = x[b]
            if noise_x:
                xb = xb + noise_x * torch.randn_like(xb)
            loss, _ = self._loss(net(xb), y[b], self.vol_mean)
            loss = loss + self._penalty(net)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        net.eval()
        return tot / len(x)

    def finetune(self, X: pd.DataFrame, Y: pd.DataFrame, seed: int, noise_x: float = 0.0,
                 flip_p: float = 0.0) -> None:
        """在新数据上热启动微调全部种子的网络。seed 用于噪声与小批次顺序，保证可复现。"""
        p = self.params
        x, y = _tensors(self.prep.transform(X), to_weekly(X, Y), self._n_path())
        rng = np.random.default_rng(seed)
        if flip_p:  # 标签污染：以概率 flip_p 翻转涨跌标签
            flip = torch.tensor(rng.random(len(y)) < flip_p)
            y = y.clone()
            y[flip, 0] = 1 - y[flip, 0]
        for k, net in enumerate(self.nets):
            if not hasattr(net, "_ft_opt"):
                groups = [{"params": [q for q in net.parameters() if q.requires_grad]}]
                net._ft_opt = torch.optim.AdamW(groups, lr=p["finetune_lr"], weight_decay=p["weight_decay"])
            for _ in range(p["finetune_epochs"]):
                self._epoch(net, net._ft_opt, x, y, np.random.default_rng(seed * 100 + k), noise_x)
            net.prune(self._gates().get("prune_threshold", 0.0))

    def train_auc(self, X: pd.DataFrame, Y: pd.DataFrame) -> float:
        """训练集（见过的数据）上的方向 AUC，用来对照样本外 AUC。"""
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(Y["y_up"], self.predict(X)["p_up"]))

    def snapshot(self, X_row: pd.DataFrame) -> dict:
        """种子 0 网络的全部参数与这一周输入的各层激活。"""
        return self.nets[0].snapshot(torch.tensor(self.prep.transform(X_row)))


def shuffle_labels(Y: pd.DataFrame, seed: int) -> pd.DataFrame:
    """随机标签对照：在训练样本之间打乱整行标签（保留标签分布，切断与特征的联系）。"""
    rng = np.random.default_rng(seed)
    cols = ["y_up", "y_crash", "y_vol", "y_ret"]
    out = Y.copy()
    out[cols] = Y[cols].to_numpy()[rng.permutation(len(Y))]
    return out

