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

from qqqnn.models.base import Model, Prep, horizon_scale, register, to_weekly

torch.set_num_threads(4)


class MultiTaskNet(nn.Module):
    """可选两种「自动调节神经元占比」的机制（默认关闭）：

    - 输入闸门：每个特征乘以 g_i = sigmoid(a_i)，配合 L1 惩罚，训练会自动压低没用的特征
    - 隐藏层缩放：每个隐藏神经元乘以可学习的 γ_j，配合 L1 惩罚；训练后 |γ| 很小的神经元被剪掉
    """

    def __init__(self, n_in: int, hidden: list[int], dropout: float,
                 input_gate: bool = False, hidden_gate: bool = False):
        super().__init__()
        self.lins = nn.ModuleList()
        d = n_in
        for h in hidden:
            self.lins.append(nn.Linear(d, h))
            d = h
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d, 3)  # [up_logit, crash_logit, log_vol]
        self.gate_logit = nn.Parameter(torch.full((n_in,), 2.0)) if input_gate else None  # 初始 g≈0.88
        self.gammas = nn.ParameterList([nn.Parameter(torch.ones(h)) for h in hidden]) if hidden_gate else None
        for i, h in enumerate(hidden):
            self.register_buffer(f"mask{i}", torch.ones(h))  # 剪枝掩码

    def input_gates(self) -> torch.Tensor | None:
        return None if self.gate_logit is None else torch.sigmoid(self.gate_logit)

    def masks(self) -> list[torch.Tensor]:
        return [getattr(self, f"mask{i}") for i in range(len(self.lins))]

    def penalty(self, l1_input: float, l1_hidden: float) -> torch.Tensor:
        pen = torch.zeros(())
        if self.gate_logit is not None:
            pen = pen + l1_input * self.input_gates().mean()
        if self.gammas is not None:
            pen = pen + l1_hidden * torch.stack([g.abs().mean() for g in self.gammas]).mean()
        return pen

    def forward(self, x, return_acts: bool = False):
        g = self.input_gates()
        h = x * g if g is not None else x
        acts = [h]
        for i, lin in enumerate(self.lins):
            h = torch.relu(lin(h))
            if self.gammas is not None:
                h = h * self.gammas[i]
            h = h * self.masks()[i]
            acts.append(h)
            h = self.drop(h)
        out = self.head(h)
        return (out, acts) if return_acts else out

    @torch.no_grad()
    def prune(self, rel_threshold: float) -> list[int]:
        """剪掉 |γ| < 阈值 × 本层最大 |γ| 的神经元；返回各隐藏层剩余的活跃神经元数。"""
        if self.gammas is not None:
            for i, gm in enumerate(self.gammas):
                a = gm.abs()
                getattr(self, f"mask{i}").copy_((a >= rel_threshold * a.max()).float())
        return [int(m.sum()) for m in self.masks()]

    @torch.no_grad()
    def snapshot(self, x: torch.Tensor | None = None) -> dict:
        """网络的全部参数（以及输入 x 的各层激活），供逐周追踪和训练视频使用。"""
        snap = {
            "W": [lin.weight.numpy().copy() for lin in self.lins] + [self.head.weight.numpy().copy()],
            "b": [lin.bias.numpy().copy() for lin in self.lins] + [self.head.bias.numpy().copy()],
            "input_gate": None if self.gate_logit is None else self.input_gates().numpy().copy(),
            "gamma": None if self.gammas is None else [g.numpy().copy() for g in self.gammas],
            "mask": [m.numpy().copy() for m in self.masks()],
        }
        if x is not None:
            was = self.training
            self.eval()
            out, acts = self(x, return_acts=True)
            self.train(was)
            snap["acts"] = [a.numpy().mean(0) for a in acts] + [out.numpy().mean(0)]
        return snap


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

    def _gates(self) -> dict:
        return {"input": False, "hidden": False, **self.params.get("gates", {})}

    def _make_net(self, n_in: int) -> tuple[MultiTaskNet, torch.optim.Optimizer]:
        p, g = self.params, self._gates()
        net = MultiTaskNet(n_in, p["hidden"], p["dropout"], g["input"], g["hidden"])
        gate_params = [q for n, q in net.named_parameters() if n.startswith(("gate_logit", "gammas"))]
        base = [q for n, q in net.named_parameters() if not n.startswith(("gate_logit", "gammas"))]
        groups = [{"params": base, "weight_decay": p["weight_decay"]}]
        if gate_params:  # 闸门参数不做权重衰减，用更大的学习率，否则早停前来不及分化
            groups.append({"params": gate_params, "weight_decay": 0.0, "lr": g.get("lr", p["lr"] * 10)})
        return net, torch.optim.AdamW(groups, lr=p["lr"])

    def _penalty(self, net: MultiTaskNet) -> torch.Tensor:
        g = self._gates()
        return net.penalty(g.get("l1_input", 0.0), g.get("l1_hidden", 0.0))

    def fit(self, Xtr, Ytr, Xva, Yva, tracker, fold):
        p = self.params
        Ytr, Yva = to_weekly(Xtr, Ytr), to_weekly(Xva, Yva)
        self.prep = Prep().fit(Xtr)
        xtr, ytr = _tensors(self.prep.transform(Xtr), Ytr)
        xva, yva = _tensors(self.prep.transform(Xva), Yva)
        self.vol_mean = float(ytr[:, 2].mean())  # 波动率头预测相对均值的偏差，训练更稳
        self.nets = []
        for seed in p["seeds"]:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net, opt = self._make_net(xtr.shape[1])
            best, best_state, best_epoch, wait = np.inf, None, 0, 0
            for epoch in range(p["max_epochs"]):
                net.train()
                order = rng.permutation(len(xtr))  # 只在训练集内部打乱小批次顺序，不跨时间切分
                tot = 0.0
                for i in range(0, len(order), p["batch_size"]):
                    b = order[i:i + p["batch_size"]]
                    loss, _ = self._loss(net(xtr[b]), ytr[b], self.vol_mean)
                    loss = loss + self._penalty(net)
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
            active = net.prune(self._gates().get("prune_threshold", 0.0))
            net.eval()
            self.nets.append(net)
            tracker.log(kind="seed_done", model="mlp", fold=fold, seed=seed,
                        best_epoch=best_epoch, best_val_loss=best, active=active)

    def gate_summary(self) -> dict:
        """各种子平均的输入闸门值、各隐藏层的活跃神经元数。"""
        g = [n.input_gates() for n in self.nets]
        return {
            "input_gate": None if g[0] is None else torch.stack(g).mean(0).detach().numpy(),
            "active": [float(np.mean([int(m.sum()) for m in [n.masks()[i] for n in self.nets]]))
                       for i in range(len(self.nets[0].lins))],
        }

    HEADS = ("上涨", "大跌", "波动")

    def anatomy(self, X: pd.DataFrame, top: int = 3) -> dict:
        """网络里都有什么：每个输入特征的闸门值与影响占比、各隐藏层的活跃神经元、每个隐藏神经元主要看哪些特征。

        影响占比用梯度敏感度：样本上 |∂输出/∂特征| 的平均（特征已标准化，所以可以直接比较），
        对每个输出头分别归一化成百分比，再对集成里的各个种子取平均。隐藏神经元的「主要看」只画第一个种子
        （不同种子的神经元编号互不对应，不能平均）。
        """
        cols = self.prep.cols
        x = torch.tensor(self.prep.transform(X[cols]))
        sens, layers, neurons = [], [], []
        for s, net in enumerate(self.nets):
            xi = x.clone().requires_grad_(True)
            out, acts = net(xi, return_acts=True)
            per_head = []
            for k in range(out.shape[1]):
                (g,) = torch.autograd.grad(out[:, k].sum(), xi, retain_graph=True)
                a = g.abs().mean(0).numpy()
                per_head.append(a / a.sum() if a.sum() > 0 else a)
            sens.append(np.stack(per_head))  # [头, 特征]
            masks = [m.numpy().astype(bool) for m in net.masks()]
            layers.append([int(m.sum()) for m in masks])
            if s == 0:
                head_w = net.head.weight.detach().abs().numpy()  # [头, 最后一层]
                for li, h in enumerate(acts[1:]):
                    for j in np.flatnonzero(masks[li]):
                        (g,) = torch.autograd.grad(h[:, j].sum(), xi, retain_graph=True)
                        a = g.abs().mean(0).numpy()
                        if a.sum() == 0:
                            continue
                        a = a / a.sum()
                        idx = np.argsort(a)[::-1][:top]
                        serves = None
                        if li == len(masks) - 1:
                            w = head_w[:, j]
                            serves = {self.HEADS[k]: float(w[k] / w.sum()) for k in range(len(w))}
                        neurons.append({"layer": li + 1, "id": int(j),
                                        "active_rate": float((h[:, j] > 0).float().mean()),
                                        "top": [(cols[i], float(a[i])) for i in idx], "serves": serves})
        S = np.mean(sens, axis=0)
        gates = self.gate_summary()["input_gate"]
        inputs = [{"feature": c, "gate": None if gates is None else float(gates[i]),
                   **{h: float(S[k, i]) for k, h in enumerate(self.HEADS)}} for i, c in enumerate(cols)]
        return {"inputs": inputs, "hidden_sizes": list(self.params["hidden"]),
                "active": np.mean(layers, axis=0).round(1).tolist(), "active_by_seed": layers,
                "neurons": neurons, "heads": list(self.HEADS), "n_seeds": len(self.nets),
                "n_samples": len(X), "prune_threshold": self._gates().get("prune_threshold")}

    def predict(self, X):
        x = torch.tensor(self.prep.transform(X))
        with torch.no_grad():
            outs = torch.stack([net(x) for net in self.nets]).numpy()  # [种子, 样本, 3]
        p_up = 1 / (1 + np.exp(-outs[:, :, 0]))
        p_crash = 1 / (1 + np.exp(-outs[:, :, 1]))
        log_vol = outs[:, :, 2] + self.vol_mean
        return pd.DataFrame({
            "p_up": p_up.mean(0), "p_crash": p_crash.mean(0),
            "vol": np.exp(log_vol.mean(0)) * horizon_scale(X), "p_up_std": p_up.std(0),
        }, index=X.index)


@register("mlp_gated")
class GatedMLP(MLP):
    """同一个多任务 MLP，打开输入闸门与隐藏层剪枝（参数见 configs/model.yaml 的 mlp.gates）。"""

    params_from = "mlp"

    def __init__(self, cfg_params: dict):
        super().__init__({**cfg_params, "gates": {**cfg_params.get("gates", {}), "input": True, "hidden": True}})
