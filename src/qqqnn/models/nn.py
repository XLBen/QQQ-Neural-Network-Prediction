"""多任务小型神经网络 + 深度集成。

结构：输入 → 共享隐藏层（Linear-ReLU-Dropout）×N → 三个输出头（上涨 logit、大跌 logit、对数波动率）
防过拟合：小容量、dropout、AdamW 权重衰减、按验证损失早停、标签平滑、多随机种子集成。
每个 epoch 都写一次训练进度，前端据此画实时损失曲线。

训练时把集成里的全部种子堆叠成一个批量网络（torch.func.vmap），一次前向/反向同时训练所有种子：
每个种子仍有自己的初始化、小批次顺序、早停和最优参数，只是不再逐个串行，CPU 上约快 3–5 倍。
线程数由 configs/base.yaml 的 compute 决定（pipeline 里设置），这里不写死。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.func import functional_call, stack_module_state, vmap

from qqqnn.models.base import Model, Prep, horizon_scale, register, to_weekly


class MultiTaskNet(nn.Module):
    """可选两种「自动调节神经元占比」的机制（默认关闭）：

    - 输入闸门：每个特征乘以 g_i = sigmoid(a_i)，配合 L1 惩罚，训练会自动压低没用的特征
    - 隐藏层缩放：每个隐藏神经元乘以可学习的 γ_j，配合 L1 惩罚；训练后 |γ| 很小的神经元被剪掉

    可选的结构（默认关闭，关闭时与原结构完全相同）：

    - head_hidden > 0：三个任务各有一个 head_hidden 个神经元的小输出塔，而不是共用一个线性输出层
    - skip：输入（闸门之后）直接线性连到三个输出（宽 + 深），初始为 0，网络只需学「线性之外」的部分
    - n_path > 0：再加 n_path 个逐日走向输出（第 1..n_path 个交易日收盘相对今天是否上涨的 logit）
    """

    N_OUT = 3  # [up_logit, crash_logit, log_vol]（+ n_path 个逐日走向 logit）

    def __init__(self, n_in: int, hidden: list[int], dropout: float,
                 input_gate: bool = False, hidden_gate: bool = False,
                 head_hidden: int = 0, skip: bool = False, n_path: int = 0):
        super().__init__()
        self.n_out = self.N_OUT + n_path
        self.lins = nn.ModuleList()
        d = n_in
        for h in hidden:
            self.lins.append(nn.Linear(d, h))
            d = h
        self.drop = nn.Dropout(dropout)
        if head_hidden > 0:
            self.head = None
            self.towers = nn.ModuleList(
                nn.Sequential(nn.Linear(d, head_hidden), nn.ReLU(), nn.Linear(head_hidden, 1))
                for _ in range(self.n_out))
        else:
            self.head = nn.Linear(d, self.n_out)
            self.towers = None
        self.skip = None
        if skip:
            self.skip = nn.Linear(n_in, self.n_out, bias=False)
            nn.init.zeros_(self.skip.weight)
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
        x0 = h
        acts = [h]
        for i, lin in enumerate(self.lins):
            h = torch.relu(lin(h))
            if self.gammas is not None:
                h = h * self.gammas[i]
            h = h * self.masks()[i]
            acts.append(h)
            h = self.drop(h)
        out = self.head(h) if self.head is not None else torch.cat([t(h) for t in self.towers], dim=-1)
        if self.skip is not None:
            out = out + self.skip(x0)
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
        head = [] if self.head is None else [self.head]  # 视频只画共用输出层的结构
        snap = {
            "W": [lin.weight.numpy().copy() for lin in [*self.lins, *head]],
            "b": [lin.bias.numpy().copy() for lin in [*self.lins, *head]],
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


def _tensors(Z: np.ndarray, Y: pd.DataFrame, n_path: int = 0):
    """标签矩阵 [样本, 3 + n_path]；逐日走向在目标期之外是 NaN，损失里按掩码跳过。"""
    x = torch.tensor(Z)
    cols = [Y["y_up"], Y["y_crash"], np.log(Y["y_vol"])]
    cols += [Y[f"y_up_h{k}"] if f"y_up_h{k}" in Y else np.full(len(Y), np.nan) for k in range(1, n_path + 1)]
    y = torch.tensor(np.column_stack(cols), dtype=torch.float32)
    return x, y


@register("mlp")
class MLP(Model):
    def _loss(self, out, y, vol_mean):
        """各任务损失的加权和。out / y 形如 [..., 样本, 3]：二维时返回标量，三维（[种子, 样本, 3]）时每个种子一个值。"""
        p = self.params
        w = p["loss_weights"]
        ls = p.get("label_smoothing", 0.0)
        up_t = y[..., 0] * (1 - ls) + 0.5 * ls
        bce = nn.functional.binary_cross_entropy_with_logits
        l_up = bce(out[..., 0], up_t, reduction="none").mean(-1)
        l_crash = bce(out[..., 1], y[..., 1], reduction="none").mean(-1)
        l_vol = ((out[..., 2] + vol_mean - y[..., 2]) ** 2).mean(-1)
        total = w["up"] * l_up + w["crash"] * l_crash + w["vol"] * l_vol
        if out.shape[-1] > 3:  # 逐日走向：只在有标签的位置算 BCE（掩码，不用数据相关的分支，vmap 可用）
            yp = y[..., 3:]
            m = (~torch.isnan(yp)).float()
            yt = torch.nan_to_num(yp) * (1 - ls) + 0.5 * ls
            lp = bce(out[..., 3:], yt, reduction="none") * m
            total = total + w.get("path", 0.5) * lp.sum((-1, -2)) / m.sum((-1, -2)).clamp(min=1)
        return total, l_up

    def _gates(self) -> dict:
        return {"input": False, "hidden": False, **self.params.get("gates", {})}

    def _build_net(self, n_in: int) -> MultiTaskNet:
        p, g = self.params, self._gates()
        return MultiTaskNet(n_in, p["hidden"], p["dropout"], g["input"], g["hidden"],
                            head_hidden=int(p.get("head_hidden", 0)), skip=bool(p.get("skip", False)),
                            n_path=self._n_path())

    def _n_path(self) -> int:
        return int(self.params.get("n_path", 0))

    def _optimizer(self, named: list[tuple[str, torch.Tensor]]) -> torch.optim.Optimizer:
        p, g = self.params, self._gates()
        is_gate = [n.startswith(("gate_logit", "gammas")) for n, _ in named]
        groups = [{"params": [q for (_, q), gt in zip(named, is_gate, strict=True) if not gt],
                   "weight_decay": p["weight_decay"]}]
        if any(is_gate):  # 闸门参数不做权重衰减，用更大的学习率，否则早停前来不及分化
            groups.append({"params": [q for (_, q), gt in zip(named, is_gate, strict=True) if gt],
                           "weight_decay": 0.0, "lr": g.get("lr", p["lr"] * 10)})
        return torch.optim.AdamW(groups, lr=p["lr"])

    def _make_net(self, n_in: int) -> tuple[MultiTaskNet, torch.optim.Optimizer]:
        """单个网络 + 优化器（逐周实验 online.py 用）。"""
        net = self._build_net(n_in)
        return net, self._optimizer(list(net.named_parameters()))

    def _penalty(self, net: MultiTaskNet) -> torch.Tensor:
        g = self._gates()
        return net.penalty(g.get("l1_input", 0.0), g.get("l1_hidden", 0.0))

    def _stacked_penalty(self, params: dict[str, torch.Tensor]) -> torch.Tensor:
        """与 MultiTaskNet.penalty 相同，但作用在堆叠参数上，每个种子一个值。"""
        g = self._gates()
        pen = torch.zeros(next(iter(params.values())).shape[0])
        if "gate_logit" in params:
            pen = pen + g.get("l1_input", 0.0) * torch.sigmoid(params["gate_logit"]).mean(-1)
        gammas = [q for n, q in params.items() if n.startswith("gammas.")]
        if gammas:
            pen = pen + g.get("l1_hidden", 0.0) * torch.stack([q.abs().mean(-1) for q in gammas]).mean(0)
        return pen

    def fit(self, Xtr, Ytr, Xva, Yva, tracker, fold):
        p = self.params
        Ytr, Yva = to_weekly(Xtr, Ytr), to_weekly(Xva, Yva)
        self.prep = Prep().fit(Xtr)
        xtr, ytr = _tensors(self.prep.transform(Xtr), Ytr, self._n_path())
        xva, yva = _tensors(self.prep.transform(Xva), Yva, self._n_path())
        self.vol_mean = float(ytr[:, 2].mean())  # 波动率头预测相对均值的偏差，训练更稳
        seeds = list(p["seeds"])
        nets = []
        for seed in seeds:  # 每个种子各自的初始化，与逐个训练时相同
            torch.manual_seed(seed)
            nets.append(self._build_net(xtr.shape[1]))
        self.nets = self._fit_stacked(nets, seeds, xtr, ytr, xva, yva, tracker, fold)

    def _fit_stacked(self, nets, seeds, xtr, ytr, xva, yva, tracker, fold) -> list[MultiTaskNet]:
        """全部种子堆叠成一个批量网络同时训练；每个种子独立早停、各自保留验证损失最好的参数。"""
        p = self.params
        S, n, bs = len(nets), len(xtr), p["batch_size"]
        params, buffers = stack_module_state(nets)  # 参数多一维 [种子, ...]
        base = nets[0]

        def call(pp, bb, xb):
            return functional_call(base, (pp, bb), (xb,))

        fwd_train = vmap(call, randomness="different")       # 每个种子自己的 dropout
        fwd_eval = vmap(call, in_dims=(0, 0, None))          # 验证集所有种子共用
        opt = self._optimizer(list(params.items()))
        rngs = [np.random.default_rng(s) for s in seeds]
        best = np.full(S, np.inf)
        best_state: list[dict | None] = [None] * S
        best_epoch, wait = [0] * S, [0] * S
        active = np.ones(S, dtype=bool)
        yva_s = yva.expand(S, -1, -1)
        for epoch in range(p["max_epochs"]):
            if not active.any():
                break
            base.train()
            # 只在训练集内部打乱小批次顺序，不跨时间切分；每个种子有自己的顺序
            order = torch.from_numpy(np.stack([r.permutation(n) for r in rngs]))
            tot = torch.zeros(S)
            for i in range(0, n, bs):
                b = order[:, i:i + bs]
                loss, _ = self._loss(fwd_train(params, buffers, xtr[b]), ytr[b], self.vol_mean)
                loss = loss + self._stacked_penalty(params)
                opt.zero_grad()
                loss.sum().backward()  # 各种子的损失相加：梯度互不干扰，等价于分别训练
                opt.step()
                tot += loss.detach() * b.shape[1]
            base.eval()
            with torch.no_grad():
                vloss, vup = self._loss(fwd_eval(params, buffers, xva), yva_s, self.vol_mean)
            for s in np.flatnonzero(active):  # 已早停的种子继续被更新但不再记录，最终用它的最优参数
                v = float(vloss[s])
                tracker.log(kind="epoch", model="mlp", fold=fold, seed=seeds[s], epoch=epoch,
                            train_loss=float(tot[s]) / n, val_loss=v, val_up_loss=float(vup[s]))
                if v < best[s] - 1e-5:
                    best[s], best_epoch[s], wait[s] = v, epoch, 0
                    best_state[s] = {k: q[s].detach().clone() for k, q in params.items()}
                else:
                    wait[s] += 1
                    if wait[s] >= p["patience"]:
                        active[s] = False
        out = []
        for s, net in enumerate(nets):
            net.load_state_dict({**best_state[s], **{k: q[s] for k, q in buffers.items()}})
            act = net.prune(self._gates().get("prune_threshold", 0.0))
            net.eval()
            out.append(net)
            tracker.log(kind="seed_done", model="mlp", fold=fold, seed=seeds[s],
                        best_epoch=best_epoch[s], best_val_loss=float(best[s]), active=act)
        return out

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
            for k in range(len(self.HEADS)):
                (g,) = torch.autograd.grad(out[:, k].sum(), xi, retain_graph=True)
                a = g.abs().mean(0).numpy()
                per_head.append(a / a.sum() if a.sum() > 0 else a)
            sens.append(np.stack(per_head))  # [头, 特征]
            masks = [m.numpy().astype(bool) for m in net.masks()]
            layers.append([int(m.sum()) for m in masks])
            if s == 0:
                head_w = None if net.head is None else net.head.weight.detach().abs().numpy()[:len(self.HEADS)]
                for li, h in enumerate(acts[1:]):
                    for j in np.flatnonzero(masks[li]):
                        (g,) = torch.autograd.grad(h[:, j].sum(), xi, retain_graph=True)
                        a = g.abs().mean(0).numpy()
                        if a.sum() == 0:
                            continue
                        a = a / a.sum()
                        idx = np.argsort(a)[::-1][:top]
                        serves = None
                        if li == len(masks) - 1 and head_w is not None:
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
        out = pd.DataFrame({
            "p_up": p_up.mean(0), "p_crash": p_crash.mean(0),
            "vol": np.exp(log_vol.mean(0)) * horizon_scale(X), "p_up_std": p_up.std(0),
        }, index=X.index)
        for k in range(self._n_path()):  # 逐日走向：第 k+1 个交易日收盘相对今天上涨的概率
            out[f"p_h{k + 1}"] = (1 / (1 + np.exp(-outs[:, :, 3 + k]))).mean(0)
        return out


@register("mlp_gated")
class GatedMLP(MLP):
    """同一个多任务 MLP，打开输入闸门与隐藏层剪枝（参数见 configs/model.yaml 的 mlp.gates）。"""

    params_from = "mlp"

    def __init__(self, cfg_params: dict):
        super().__init__({**cfg_params, "gates": {**cfg_params.get("gates", {}), "input": True, "hidden": True}})
