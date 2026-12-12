"""B1 岭回归；M1/M2 仅学习时序样本外方差的乘法修正。"""

import numpy as np
import pandas as pd

from .contracts import require_training
from .splits import before, inner_blocks, split, weights


def qlike(actual, predicted):
    a, b = np.asarray(actual, float), np.asarray(predicted, float)
    if not np.all(np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)):
        raise ValueError("方差必须有限且为正")
    ratio = a / b
    return ratio - np.log(ratio) - 1


def _har(rows, cfg):
    require_training(cfg)
    x = np.stack(rows.har)
    w = weights(rows)
    y = np.log((rows.variance / rows.h).to_numpy())
    center = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - center) ** 2, axis=0, weights=w)).clip(1e-8)
    z = (x - center) / scale
    intercept = float(np.average(y, weights=w))
    coef = np.linalg.solve(
        (z.T * w) @ z + cfg["ridge"] * np.eye(z.shape[1]), (z.T * w) @ (y - intercept)
    )
    smear = np.average(np.exp(y - intercept - z @ coef), weights=w)
    return dict(
        center=center.tolist(),
        scale=scale.tolist(),
        coef=coef.tolist(),
        intercept=float(intercept + np.log(smear)),
    )


def har_predict(model, rows):
    z = (np.stack(rows.har) - model["center"]) / model["scale"]
    return rows.h.to_numpy() * np.exp(z @ model["coef"] + model["intercept"])


def _inputs(rows, transform):
    x = np.column_stack([np.stack(rows.har), np.stack(rows.extra)])
    if "basis" in transform:
        pc = (np.stack(rows.curve) - transform["mean"]) @ np.array(transform["basis"]).T
        x = np.column_stack([x, pc])
    return x


def resolve_device(requested, available):
    if requested not in {"auto", "cuda", "cpu"}:
        raise ValueError("设备应为 auto、cpu 或 cuda")
    if requested == "cuda" and not available:
        raise RuntimeError("要求 CUDA，但当前无 GPU，未开始训练")
    return "cuda" if available and requested != "cpu" else "cpu"


def runtime_device(requested):
    """检查真实运算支持，避免驱动可见但 GPU 架构与 torch 不兼容。"""
    import torch

    device = resolve_device(requested, torch.cuda.is_available())
    if device == "cuda":
        try:
            probe = torch.ones((2, 2), device=device)
            (probe @ probe).sum().item()
        except (RuntimeError, AssertionError) as exc:
            if requested == "cuda":
                raise RuntimeError("CUDA 运算自检失败") from exc
            import warnings

            warnings.warn("CUDA 运算自检失败，切换 CPU", RuntimeWarning, stacklevel=2)
            return "cpu"
    return device


class Progress:
    """一项任务一个目录。只接受本任务同阶段断点，保存后再原子替换。"""

    def __init__(self, path, key, source=None):
        self.path = path
        self.key = key
        self.source = source

    def save(self, stage, state):
        import torch

        self.path.mkdir(parents=True, exist_ok=True)
        target = self.path / f"{stage}.pt"
        tmp = target.with_suffix(".partial")
        torch.save({"key": self.key, "stage": stage, "state": state}, tmp)
        tmp.replace(target)

    def load(self, stage):
        import torch

        path = self.path / f"{stage}.pt"
        if not path.exists() and self.source is not None:
            path = self.source / path.name
        if not path.exists():
            return None
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["key"] != self.key or saved["stage"] != stage:
            raise ValueError("断点任务不符")
        return saved["state"]


def _train_net(rows, valid, variant, cfg, epochs, progress=None):
    require_training(cfg)
    import torch
    from torch import nn

    device = runtime_device(cfg["device"])
    torch.manual_seed(cfg["seed"])
    transform = {}
    if variant == "M2":
        curves = np.stack(rows.curve)
        mean = curves.mean(axis=0)
        _, _, basis = np.linalg.svd(curves - mean, full_matrices=False)
        transform.update(mean=mean.tolist(), basis=basis[: cfg["components"]].tolist())
    x = _inputs(rows, transform)
    transform.update(center=x.mean(0).tolist(), scale=x.std(0).clip(1e-8).tolist())

    def tensors(group):
        arr = (_inputs(group, transform) - transform["center"]) / transform["scale"]
        return [
            torch.as_tensor(a, dtype=torch.float32, device=device)
            for a in (
                arr,
                np.log(group.variance.to_numpy() / group.offset.to_numpy()),
                weights(group),
            )
        ]

    a, b = cfg["widths"]
    net = nn.Sequential(
        nn.Linear(x.shape[1], a), nn.SiLU(), nn.Linear(a, b), nn.SiLU(), nn.Linear(b, 1)
    )
    net.to(device)
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["learning_rate"])

    def loss(inputs, target, w):
        u = target - net(inputs).flatten()
        return (w * (torch.expm1(u) - u)).sum() / w.sum()

    train = tensors(rows)
    val = tensors(valid) if valid is not None else None
    best, chosen = float("inf"), epochs
    stage = "select" if val is not None else "refit"
    saved = progress.load(stage) if progress else None
    start = 1
    if saved is not None:
        if saved["epochs"] != epochs or not 1 <= saved["epoch"] <= epochs:
            raise ValueError("轮次与断点不符")
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        best, chosen, start = saved["best"], saved["chosen"], saved["epoch"] + 1
        torch.set_rng_state(saved["rng"])
        if device == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"])
    for epoch in range(start, epochs + 1):
        for i in range(0, len(rows), cfg["batch"]):
            opt.zero_grad()
            objective = loss(*(v[i : i + cfg["batch"]] for v in train))
            if not torch.isfinite(objective):
                raise ValueError("损失非有限")
            objective.backward()
            opt.step()
        if val is not None:
            with torch.no_grad():
                score = float(loss(*val))
                if not np.isfinite(score):
                    raise ValueError("验证损失非有限")
                if score < best:
                    best, chosen = score, epoch
        if progress:
            progress.save(
                stage,
                dict(
                    epoch=epoch,
                    epochs=epochs,
                    model=net.state_dict(),
                    optimizer=opt.state_dict(),
                    best=best,
                    chosen=chosen,
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
                ),
            )
    layers = [
        (m.weight.detach().cpu().tolist(), m.bias.detach().cpu().tolist())
        for m in net
        if isinstance(m, nn.Linear)
    ]
    return dict(transform=transform, layers=layers, device=device), chosen


def _offsets(rows, cfg):
    blocks = [
        block.assign(offset=har_predict(_har(past, cfg), block))
        for past, block in inner_blocks(rows, cfg)
    ]
    if not blocks:
        raise ValueError("内层前推无样本，需更多预热周")
    return pd.concat(blocks).sort_values("cutoff")


def fit(rows, cutoff, cfg, variant, progress=None):
    require_training(cfg)
    if variant not in ("B1", "M1", "M2"):
        raise ValueError(variant)
    train, val = split(rows, cutoff, cfg)
    full = before(rows, cutoff, cfg)
    model = dict(variant=variant, har=_har(full, cfg), train_end=str(full.target_end.max().date()))
    if variant != "B1":
        val = val.assign(offset=har_predict(_har(train, cfg), val))
        _, epochs = _train_net(_offsets(train, cfg), val, variant, cfg, cfg["epochs"], progress)
        model["net"], model["epochs"] = _train_net(
            _offsets(full, cfg), None, variant, cfg, epochs, progress
        )
    return model


def predict_variance(model, rows):
    baseline = har_predict(model["har"], rows)
    if model["variant"] == "B1":
        return baseline
    tr = model["net"]["transform"]
    x = (_inputs(rows, tr) - tr["center"]) / tr["scale"]
    layers = model["net"]["layers"]
    for i, (weight, bias) in enumerate(layers):
        x = x @ np.array(weight).T + bias
        if i < len(layers) - 1:
            x = x / (1 + np.exp(np.clip(-x, -700, 700)))
    return baseline * np.exp(x.ravel())
