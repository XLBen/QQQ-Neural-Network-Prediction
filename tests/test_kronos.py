import hashlib
import io
import json
import zipfile

import numpy as np
import pytest
import torch

from qqqnn.candles import data, decode, job, kronos, service, tune

SMALL = dict(
    tokenizer=dict(d_in=6, d_model=16, n_heads=2, ff_dim=16, n_enc_layers=2, n_dec_layers=2, ffn_dropout_p=0.0, attn_dropout_p=0.0,
                   resid_dropout_p=0.0, s1_bits=3, s2_bits=3, beta=0.05, gamma0=1.0, gamma=1.1, zeta=0.05, group_size=3),
    predictor=dict(s1_bits=3, s2_bits=3, n_layers=2, d_model=16, n_heads=2, ff_dim=16, ffn_dropout_p=0.0, attn_dropout_p=0.0,
                   resid_dropout_p=0.0, token_dropout_p=0.0, learn_te=True),
)


def nets(seed=0):
    torch.manual_seed(seed)
    return kronos.Tokenizer(SMALL["tokenizer"]).eval(), kronos.Kronos(SMALL["predictor"]).eval()


def fake(days=40, assets=2):
    """26 根一天的随机行情，无缺口。"""
    n = days * 26
    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, (assets, n)), 1))
    o = close * np.exp(rng.normal(0, 0.001, close.shape))
    top, low = np.maximum(o, close) * 1.001, np.minimum(o, close) * 0.999
    day = np.repeat(np.arange(days), 26)
    date = np.datetime64("2020-01-01", "D").astype(int) + np.arange(days)
    time = date[day] * 86400 + 9.5 * 3600 + np.tile(np.arange(26), days) * 900
    return dict(values=np.stack([o, top, low, close, rng.uniform(1e5, 1e6, close.shape)], 1), day=day, date=date, time=time.astype("int64"))


OPTIONS = dict(samples=6, seed=3, temperature=1.0, top_p=0.9, clip=5.0, max_context=512)


def test_cached_rollout_matches_full_forward():
    """缓存生成与每步重算整段的结果一致：用贪心抽样比较编码。"""
    tokenizer, net = nets()
    windows = kronos.Windows(fake(), 60, 26, 5.0)
    bars, stamp = windows.anchor(260, 26)
    made = kronos.rollout(tokenizer, net, bars, stamp, 2, 1, OPTIONS | dict(top_p=1e-9), True)
    x, mean, std = kronos.normalize(bars, 60, 5.0)
    a, b = tokenizer.encode(x[None])
    with torch.no_grad():
        for _ in range(26):
            h = net.hidden(a, b, stamp[None, : a.shape[1]])
            s1 = net.head["proj_s1"](h[:, -1]).argmax(-1, keepdim=True)
            sibling = net.embedding.emb_s1(torch.cat([a[:, 1:], s1], 1))
            s2 = net.head["proj_s2"](net.dep_layer(h, sibling)[:, -1]).argmax(-1, keepdim=True)
            a, b = torch.cat([a, s1], 1), torch.cat([b, s2], 1)
        out = (tokenizer.decode(a, b)[0, 60:] * std + mean).numpy()
    np.testing.assert_allclose(made[0, 3], out[:, 3], rtol=1e-6)
    np.testing.assert_allclose(made[0, 0], made[1, 0])


def test_rollout_ignores_the_future_and_is_repeatable():
    tokenizer, net = nets()
    raw = fake()
    first = kronos.rollout(tokenizer, net, *kronos.Windows(raw, 60, 26, 5.0).anchor(260, 26), 6, 3, OPTIONS, True)
    raw["values"][:, :, 260:] *= 7
    again = kronos.rollout(tokenizer, net, *kronos.Windows(raw, 60, 26, 5.0).anchor(260, 26), 6, 3, OPTIONS, True)
    np.testing.assert_array_equal(first, again)
    assert (first[:, 1] >= first[:, :4].max(1)).all() and (first[:, 2] <= first[:, :4].min(1)).all() and len({tuple(x) for x in first[:, 3]}) > 1
    with pytest.raises(ValueError, match="上下文"):
        kronos.rollout(tokenizer, net, *kronos.Windows(raw, 60, 26, 5.0).anchor(260, 26), 2, 3, OPTIONS | dict(max_context=80), True)


def test_training_windows_stop_at_the_cutoff_and_use_past_statistics():
    raw = fake()
    end = int(raw["date"][25])
    windows = kronos.Windows(raw, 60, 26, 5.0)
    pairs = windows.pairs(end)
    assert raw["date"][raw["day"][pairs[:, 1] + 25]].max() == end
    border = int(raw["date"][15])
    inner, valid = windows.pairs(border), windows.pairs(end, first=border)
    assert (inner[:, 1] + 26).max() <= valid[:, 1].min()  # 选轮数时训练目标不越过验证段起点
    x, stamp = windows.batch(pairs[:3])
    np.testing.assert_allclose(x[:, :60].mean(1), 0, atol=1e-5)
    assert stamp[0, 0].tolist()[:2] == [0, 14]
    raw["values"][:, :, 26 * 26 :] = np.nan
    np.testing.assert_array_equal(kronos.Windows(raw, 60, 26, 5.0).pairs(end), pairs)


def test_tokenizer_survives_half_precision_training():
    """公开编码器的中间值超过半精度上限，自动半精度下仍须得到与单精度相同的结果。"""
    tokenizer, _ = nets()
    with torch.no_grad():
        tokenizer.quant_embed.weight.mul_(1e7)
    x = kronos.Windows(fake(), 60, 26, 5.0).batch(np.array([[0, 260], [1, 500]]))[0]
    plain, codes = tokenizer.loss(x)[0], tokenizer.encode(x)
    with torch.autocast("cpu", torch.float16):
        half, again = tokenizer.loss(x)[0], tokenizer.encode(x)
    assert torch.isfinite(half) and half == plain and all(torch.equal(a, b) for a, b in zip(codes, again, strict=True))


def test_fit_exports_and_restores_weights():
    windows = kronos.Windows(fake(60), 60, 26, 5.0)
    stage = dict(learning_rate=1e-3, betas=[0.9, 0.99], weight_decay=0.1, warmup=0.1, clip_norm=2.0, batch=8, max_epochs=2)
    c = dict(validation_weeks=2, seed=1, tokenizer=stage, predictor=stage)
    tokenizer, net, info = kronos.fit(nets, windows, int(windows.date[-1]), c, lambda row: None)
    assert len(info["select"]["predictor"]) == 2 and 1 <= info["epochs"][0] <= 2
    arrays = kronos.export(tokenizer, net)
    back = kronos.restore(arrays, SMALL)
    for old, new in zip((tokenizer, net), back, strict=True):
        for k, v in old.state_dict().items():
            np.testing.assert_allclose(v, new.state_dict()[k], atol=2e-3)
    arrays.pop("predictor/norm.weight")
    with pytest.raises(ValueError, match="权重名称"):
        kronos.restore(arrays, SMALL)


def test_import_rejects_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "folder", lambda: tmp_path / "candles")
    weeks = job.anchors("2019-01-01", "2019-01-18")
    detail = dict(code_hash="x", config={}, shapes=SMALL, tasks=dict(development=dict(train_end="2018-12-28", anchors=weeks, kinds=["zero", "tuned"])))
    detail["job_sha256"] = tune.digest(detail)
    root = tmp_path / "candles" / "kaggle" / detail["job_sha256"][:16]
    root.mkdir(parents=True)
    (root / "job.json").write_text(json.dumps(detail), encoding="utf8")
    buffer = io.BytesIO()
    np.savez(buffer, **kronos.export(*nets()))
    flat = np.full((3, 5, 4), 10.0)
    made = [w | dict(candles=decode.choose(flat)) for w in weeks]
    result = dict(task="development", train_end="2018-12-28", job_sha256=detail["job_sha256"], info={}, seconds=1.0,
                  weeks=dict(zero=made, tuned=made), weights_sha256=hashlib.sha256(buffer.getvalue()).hexdigest())

    def bundle(name, content, weights):
        with zipfile.ZipFile(tmp_path / name, "w") as z:
            z.writestr("kronos-development.json", json.dumps(content))
            z.writestr("kronos-development.npz", weights)
        return tmp_path / name

    with pytest.raises(ValueError, match="权重校验码"):
        tune.restore(bundle("a.zip", result, buffer.getvalue()[:-1] + b"x"))
    with pytest.raises(ValueError, match="预测周"):
        tune.restore(bundle("b.zip", result | dict(weeks=dict(zero=made, tuned=made[:-1])), buffer.getvalue()))
    good = bundle("c.zip", result, buffer.getvalue())
    assert tune.restore(good) == ["development"]
    with pytest.raises(FileExistsError):
        tune.restore(good)


def test_plan_stays_before_the_holdout():
    c = tune.options()
    todo = tune.plan(c, "2026-12-11")
    assert len(todo["development"]["anchors"]) == 261 and todo["development"]["anchors"][-1]["target_end"] < "2024-01-01"
    assert all(a["cutoff"] >= c["development"]["train_end"] for a in todo["development"]["anchors"])
    assert [a["cutoff"] for a in todo["production"]["anchors"]] == ["2026-12-04", "2026-12-11"]
    assert c["past_bars"] + c["steps"] <= c["decode"]["max_context"] and c["past_bars"] == data.settings()["kronos"]["context_bars"]
    c["development"]["last_test"] = "2024-06-30"
    with pytest.raises(PermissionError):
        tune.plan(c, "2026-12-11")


def test_paired_gain_is_positive_when_tuned_is_better():
    row = dict(range=0.4, volume=0.4, close=0.02, color=0.5)
    zero = [row | dict(range=0.5 + 0.001 * (i % 3)) for i in range(40)]
    out = tune.paired([row] * 40, zero, 8)
    assert out["振幅"]["passed"] and out["振幅"]["better_weeks"] == 40 and not out["成交量"]["passed"]
    assert service.NAMES["kronos_tuned"]
