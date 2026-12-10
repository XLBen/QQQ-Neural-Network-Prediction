"""训练回放视频：把逐周训练实验的网络快照与逐周追踪表渲染成 MP4。

每一帧：
- 网络全图：所有输入特征 → 隐藏层 → 3 个输出；连线蓝正红负，粗细/透明度 = |权重|；
  节点大小 = 输入闸门 g 或隐藏层系数 |γ|；节点颜色 = 这一周输入的激活值；被剪掉的神经元变灰
- 逐周股价追踪：最近若干周的实际周收盘价、每周的 80% 区间与主情景目标价，命中绿 / 未命中红
- 信息条：日期、累计命中率与「永远猜涨」对比、区间覆盖率、活跃神经元数、闸门最大的特征

用 matplotlib 在内存里画，原始像素通过管道交给 ffmpeg 编码（H.264 / yuv420p）。
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

FONT_FILES = ["/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/PingFang.ttc",
              "/System/Library/Fonts/STHeiti Medium.ttc"]
BG, FG, MUTED = "#0E1117", "#E6E6E6", "#8A8F98"
POS, NEG, UP, DOWN, BAND, PRICE = "#4C9BE8", "#E8574C", "#2CA02C", "#D62728", "#4C78A8", "#F0A202"

SHORT = {
    "own_ret_1w": "近1周涨跌", "own_ret_4w": "近4周涨跌", "own_ret_12w": "近12周涨跌", "own_dist_ma50": "偏离50日线",
    "own_rv_4w": "近4周波动", "vix_log": "VIX", "vix_term": "VIX期限结构", "vrp": "波动风险溢价",
    "skew_z": "SKEW尾部", "move_log": "MOVE债市波动", "smh_vs_qqq_4w": "半导体强弱", "rsp_vs_spy_12w": "等权vs市值",
    "iwm_vs_spy_4w": "小盘vs大盘", "xly_vs_xlp_4w": "可选vs必选", "kre_vs_spy_4w": "地区银行",
    "itb_vs_spy_4w": "住宅建筑", "djt_vs_spy_4w": "道指运输", "dju_vs_spy_4w": "道指公用",
    "hyg_vs_ief_4w": "信用利差", "dxy_ret_4w": "美元指数", "usdjpy_ret_4w": "美元日元", "copper_gold_4w": "铜金比",
    "us10y_chg_4w": "10年美债", "curve_2s10s": "2s10s利差", "claims_trend": "初请失业金", "nfci": "金融条件",
    "nfci_chg_4w": "金融条件变化", "epu_z": "政策不确定性", "fomc_next_week": "下周FOMC", "cpi_next_week": "下周CPI",
    "own_volume_ratio_1w": "量比", "own_volume_z_52w": "异常成交量", "own_updown_volume_4w": "涨跌量比",
    "own_obv_chg_4w": "OBV能量潮", "own_pv_corr_4w": "量价相关", "own_amihud_4w": "流动性",
    "own_rv_parkinson_4w": "高低价波动", "own_rv_gk_4w": "GK波动", "vvix_log": "VVIX", "vix9d_term": "VIX9D期限",
    "opex_next_week": "下周期权到期", "month_end_next_week": "下周月末", "short_week_next": "下周缩短",
}
OUTPUTS = ["上涨概率", "大跌概率", "波动率"]


@dataclass(frozen=True)
class Layout:
    name: str
    size: tuple[int, int]                        # 像素 (宽, 高)
    net: tuple[float, float, float, float]       # 各区域在画布中的 [左, 下, 宽, 高]
    price: tuple[float, float, float, float]
    gates: tuple[float, float, float, float]
    stats: tuple[float, float]                   # 信息条左上角
    title_y: float
    date_dy: float
    font: float                                  # 基础字号
    net_xmax: float = 1.12                       # 网络图右侧留给输出标签的空间
    timeline: tuple[float, float, float, float] = (0.3, 0.866, 0.4, 0.012)  # 全部数据进度条


LAYOUTS = {
    "16x9": Layout("16x9", (1920, 1080), net=(0.02, 0.03, 0.56, 0.80), price=(0.62, 0.46, 0.36, 0.37),
                   gates=(0.73, 0.03, 0.24, 0.17), stats=(0.62, 0.395), title_y=0.955, date_dy=0.045, font=11,
                   net_xmax=1.3, timeline=(0.30, 0.858, 0.40, 0.013)),
    "9x16": Layout("9x16", (1080, 1920), net=(0.03, 0.43, 0.94, 0.46), price=(0.10, 0.215, 0.86, 0.17),
                   gates=(0.36, 0.015, 0.56, 0.075), stats=(0.10, 0.175), title_y=0.965, date_dy=0.025,
                   font=12, net_xmax=1.42, timeline=(0.17, 0.913, 0.66, 0.008)),
}


def ffmpeg_path() -> str:
    exe = shutil.which("ffmpeg") or ("/opt/homebrew/bin/ffmpeg" if Path("/opt/homebrew/bin/ffmpeg").exists() else None)
    if exe is None:
        raise RuntimeError("找不到 ffmpeg：请先安装（macOS：brew install ffmpeg）")
    return exe


def _font() -> str:
    for f in FONT_FILES:
        if Path(f).exists():
            font_manager.fontManager.addfont(f)
            return font_manager.FontProperties(fname=f).get_name()
    return "sans-serif"


def load_replay(run_dir: Path) -> tuple[dict, pd.DataFrame, dict]:
    z = np.load(run_dir / "snapshots.npz", allow_pickle=False)
    snaps = {k: z[k] for k in z.files}
    track = pd.read_parquet(run_dir / "weekly_track.parquet")
    f = run_dir / "experiment.json"
    meta = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    return snaps, track, meta


class Renderer:
    """持有一张 matplotlib 画布，逐帧更新各个图元（比每帧重建快一个数量级）。"""

    def __init__(self, snaps: dict, track: pd.DataFrame, layout: Layout, title: str, window: int = 40,
                 meta: dict | None = None):
        self.s, self.t, self.L, self.window = snaps, track, layout, window
        meta = meta or {}
        # 全部数据的时间轴：数据起点 → 最后一周揭晓；底模用到 base_end 之前的数据
        self.d0 = pd.Timestamp(meta.get("data_start", track.index[0]))
        self.d1 = pd.Timestamp(track["next_anchor"].iloc[-1]) if "next_anchor" in track else pd.Timestamp(
            track.index[-1])
        self.base_end = pd.Timestamp(meta.get("base_end", track.index[0]))
        plt.rcParams.update({"font.family": _font(), "axes.unicode_minus": False})
        w, h = layout.size
        self.fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=BG)
        self.n_layers = sum(1 for k in snaps if k.startswith("W") and k[1:].isdigit())
        self.sizes = [snaps["W0"].shape[2]] + [snaps[f"W{k}"].shape[1] for k in range(self.n_layers)]
        self.features = [SHORT.get(f, f) for f in snaps["features"]]
        self.fig.text(0.5, layout.title_y, title, ha="center", va="center", color=FG,
                      fontsize=layout.font * 1.9, weight="bold")
        self.date_text = self.fig.text(0.5, layout.title_y - layout.date_dy, "",
                                       ha="center", va="center", color=PRICE, fontsize=layout.font * 1.6)
        self._build_net()
        self._build_price()
        self._build_gates()
        self._build_timeline()

    # —— 网络图 ——
    def _build_net(self) -> None:
        L = self.L
        ax = self.ax_net = self.fig.add_axes(L.net)
        ax.set_facecolor(BG)
        ax.set_xlim(-0.32, L.net_xmax)
        ax.set_ylim(-0.03, 1.03)
        ax.axis("off")
        xs = np.linspace(0, 1, len(self.sizes))
        self.pos = []
        for x, n in zip(xs, self.sizes, strict=True):
            ys = np.linspace(0.98, 0.02, n) if n > 1 else np.array([0.5])
            if n < self.sizes[0]:  # 小的层垂直居中、间距适中
                span = min(0.96, 0.96 * n / self.sizes[0] * 1.6)
                ys = 0.5 + np.linspace(span / 2, -span / 2, n)
            self.pos.append(np.column_stack([np.full(n, x), ys]))
        self.edges = []
        for k in range(self.n_layers):
            a, b = self.pos[k], self.pos[k + 1]
            segs = np.array([[a[i], b[j]] for j in range(len(b)) for i in range(len(a))])
            lc = LineCollection(segs, linewidths=0.3, zorder=1)
            ax.add_collection(lc)
            self.edges.append(lc)
        # 节点直径不超过输入层间距的 85%（像素 → 点：72/100），最大放大倍数 1.85
        spacing_px = 0.96 * L.net[3] * L.size[1] / max(self.sizes[0], 1)
        self.node_base = (0.85 * spacing_px * 0.72) ** 2 / 1.85
        self.nodes = [ax.scatter(p[:, 0], p[:, 1], s=self.node_base, zorder=3, edgecolors=FG, linewidths=0.4)
                      for p in self.pos]
        fs = L.font * (0.78 if self.sizes[0] <= 32 else 0.62)
        for (x, y), name in zip(self.pos[0], self.features, strict=True):
            ax.text(x - 0.03, y, name, ha="right", va="center", color=MUTED, fontsize=fs)
        self.out_text = [ax.text(self.pos[-1][j, 0] + 0.07, self.pos[-1][j, 1], "", ha="left", va="center",
                                 color=FG, fontsize=L.font * 1.05) for j in range(self.sizes[-1])]
        names = ["输入特征"] + [f"隐藏层 {k + 1}" for k in range(self.n_layers - 1)] + ["输出"]
        self.layer_text = [ax.text(x, 1.025, n, ha="center", va="bottom", color=MUTED, fontsize=L.font)
                           for x, n in zip(xs, names, strict=True)]

    def _weights(self, i: int, frac: float) -> list[np.ndarray]:
        j = min(i + 1, len(self.t) - 1)
        return [(1 - frac) * self.s[f"W{k}"][i] + frac * self.s[f"W{k}"][j] for k in range(self.n_layers)]

    def _update_net(self, i: int, frac: float) -> list[int]:
        Ws = self._weights(i, frac)
        masks = [np.ones(self.sizes[0])] + [self.s[f"mask{k}"][i] for k in range(self.n_layers - 1)] + \
                [np.ones(self.sizes[-1])]
        for k, (lc, W) in enumerate(zip(self.edges, Ws, strict=True)):
            m = np.abs(W) / (np.abs(W).max() + 1e-9)
            alive = np.outer(masks[k + 1], masks[k])  # [出, 入]
            m = (m * alive).ravel()
            rgba = np.zeros((m.size, 4))
            pos = (W.ravel() >= 0)
            rgba[pos, :3] = matplotlib.colors.to_rgb(POS)
            rgba[~pos, :3] = matplotlib.colors.to_rgb(NEG)
            rgba[:, 3] = np.clip(0.04 + 0.9 * m**1.5, 0, 1) * (alive.ravel() > 0)
            lc.set_color(rgba)
            lc.set_linewidth(0.2 + 2.2 * m**1.5)
        # 节点：大小 = 闸门 / |γ|，颜色 = 激活
        scale = [self.s["gate"][i] if "gate" in self.s else np.ones(self.sizes[0])]
        for k in range(self.n_layers - 1):
            g = np.abs(self.s[f"gamma{k}"][i]) if f"gamma{k}" in self.s else np.ones(self.sizes[k + 1])
            scale.append(g / (g.max() + 1e-9))
        scale.append(np.ones(self.sizes[-1]))
        cmap = plt.get_cmap("coolwarm")
        for k, sc in enumerate(self.nodes):
            act = self.s[f"act{k}"][i] if f"act{k}" in self.s else np.zeros(self.sizes[k])
            a = act / (np.abs(act).max() + 1e-9)
            col = cmap(0.5 + 0.5 * a)
            col[masks[k] == 0] = (0.3, 0.3, 0.3, 1.0)
            big = 3.0 if k == len(self.nodes) - 1 else 1.0
            sc.set_sizes(self.node_base * big * (0.25 + 1.6 * np.asarray(scale[k])) * np.where(masks[k] > 0, 1, 0.3))
            sc.set_facecolor(col)
        r = self.t.iloc[i]
        vals = [f"{r['p_up']:.0%}", f"{r['p_crash']:.0%}", f"{r['vol']:.1%}"]
        for j, txt in enumerate(self.out_text):
            txt.set_text(f"{OUTPUTS[j]}  {vals[j]}" if j < len(vals) else "")
        return [int(masks[k].sum()) for k in range(1, self.n_layers)]

    # —— 逐周股价追踪 ——
    def _build_price(self) -> None:
        L = self.L
        ax = self.ax_price = self.fig.add_axes(L.price)
        ax.set_facecolor(BG)
        for sp in ax.spines.values():
            sp.set_color("#333842")
        ax.tick_params(colors=MUTED, labelsize=L.font * 0.8)
        ax.set_title("逐周追踪：预测区间 vs 实际收盘", color=FG, fontsize=L.font * 1.15, loc="left")
        self.price_line, = ax.plot([], [], color=PRICE, lw=1.8, zorder=3)
        self.band_coll = LineCollection([], linewidths=6, colors=[(0.3, 0.47, 0.66, 0.35)], zorder=1)
        ax.add_collection(self.band_coll)
        self.tgt = ax.scatter([], [], s=18, color=FG, zorder=4, marker="_", linewidths=1.5)
        self.act = ax.scatter([], [], s=22, zorder=5)
        self.stats_text = self.fig.text(L.stats[0], L.stats[1], "",
                                        color=FG, fontsize=L.font * 1.15, va="top", linespacing=1.6)

    def _update_price(self, i: int, reveal: bool) -> None:
        t = self.t
        lo = max(0, i - self.window + 1)
        win = t.iloc[lo:i + 1]
        x = np.arange(lo, i + 1)
        shown = win if reveal else win.iloc[:-1]
        # 实际价格线：各周起点价 S0，再接上已揭晓的最后一周收盘
        px = np.r_[x, (x[-1] + 1) if reveal else x[-1]]
        py = np.r_[win["S0"].to_numpy(), win["actual_close"].iloc[-1] if reveal else win["S0"].iloc[-1]]
        self.price_line.set_data(px, py)
        self.band_coll.set_segments([[(xx + 1, a), (xx + 1, b)] for xx, a, b in
                                     zip(x, win["lo_price"], win["hi_price"], strict=True)])
        self.tgt.set_offsets(np.column_stack([x + 1, win["target_price"]]))
        self.tgt.set_color([UP if m == "up" else DOWN for m in win["main"]])
        if len(shown):
            self.act.set_offsets(np.column_stack([np.arange(lo, lo + len(shown)) + 1, shown["actual_close"]]))
            self.act.set_color([UP if h else DOWN for h in shown["hit"]])
        else:
            self.act.set_offsets(np.empty((0, 2)))
        lo_y = min(win["lo_price"].min(), win["S0"].min())
        hi_y = max(win["hi_price"].max(), win["S0"].max())
        pad = 0.06 * (hi_y - lo_y)
        self.ax_price.set_ylim(lo_y - pad, hi_y + pad)
        self.ax_price.set_xlim(lo - 0.5, lo + self.window + 1.5)
        ticks = x[:: max(1, self.window // 5)]
        self.ax_price.set_xticks(ticks + 1)
        self.ax_price.set_xticklabels([str(pd.Timestamp(t.index[k]).date())[:7] for k in ticks])

    # —— 闸门排行 ——
    def _build_gates(self) -> None:
        L = self.L
        ax = self.ax_gates = self.fig.add_axes(L.gates)
        ax.set_facecolor(BG)
        ax.axis("off")
        self.gate_title = ax.text(-0.35, 1.12, "", transform=ax.transAxes, color=FG, fontsize=L.font * 1.1)
        self.gate_vals = [ax.text(0, k, "", ha="left", va="center", color=FG, fontsize=L.font * 0.9)
                          for k in range(5)]
        self.gate_bars = ax.barh(np.arange(5), np.zeros(5), color=POS, height=0.6)
        self.gate_labels = [ax.text(-0.02, k, "", ha="right", va="center", color=MUTED, fontsize=L.font * 0.95,
                                    transform=matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData))
                            for k in range(5)]
        ax.set_xlim(0, 1.18)
        ax.set_ylim(4.6, -0.6)

    def _update_gates(self, i: int) -> None:
        if "gate" not in self.s:
            g = np.abs(self.s["W0"][i]).sum(0)
            g = g / (g.max() + 1e-9)
            self.gate_title.set_text("输入连接强度 Top 5")
        else:
            g = self.s["gate"][i]
            self.gate_title.set_text("输入闸门 Top 5（训练自动调节）")
        top = np.argsort(-g)[:5]
        for k, (bar, lab) in enumerate(zip(self.gate_bars, self.gate_labels, strict=True)):
            bar.set_width(float(g[top[k]]))
            lab.set_text(self.features[top[k]])
            self.gate_vals[k].set_position((float(g[top[k]]) + 0.02, k))
            self.gate_vals[k].set_text(f"{g[top[k]]:.2f}")

    # —— 全部数据进度条 ——
    def _pos(self, d: pd.Timestamp) -> float:
        return float(np.clip((d - self.d0) / (self.d1 - self.d0), 0, 1)) if self.d1 > self.d0 else 1.0

    def _build_timeline(self) -> None:
        L = self.L
        ax = self.ax_tl = self.fig.add_axes(L.timeline)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        fb = self._pos(self.base_end)
        ax.add_patch(Rectangle((0, 0), 1, 1, color="#2A2F3A", lw=0))
        ax.add_patch(Rectangle((0, 0), fb, 1, color="#35557F", lw=0))
        self.tl_bar = ax.add_patch(Rectangle((fb, 0), 0, 1, color=PRICE, lw=0))
        (self.tl_cur,) = ax.plot([0, 0], [-0.6, 1.6], color=FG, lw=1.6, clip_on=False)
        fs = L.font * 0.95
        ax.text(fb / 2, 0.5, "底模", ha="center", va="center", color=FG, fontsize=fs * 0.85)
        ax.text(-0.012, 0.5, str(self.d0.year), ha="right", va="center", color=MUTED, fontsize=fs)
        ax.text(1.012, 0.5, str(self.d1.year), ha="left", va="center", color=MUTED, fontsize=fs)

    def _update_timeline(self, i: int, frac: float) -> float:
        t = pd.Timestamp(self.t.index[i])
        if i + 1 < len(self.t):
            t = t + (pd.Timestamp(self.t.index[i + 1]) - t) * frac
        x, fb = self._pos(t), self._pos(self.base_end)
        self.tl_bar.set_width(max(x - fb, 0))
        self.tl_cur.set_xdata([x, x])
        return x

    # —— 合成一帧 ——
    def frame(self, i: int, frac: float = 0.0, reveal: bool = True) -> np.ndarray:
        active = self._update_net(i, frac)
        q = self._update_timeline(i, frac)
        self._update_price(i, reveal)
        self._update_gates(i)
        r = self.t.iloc[i]
        self.date_text.set_text(f"第 {i + 1} / {len(self.t)} 周 · 训练截至 {pd.Timestamp(self.t.index[i]).date()}"
                                f" · 已学全部数据 {q:.0%}")
        n = i + 1 if reveal else i
        hit = self.t["hit"].iloc[:n].mean() if n else float("nan")
        base = (self.t["actual_ret"].iloc[:n] > 0).mean() if n else float("nan")
        cover = self.t["in_band"].iloc[:n].mean() if n else float("nan")
        self.stats_text.set_text(
            f"本周主情景：{'偏涨' if r['main'] == 'up' else '偏跌'} {r['main_prob']:.0%}　目标 {r['target_price']:.2f}\n"
            f"累计方向命中 {hit:.1%}（永远猜涨 {base:.1%}）\n"
            f"80% 区间覆盖 {cover:.1%}　活跃神经元 {' / '.join(map(str, active))}")
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())

    def close(self) -> None:
        plt.close(self.fig)


def render(run_dir: Path, out: Path, layout: str = "16x9", frames_per_week: int = 3, fps: int = 30,
           title: str = "神经网络逐周学习 QQQ", progress: Callable[[float, pd.Timestamp], None] | None = None,
           max_weeks: int | None = None) -> Path:
    """渲染一段 MP4。max_weeks 用于测试或预览（只渲染前若干周）。"""
    snaps, track, meta = load_replay(run_dir)
    full_track = track
    if max_weeks:
        track = track.iloc[:max_weeks]
    L = LAYOUTS[layout]
    rnd = Renderer(snaps, track, L, title, meta=meta)
    rnd.d1 = pd.Timestamp(full_track["next_anchor"].iloc[-1])  # 只渲染前几周时，进度条仍以全部数据为分母
    w, h = L.size
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_path(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
           "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        n = len(track)
        first = rnd.frame(0, 0.0, reveal=False)
        for _ in range(fps):  # 开头停 1 秒
            proc.stdin.write(first.tobytes())
        for i in range(n):
            for j in range(frames_per_week):
                img = rnd.frame(i, j / frames_per_week, reveal=(j == frames_per_week - 1))
                proc.stdin.write(img.tobytes())
            if progress and (i % 10 == 0 or i == n - 1):
                progress((i + 1) / n, pd.Timestamp(track.index[i]))
        last = rnd.frame(n - 1, 0.0, reveal=True)
        for _ in range(fps * 3):  # 结尾停 3 秒
            proc.stdin.write(last.tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
        rnd.close()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 编码失败（返回码 {proc.returncode}）")
    return out


def preview(run_dir: Path, out: Path, layout: str = "16x9", week: int = -1) -> Path:
    """渲染单帧 PNG 预览。"""
    snaps, track, meta = load_replay(run_dir)
    rnd = Renderer(snaps, track, LAYOUTS[layout], "神经网络逐周学习 QQQ", meta=meta)
    i = week % len(track)
    img = rnd.frame(i, 0.0, reveal=True)
    rnd.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(out, img)
    return out
