"""预测 K 线与实际 K 线叠加图。实际为实心绿涨红跌，预测为蓝色：涨空心、跌半透明实心。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

LIGHT = dict(surface="white", ink="#273d4e", muted="#66727d", grid="#e6ebef", rule="#c3ccd4",
             blue="#257de0", tint="37,125,224", green="#008a17", red="#e34948", volume="#5b6873", hollow="255,255,255")
DARK = dict(surface="#0e1117", ink="#e8ecef", muted="#9aa5ae", grid="#232a33", rule="#3a444f",
            blue="#338ced", tint="51,140,237", green="#0bb59b", red="#d93a3a", volume="#a9b4bd", hollow="14,17,23")
WEEKDAY = "一二三四五六日"


def table(record: dict, actual: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """逐根对照表：预测与实际的开高低收量。时间为 K 线起点。"""
    frame = pd.DataFrame({f"预测{n}": record["candles"][k] for k, n in _NAMES.items()}, index=pd.DatetimeIndex(record["times"]))
    for k, n in _NAMES.items():
        frame[f"实际{n}"] = actual[k]
    frame.index.name = "开始时间（美东）"
    return frame


_NAMES = dict(Open="开", High="高", Low="低", Close="收", Volume="量")


def _bodies(fig, x, d, width, row, *, name, group, up, down):
    """涨跌分两组画实体，影线单独连线。空值处自动断开。"""
    o, h, lo, c = (d[k].to_numpy(float) for k in ("开", "高", "低", "收"))
    seen = np.isfinite(c)
    for label, pick, style in (("涨", c >= o, up), ("跌", c < o, down)):
        pick = pick & seen
        wick_x = np.repeat(x[pick], 5).astype(float)
        top, bottom = np.maximum(o, c)[pick], np.minimum(o, c)[pick]
        wick_y = np.stack([h[pick], top, np.full(pick.sum(), np.nan), bottom, lo[pick]], 1)
        gap = np.full((pick.sum(), 1), np.nan)
        fig.add_scatter(
            x=np.append(wick_x.reshape(-1, 5), x[pick][:, None], 1).ravel(),
            y=np.append(wick_y, gap, 1).ravel(),
            mode="lines", line=dict(color=style["line"], width=1), hoverinfo="skip",
            legendgroup=group + label, showlegend=False, row=row, col=1,
        )
        # 十字星也要看得见：实体至少画出极薄的一条。
        size = np.maximum(top - bottom, 1e-4 * bottom)
        fig.add_bar(
            x=x[pick], y=size, base=bottom, width=width, name=f"{name} · {label}",
            marker=dict(color=style["fill"], line=dict(color=style["line"], width=1)),
            hoverinfo="skip", legendgroup=group + label, row=row, col=1,
        )


def chart(frame: pd.DataFrame, record: dict, *, split: bool = False, band: bool = False, day: str | None = None, dark: bool = False) -> go.Figure:
    """split=True 时预测与实际上下分开、共用同一纵轴范围；否则叠加。"""
    tone = DARK if dark else LIGHT
    blue = tone["blue"]
    keep = np.ones(len(frame), bool) if day is None else frame.index.strftime("%Y-%m-%d") == day
    part = frame[keep]
    x = np.arange(len(part))
    rows = 3 if split else 2
    heights = [0.4, 0.4, 0.2] if split else [0.78, 0.22]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=heights)
    guess = part[[f"预测{n}" for n in _NAMES.values()]].rename(columns=lambda c: c[2:])
    real = part[[f"实际{n}" for n in _NAMES.values()]].rename(columns=lambda c: c[2:])
    if band and "band80" in record["candles"]:
        low, high = np.asarray(record["candles"]["band80"])[:, keep]
        fig.add_scatter(x=x, y=low, mode="lines", line_width=0, showlegend=False, hoverinfo="skip", row=1, col=1)
        fig.add_scatter(
            x=x, y=high, mode="lines", line_width=0, fill="tonexty", fillcolor="rgba(120,135,150,0.14)",
            name="80% 走势范围", hoverinfo="skip", row=1, col=1,
        )
    _bodies(fig, x, guess, 0.86, 1, name="预测", group="p",
            up=dict(line=blue, fill=f"rgba({tone['hollow']},0.55)"), down=dict(line=blue, fill=f"rgba({tone['tint']},0.38)"))
    _bodies(fig, x, real, 0.5, 2 if split else 1, name="实际", group="a",
            up=dict(line=tone["green"], fill=tone["green"]), down=dict(line=tone["red"], fill=tone["red"]))
    fig.add_bar(x=x, y=guess["量"] / 1e6, width=0.86, marker=dict(color=f"rgba({tone['tint']},0.22)", line=dict(color=blue, width=1)),
                hoverinfo="skip", showlegend=False, row=rows, col=1)
    fig.add_bar(x=x, y=real["量"] / 1e6, width=0.5, marker_color=tone["volume"], hoverinfo="skip", showlegend=False, row=rows, col=1)

    def line(kind, r):
        if not np.isfinite(r["收"]):
            return f"{kind}　尚无"
        move = (r["收"] / r["开"] - 1) * 100
        return f"{kind}　开 {r['开']:.2f}　高 {r['高']:.2f}　低 {r['低']:.2f}　收 {r['收']:.2f}（{move:+.2f}%）　量 {r['量'] / 1e6:.2f}M"

    text = [f"<b>{t:%m/%d %H:%M}</b><br>{line('预测', g)}<br>{line('实际', a)}"
            for t, (_, g), (_, a) in zip(part.index, guess.iterrows(), real.iterrows(), strict=True)]
    for row in range(1, rows):
        middle = guess["收"] if row == 1 or not split else real["收"]
        fig.add_scatter(x=x, y=middle, mode="markers", marker=dict(size=14, opacity=0), text=text,
                        hovertemplate="%{text}<extra></extra>", showlegend=False, row=row, col=1)
    starts = np.flatnonzero(~part.index.normalize().duplicated())
    if day is None:
        ticks = starts
        labels = [f"{t:%m/%d} 周{WEEKDAY[t.day_of_week]}" for t in part.index[starts]]
        for s in starts[1:]:
            fig.add_vline(x=s - 0.5, line_width=1, line_color=tone["rule"])
    else:
        ticks = x[::2]
        labels = part.index[::2].strftime("%H:%M")
    for row in range(1, rows):
        fig.add_hline(y=record["spot"], line=dict(color=tone["muted"], width=1, dash="dot"), row=row, col=1)
    fig.update_xaxes(range=[-0.8, len(part) - 0.2], tickvals=ticks, ticktext=list(labels), showgrid=False, zeroline=False, tickfont_color=tone["muted"])
    if split:
        prices = part[[c for c in part if c[2:] in ("高", "低")]].to_numpy(float)
        pad = 0.04 * (np.nanmax(prices) - np.nanmin(prices))
        fig.update_yaxes(range=[np.nanmin(prices) - pad, np.nanmax(prices) + pad], row=1, col=1)
        fig.update_yaxes(range=[np.nanmin(prices) - pad, np.nanmax(prices) + pad], row=2, col=1)
        fig.update_yaxes(title_text="预测", row=1, col=1)
        fig.update_yaxes(title_text="实际", row=2, col=1)
    fig.update_yaxes(gridcolor=tone["grid"], zeroline=False, tickfont_color=tone["muted"], tickprefix="$")
    fig.update_yaxes(title_text="成交量（百万股）", tickprefix="", nticks=4, row=rows, col=1)
    fig.update_layout(
        barmode="overlay", height=720 if split else 600, hovermode="closest", plot_bgcolor=tone["surface"], paper_bgcolor=tone["surface"],
        font_color=tone["ink"], legend=dict(orientation="h", y=1.06, itemsizing="constant"), margin=dict(t=48, b=32, l=70, r=14),
        hoverlabel=dict(bgcolor=tone["surface"], font_color=tone["ink"]), dragmode="pan",
    )
    return fig
