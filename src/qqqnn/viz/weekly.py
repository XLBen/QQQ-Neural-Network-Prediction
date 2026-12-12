"""只读周图。预测按 K 线起点归档，横轴统一标为收盘时刻。"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from qqqnn.data import calendar as cal
from qqqnn.v2.service import read


def window(now: pd.Timestamp) -> tuple[str, pd.DatetimeIndex]:
    monday = cal.week_start(now)
    prior = cal.trading_days_of_week(monday - pd.Timedelta(days=7))
    days = cal.trading_days_of_week(monday)
    grid = pd.DatetimeIndex([t for d in days for t in cal.session_slots(d)])
    return str(prior[-1].date()), grid


def weekly_archive(root: Path, now: pd.Timestamp) -> tuple[dict, pd.DataFrame, str]:
    cutoff, grid = window(now)
    for kind in ("live", "backfill"):
        folder = root / kind / cutoff
        if not (folder / "prediction.json").is_file():
            continue
        p = read(folder / "prediction.json")
        fan = read(folder / "fan.json")
        if (
            p["cutoff"] != cutoff
            or p["target"] != str(grid[-1].date())
            or not grid.equals(pd.DatetimeIndex(fan["times"]))
            or not np.isclose(p["S0"], fan["S0"])
            or not np.isfinite(p["S0"])
            or p["S0"] <= 0
        ):
            raise ValueError("预测与本周不匹配")
        q = pd.DataFrame(
            {k: fan["quantiles"][k] for k in ("0.10", "0.25", "0.50", "0.75", "0.90")},
            index=grid,
            dtype=float,
        )
        if not np.isfinite(q).all().all() or (q <= 0).any().any() or (np.diff(q) < 0).any():
            raise ValueError("分位数无效")
        late = pd.Timestamp(p["created_at"]).tz_localize(None) >= grid[0]
        source = "事后补算" if kind == "backfill" or p.get("backfill") or late else "盘前存档"
        return p, q, source
    raise FileNotFoundError(cutoff)


def align(q: pd.DataFrame, closes: pd.Series, now: pd.Timestamp) -> pd.DataFrame:
    frame = q.copy()
    actual = closes.reindex(q.index)
    frame["actual"] = actual.where(np.isfinite(actual) & (actual > 0))
    frame.index += pd.Timedelta(minutes=cal.BAR_MIN)
    frame.loc[frame.index > now, "actual"] = np.nan
    return frame


def chart(frame: pd.DataFrame, spot: float, percent: bool) -> go.Figure:
    f = (frame / spot - 1) * 100 if percent else frame
    fmt = "%{y:+.2f}%" if percent else "$%{y:.2f}"
    x = f.index.strftime("%m/%d %H:%M").tolist()
    ticks = f.index.normalize().drop_duplicates()
    first = [x[f.index.get_loc(d)] for d in f.index[~f.index.normalize().duplicated()]]
    fig = go.Figure()
    for lo, hi, label, color in [
        ("0.10", "0.90", "80% 区间", "#dce9f8"),
        ("0.25", "0.75", "50% 区间", "#a6d9d2"),
    ]:
        for k in (lo, hi):
            fig.add_scatter(
                x=x,
                y=f[k].tolist(),
                mode="lines",
                line_width=0,
                name=label,
                legendgroup=label,
                showlegend=k == hi,
                fill="tonexty" if k == hi else None,
                fillcolor=color,
                hovertemplate=f"P{k[-2:]}  {fmt}<extra></extra>",
            )
    fig.add_hline(y=0 if percent else spot, line_color="#87919b", line_dash="dot")
    for key, name, color, dash in [
        ("0.50", "预测中位数", "#10675e", "dash"),
        ("actual", "实际收盘", "#ce431c", "solid"),
    ]:
        fig.add_scatter(
            x=x,
            y=f[key].tolist(),
            mode="lines",
            name=name,
            connectgaps=False,
            line=dict(color=color, width=2.6, dash=dash),
            hovertemplate=name + "  " + fmt + "<extra></extra>",
        )
    for t in first[1:]:
        fig.add_vline(x=t, line_width=1, line_color="#8996ac", opacity=0.35)
    fig.update_xaxes(
        type="category", tickvals=first, ticktext=ticks.strftime("%m/%d").tolist(), showgrid=False
    )
    fig.update_yaxes(ticksuffix="%" if percent else "", tickprefix="" if percent else "$")
    fig.update_layout(
        height=430,
        hovermode="x unified",
        plot_bgcolor="#fafcfe",
        font_color="#273d4e",
        paper_bgcolor="white",
        legend=dict(orientation="h", y=1.12),
        margin=dict(t=60, b=36, l=66, r=18),
    )
    return fig
