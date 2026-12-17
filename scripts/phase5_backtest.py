"""Phase 5: rolling out-of-sample backtest of GBM vs EWMA, GARCH-t, Merton and bootstrap.

Each model is refitted every quarter (63 days) on the trailing 3 years (756 days).
EWMA and GARCH update their volatility state daily. Forecasts cover 1-day returns
(every day) and 10-day returns (non-overlapping origins).

Run:  .venv/bin/python scripts/phase5_backtest.py        (~ a few minutes, cached after)
"""

import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

from gbm import plotstyle as ps
from gbm.backtest import MODELS, run_backtest, score
from gbm.data import ALL_TICKERS, download_prices, log_returns

RESULTS = Path(__file__).resolve().parents[1] / "results"
CACHE = RESULTS / "p5_pit"
H = 10


def job(tkr: str):
    r = log_returns(download_prices()[tkr]).dropna()
    out = run_backtest(r.to_numpy(), h_long=H, seed=zlib.crc32(tkr.encode()))
    for k, df in out.items():
        df.index = r.index[df.index]
        df.to_csv(CACHE / f"{tkr}_{k}.csv")
    return tkr


def load(tkr, k):
    return pd.read_csv(CACHE / f"{tkr}_{k}.csv", index_col=0, parse_dates=True)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [t for t in ALL_TICKERS if "--refresh" in sys.argv or not (CACHE / f"{t}_1.csv").exists()]
    if todo:
        with ProcessPoolExecutor() as ex:
            for t in ex.map(job, todo):
                print("done", t, flush=True)

    # Scores
    per = {}
    for tkr in ALL_TICKERS:
        per[(tkr, 1)] = score(load(tkr, 1))
        per[(tkr, H)] = score(load(tkr, H), independence=False)
    full = pd.concat(per, names=["ticker", "horizon", "model"])
    full.to_csv(RESULTS / "p5_scores_by_ticker.csv")

    def summary(h):
        d = full.xs(h, level="horizon")
        g = d.groupby(level="model")
        s = pd.DataFrame({
            "avg breach 99% (target 1%)": g["breach 99% VaR"].mean().map("{:.2%}".format),
            "avg breach 95% (target 5%)": g["breach 95% VaR"].mean().map("{:.1%}".format),
            "avg 90% coverage": g["90% interval coverage"].mean().map("{:.1%}".format),
            "Kupiec 99% pass": g["Kupiec p (99%)"].apply(lambda p: f"{(p > 0.05).sum()}/{p.size}"),
            "Kupiec 95% pass": g["Kupiec p (95%)"].apply(lambda p: f"{(p > 0.05).sum()}/{p.size}"),
            "avg KS distance": g["KS distance"].mean().map("{:.3f}".format),
        })
        if h == 1:
            s["Christoffersen pass"] = g["Christoffersen p (99%)"].apply(
                lambda p: f"{(p > 0.05).sum()}/{p.notna().sum()}")
        return s.loc[MODELS]

    md = []
    for h in (1, H):
        s = summary(h)
        n = int(full.xs(h, level="horizon")["n"].sum() / len(MODELS))
        md.append(f"### {h}-day horizon ({n:,} forecasts per model across 13 assets)\n\n" + s.to_markdown())
        print(f"\n{h}-day horizon\n", s.to_string())
    (RESULTS / "p5_summary.md").write_text("\n\n".join(md))

    # Figure 1: PIT histograms (SPY, 1-day)
    pit = load("SPY", 1)
    fig, axes = plt.subplots(1, 5, figsize=(14, 2.9), sharey=True)
    for ax, m in zip(axes, MODELS):
        ax.hist(pit[m], bins=20, range=(0, 1), density=True, color=ps.BLUE,
                edgecolor="white", linewidth=1)
        ax.axhline(1, color=ps.ORANGE, ls="--", lw=1.5)
        ax.set(title=m, xlabel="PIT u")
        ax.set_xticks([0, 0.5, 1])
    axes[0].set_ylabel("density")
    fig.suptitle("SPY 1-day PIT histograms: flat = calibrated (dashed = uniform)", x=0.02,
                 ha="left", fontweight="bold", y=1.04)
    ps.save(fig, "p5_pit_spy")

    # Figure 2: 99% VaR breach rate heatmap (1-day), diverging around the 1% target
    d = full.xs(1, level="horizon")["breach 99% VaR"].unstack("model")[MODELS].loc[ALL_TICKERS]
    cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#c42b2c"])
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(d.to_numpy() * 100, cmap=cmap, norm=TwoSlopeNorm(1.0, 0.0, 3.0), aspect="auto")
    ax.set_xticks(range(len(MODELS)), MODELS)
    ax.set_yticks(range(len(d)), d.index)
    ax.grid(False)
    for (i, j), v in np.ndenumerate(d.to_numpy()):
        ax.text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=8.5, color=ps.TEXT)
    ax.set_title("1-day 99% VaR breach rate (target 1.0%; red = too many breaches)")
    fig.colorbar(im, ax=ax, label="breach rate (%)", shrink=0.8)
    ps.save(fig, "p5_breach_heatmap")

    # Figure 3: SPY VaR through crises
    v = load("SPY", "var99")
    r = log_returns(download_prices()["SPY"]).dropna()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, (a, b) in zip(axes, [("2007-06", "2009-12"), ("2019-10", "2020-12")]):
        rr, vv = r.loc[a:b], v.loc[a:b]
        ax.plot(rr.index, rr, color="#9c9c9c", lw=0.6, label="SPY daily log return")
        for m, col in [("GBM", ps.BLUE), ("GARCH-t", ps.ORANGE)]:
            ax.plot(vv.index, vv[m], color=col, lw=1.5, label=f"{m} 99% VaR")
            br = rr[rr < vv[m].reindex(rr.index)]
            ax.plot(br.index, br, "o", ms=5, color=col, markeredgecolor="white", markeredgewidth=1,
                    label=f"{m} breaches ({br.size})")
        ax.set(title=f"SPY {a[:4]}–{b[:4]}")
        ax.legend(loc="lower left", fontsize=8)
    axes[0].set_ylabel("daily log return")
    fig.autofmt_xdate()
    ps.save(fig, "p5_var_crises")
