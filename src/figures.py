"""Static figures for the write-up / LinkedIn post (Power BI handles the interactive views)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy.cluster.hierarchy import dendrogram

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
SURFACE = "#ffffff"
# Diverging: red (negative) <- neutral gray -> blue (positive)
DIVERGING = LinearSegmentedColormap.from_list("corr", [
    (0.00, "#a82324"), (0.25, "#ec4647"), (0.42, "#f6b3b3"), (0.50, "#efefef"),
    (0.58, "#b6d5f8"), (0.70, "#6aabf1"), (0.85, "#2370cd"), (1.00, "#0e3d7e")])
VLIM = 0.8

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.edgecolor": "#c2c2c2", "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
})


def _cluster_spans(labels_in_order: np.ndarray) -> list[tuple[int, int, int]]:
    spans, s = [], 0
    for i in range(1, len(labels_in_order) + 1):
        if i == len(labels_in_order) or labels_in_order[i] != labels_in_order[s]:
            spans.append((labels_in_order[s], s, i))
            s = i
    return spans


def heatmaps(C: dict, symbols: list[str], order_pos: np.ndarray, labels: np.ndarray, kpi, path: Path) -> None:
    order = np.argsort(order_pos)
    sym = np.array(symbols)[order]
    lab = labels[order]
    spans = _cluster_spans(lab)
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.0), gridspec_kw={"wspace": 0.18})
    fig.subplots_adjust(top=0.80, bottom=0.12)
    titles = {
        "Raw": f"Raw daily-return correlation\naverage pairwise ρ = {kpi.avg_corr_raw:.2f}",
        "Market-neutral": f"After removing the NIFTY 50 factor\naverage pairwise ρ = {kpi.avg_corr_market_neutral:.2f}",
    }
    for ax, (name, M) in zip(axes, C.items()):
        im = ax.imshow(M[np.ix_(order, order)], cmap=DIVERGING, vmin=-VLIM, vmax=VLIM, interpolation="nearest")
        for _, a, b in spans:
            ax.add_patch(Rectangle((a - 0.5, a - 0.5), b - a, b - a, fill=False, lw=1.4, ec=INK))
        ax.set_xticks(range(len(sym)), sym, rotation=90, fontsize=6.2)
        ax.set_yticks(range(len(sym)), sym, fontsize=6.2)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(titles[name], fontsize=12, loc="left", color=INK, pad=10)
    cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.015)
    cb.set_label("correlation (ρ), clipped at ±0.8", color=INK_2, fontsize=9)
    cb.outline.set_visible(False)
    fig.suptitle("Which NIFTY 50 stocks really move together?", x=0.125, y=0.975, ha="left",
                 fontsize=16, fontweight="bold", color=INK)
    fig.text(0.125, 0.925, f"Both panels use the same stock order; boxes = {kpi.n_clusters} clusters from Ward "
             f"hierarchical clustering on market-neutral correlations.  "
             f"Data: NSE bhavcopy, {kpi.period_start} to {kpi.period_end} ({kpi.trading_days} trading days).",
             fontsize=9.5, color=INK_2, ha="left")
    fig.text(0.125, 0.0, "Educational analysis only. Not investment advice.", fontsize=8.5, color=INK_2)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def dendro(Z, symbols: list[str], stocks, k: int, path: Path) -> None:
    sec = dict(zip(stocks.symbol, stocks.sector_short))
    fig, ax = plt.subplots(figsize=(9, 12.5))
    cut = (Z[-k, 2] + Z[-k + 1, 2]) / 2 if k > 1 else Z[-1, 2]
    dendrogram(Z, orientation="left", labels=[f"{s}  ·  {sec[s]}" for s in symbols], ax=ax,
               color_threshold=0, above_threshold_color=INK_2, leaf_font_size=8)
    ax.invert_yaxis()   # top-to-bottom matches the heatmap order
    ax.axvline(cut, color="#ec4647", lw=1.2, ls="--")
    ax.text(cut, ax.get_ylim()[0], f"  cut → {k} clusters", color=INK, fontsize=9, va="top")
    ax.set_xlabel("Ward merge height, on correlation distance d = √(2(1 − ρ)) of market-neutral returns")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("NIFTY 50 stock tree (Ward linkage)", loc="left", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.01, 0.005, "Educational analysis only. Not investment advice.  Data: NSE bhavcopy via NSE MCP.",
             fontsize=8, color=INK_2)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_figures(stocks, clusters, C, Z, symbols, order_pos, labels, k, kpi, out: Path) -> None:
    heatmaps(C, symbols, order_pos, labels, kpi, out / "heatmap_raw_vs_market_neutral.png")
    dendro(Z, symbols, stocks, k, out / "dendrogram.png")
