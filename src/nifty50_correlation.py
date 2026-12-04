#!/usr/bin/env python3
"""
Which NIFTY 50 stocks really move together?
===========================================

Pipeline
--------
1. Constituents and official sectors: NSE's published NIFTY 50 list (ind_nifty50list.csv).
2. Prices: 2 years of daily NSE bhavcopy data from the public NSE Bhavcopy MCP server.
3. Cleaning: stitch renamed symbols, repair non-EQ (block-deal / T+0) rows, and build
   corporate-action-safe returns from NSE's own adjusted previous close.
4. Correlations: (a) raw daily log-return correlation and (b) "market-neutral"
   correlation of residuals after removing each stock's NIFTY 50 beta (CAPM-style
   single-index model).
5. Hierarchical clustering on the correlation distance d = sqrt(2 * (1 - rho)), the
   standard metric from Mantegna (1999). k is chosen by silhouette score, without
   looking at the sector labels.
6. Clusters vs official sectors: Adjusted Rand Index (ARI), NMI and purity, a
   label-permutation test for significance, and a block-bootstrap of trading days
   for cluster stability.
7. Exports: tidy CSVs and one Excel workbook for Power BI, plus PNG figures.

Educational / research use only. Not investment advice.

Usage
-----
    python src/nifty50_correlation.py                  # uses cached MCP responses if present
    python src/nifty50_correlation.py --end 2026-12-04 --refresh
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from nse_mcp_client import NSEMCPClient

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REF = DATA / "reference"
CACHE = DATA / "raw_cache"
OUT = DATA / "processed"
PBI = ROOT / "powerbi"
FIG = ROOT / "figures"

CONSTITUENTS_URL = "https://archives.nseindia.com/content/indices/ind_nifty50list.csv"
INDEX_NAME = "Nifty 50"
LOOKBACK_YEARS = 2
SEED = 42

# Symbols renamed inside the window: the old ticker holds the earlier history.
SYMBOL_ALIASES = {
    "ETERNAL": ["ZOMATO"],      # Zomato Ltd renamed Eternal Ltd (NSE symbol change, Apr 2025)
    "TMPV": ["TATAMOTORS"],     # Tata Motors -> Tata Motors Passenger Vehicles after the CV demerger (Oct 2025)
}

SECTOR_SHORT = {
    "Financial Services": "Financials",
    "Information Technology": "IT",
    "Automobile and Auto Components": "Auto",
    "Fast Moving Consumer Goods": "FMCG",
    "Oil Gas & Consumable Fuels": "Oil & Gas",
    "Metals & Mining": "Metals",
    "Healthcare": "Healthcare",
    "Power": "Power",
    "Construction Materials": "Constr. Materials",
    "Consumer Durables": "Cons. Durables",
    "Consumer Services": "Cons. Services",
    "Services": "Services",
    "Telecommunication": "Telecom",
    "Construction": "Construction",
    "Capital Goods": "Capital Goods",
}

# Clustering settings (the "primary model"); alternatives are reported in k_selection.csv.
PRIMARY_MATRIX = "Market-neutral"
PRIMARY_METHOD = "ward"
K_RANGE = range(2, 21)           # reported for robustness (k_selection.csv)
# k = number of official NSE sectors in the index, for a like-for-like comparison with
# the sector map. Silhouette rises only slowly with k and plateaus around 15-17, and the
# ARI vs sectors is stable (~0.34-0.39) for k between 12 and 20: see k_selection.csv.
K_PRIMARY = None                 # None -> number of official sectors
LOOSE_STABILITY = 0.5            # clusters below this bootstrap co-assignment rate are flagged "(loose)"
N_PERMUTATIONS = 10_000
N_BOOTSTRAP = 300
BLOCK_LEN = 20                   # ~1 trading month per bootstrap block
ROLL_WINDOW = 63                 # ~1 trading quarter

# Analyst-assigned cluster names, keyed by a member stock (applied after inspecting
# the clusters; the clustering itself never sees these).
CLUSTER_NAME_HINTS: dict[str, str] = {
    "TCS": "IT services",
    "HDFCBANK": "Private banks",
    "BAJFINANCE": "Bajaj Finance pair",
    "HDFCLIFE": "Life insurers",
    "SUNPHARMA": "Pharma",
    "APOLLOHOSP": "Hospitals",
    "MARUTI": "Autos",
    "TATASTEEL": "Metals",
    "ULTRACEMCO": "Cement",
    "NTPC": "Energy & power",
    "ADANIENT": "Adani group",
    "HINDUNILVR": "Consumer staples",
    "TRENT": "High-growth consumer + BSE",
    "LT": "Domestic cyclicals",
    "BHARTIARTL": "Mixed defensives",
}


# ----------------------------------------------------------------------------- data
def load_constituents() -> pd.DataFrame:
    REF.mkdir(parents=True, exist_ok=True)
    local = REF / "ind_nifty50list.csv"
    try:
        r = requests.get(CONSTITUENTS_URL, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        if r.text.startswith("Company Name"):
            local.write_text(r.text)
    except requests.RequestException as err:
        print(f"  ! could not refresh constituents ({err}); using local copy")
    df = pd.read_csv(local)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"Company Name": "company", "Industry": "sector",
                            "Symbol": "symbol", "ISIN Code": "isin"})
    df["sector_short"] = df["sector"].map(SECTOR_SHORT).fillna(df["sector"])
    return df[["symbol", "company", "sector", "sector_short", "isin"]]


def fetch_prices(client: NSEMCPClient, symbols: list[str], start: str, end: str) -> pd.DataFrame:
    frames = []
    for i, sym in enumerate(symbols, 1):
        rows = client.stock_history(sym, start, end)
        for r in rows:
            r["source_symbol"] = sym
        first = min((r["date"] for r in rows), default=end)
        # If the history starts late, look for the pre-rename ticker.
        for alias in SYMBOL_ALIASES.get(sym, []):
            if first <= (pd.Timestamp(start) + timedelta(days=7)).strftime("%Y-%m-%d"):
                break
            before = (pd.Timestamp(first) - timedelta(days=1)).strftime("%Y-%m-%d")
            old = client.stock_history(alias, start, before)
            for r in old:
                r["source_symbol"] = alias
            rows = old + rows
            first = min((r["date"] for r in rows), default=end)
        df = pd.DataFrame(rows)
        df["symbol"] = sym
        frames.append(df)
        print(f"  [{i:2d}/{len(symbols)}] {sym:<11} {len(df):4d} rows  {df['date'].min()} -> {df['date'].max()}"
              + (f"  (stitched with {', '.join(SYMBOL_ALIASES[sym])})" if sym in SYMBOL_ALIASES else ""))
    px = pd.concat(frames, ignore_index=True)
    px["date"] = pd.to_datetime(px["date"])
    return px.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last")


def fetch_corporate_actions(client: NSEMCPClient, symbols: list[str], start: str, end: str) -> pd.DataFrame:
    rows = []
    for sym in symbols:
        data = client.corporate_actions(sym, start, end)
        if "error" in data:
            raise RuntimeError(f"corporate-action lookup failed for {sym}: {data['error']}")
        if data.get("warning"):
            print(f"  ! {sym}: {data['warning']}")
        for a in data.get("actions", []):
            rows.append({"symbol": sym, **a})
    ca = pd.DataFrame(rows, columns=["symbol", "exDate", "actionType", "purpose", "adjustmentFactor"])
    ca["exDate"] = pd.to_datetime(ca["exDate"])
    return ca


def clean_prices(px: pd.DataFrame, ca: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Repair bad rows and build corporate-action-adjusted close-to-close log returns.

    * Prices in the bhavcopy feed are unadjusted, and `prevClose` is NOT reset on
      ex-dates, so splits and bonuses are adjusted with NSE's own corporate-action
      factors: r_t = ln(close_t / (close_{t-1} * factor_t)).
    * The cache keeps one row per symbol and day; on some days it is the block-deal
      (BL) print instead of the regular EQ market. Its EQ close is recovered from
      the next row's prevClose. (T+0 'T0' rows carry the official close and are kept.)
    * Returns are close-to-close across the cached days, so special sessions that
      are missing from the cache (Budget-day, Muhurat) are folded into the next day
      for every stock and for the index alike.
    * Demergers have no published factor: that ex-date return is neutralised (set to
      0) for the stock and logged.
    """
    log = []
    out = []
    for sym, g in px.groupby("symbol", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        bad = ~g["series"].isin(["EQ", "T0"])
        next_prev = g["prevClose"].shift(-1)
        for idx in g.index[bad]:
            log.append({"symbol": sym, "date": g.at[idx, "date"].date(),
                        "issue": f"{g.at[idx, 'series']} (block-deal) row replaced by EQ close",
                        "raw_value": g.at[idx, "close"], "used_value": next_prev.at[idx]})
        g.loc[bad, "close"] = next_prev[bad]

        events = ca[ca["symbol"] == sym]
        split_bonus = events[events["actionType"].isin(["SPLIT", "BONUS"])]
        factor = split_bonus.groupby("exDate")["adjustmentFactor"].prod()
        g["ca_factor"] = g["date"].map(factor).fillna(1.0)
        g["ret"] = np.log(g["close"] / (g["close"].shift(1) * g["ca_factor"]))
        for d, f in factor.items():
            hit = g.index[g["date"] == d]
            if len(hit):
                i = hit[0]
                log.append({"symbol": sym, "date": d.date(),
                            "issue": "; ".join(split_bonus.loc[split_bonus.exDate == d, "purpose"]),
                            "raw_value": float(np.log(g.at[i, "close"] / g.at[i - 1, "close"])) if i else np.nan,
                            "used_value": g.at[i, "ret"]})

        for _, e in events[events["actionType"].eq("OTHER")].iterrows():
            hit = g.index[g["date"] == e["exDate"]]
            if len(hit) and abs(g.at[hit[0], "ret"]) > 0.05:
                log.append({"symbol": sym, "date": e["exDate"].date(),
                            "issue": f"{e['purpose']}: no adjustment factor, ex-date return set to 0",
                            "raw_value": g.at[hit[0], "ret"], "used_value": 0.0})
                g.loc[hit[0], "ret"] = 0.0
        out.append(g)
    clean = pd.concat(out, ignore_index=True)
    return clean, pd.DataFrame(log, columns=["symbol", "date", "issue", "raw_value", "used_value"])


# ------------------------------------------------------------------------ analytics
def corr_distance(C: np.ndarray) -> np.ndarray:
    D = np.sqrt(np.clip(2.0 * (1.0 - C), 0.0, None))
    np.fill_diagonal(D, 0.0)
    return D


def hcluster(C: np.ndarray, method: str, k: int, ordered: bool = False):
    D = corr_distance(C)
    y = squareform(D, checks=False)
    Z = linkage(y, method=method)
    if ordered:
        Z = optimal_leaf_ordering(Z, y)
    return fcluster(Z, k, criterion="maxclust"), Z, D


def market_residuals(R: pd.DataFrame, m: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Single-index model r_i = a_i + b_i * r_m + e_i, estimated by OLS for every stock."""
    x = m.values
    xc = x - x.mean()
    betas = (R.values - R.values.mean(0)).T @ xc / (xc @ xc)
    alphas = R.values.mean(0) - betas * x.mean()
    E = R.values - alphas - np.outer(x, betas)
    r2 = 1 - E.var(0) / R.values.var(0)
    stats = pd.DataFrame({"symbol": R.columns, "beta": betas, "alpha_daily": alphas, "r2_market": r2})
    return pd.DataFrame(E, index=R.index, columns=R.columns), stats


def block_bootstrap_index(T: int, block: int, rng: np.random.Generator) -> np.ndarray:
    starts = rng.integers(0, T - block + 1, size=int(np.ceil(T / block)))
    return np.concatenate([np.arange(s, s + block) for s in starts])[:T]


def classical_mds(D: np.ndarray, dims: int = 2) -> np.ndarray:
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    vals, vecs = np.linalg.eigh(B)
    order = np.argsort(vals)[::-1][:dims]
    return vecs[:, order] * np.sqrt(np.maximum(vals[order], 0))


def avg_offdiag(C: np.ndarray, mask: np.ndarray | None = None) -> float:
    n = C.shape[0]
    iu = np.triu_indices(n, 1)
    vals = C[iu]
    if mask is not None:
        vals = vals[mask[iu]]
    return float(np.nanmean(vals)) if len(vals) else np.nan


# ---------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--end", default="2026-12-04", help="last trading date (yyyy-mm-dd)")
    ap.add_argument("--refresh", action="store_true", help="ignore cached MCP responses")
    args = ap.parse_args()

    end = pd.Timestamp(args.end)
    start = end - pd.DateOffset(years=LOOKBACK_YEARS)
    fetch_start = (start - timedelta(days=10)).strftime("%Y-%m-%d")
    for d in (OUT, PBI, FIG):
        d.mkdir(parents=True, exist_ok=True)
    if args.refresh and CACHE.exists():
        shutil.rmtree(CACHE)
    client = NSEMCPClient(cache_dir=CACHE)

    print("1/7  Constituents")
    cons = load_constituents()
    symbols = cons["symbol"].tolist()
    print(f"     {len(symbols)} stocks, {cons['sector'].nunique()} official sectors")

    print("2/7  Prices from NSE Bhavcopy MCP")
    px = fetch_prices(client, symbols, fetch_start, args.end)
    idx_rows = pd.DataFrame(client.index_history(INDEX_NAME, fetch_start, args.end))
    idx_rows["date"] = pd.to_datetime(idx_rows["date"])
    idx_rows = idx_rows.sort_values("date").drop_duplicates("date")

    print("3/7  Cleaning")
    ca = fetch_corporate_actions(client, symbols, fetch_start, args.end)
    ca[ca.actionType != "DIVIDEND"].to_csv(OUT / "corporate_actions.csv", index=False)
    clean, dq_log = clean_prices(px, ca)
    print(f"     {int(dq_log['issue'].str.contains('block-deal').sum())} block-deal rows repaired; "
          f"{int(ca.actionType.isin(['SPLIT', 'BONUS']).sum())} split/bonus events adjusted; "
          f"{int(dq_log['issue'].str.contains('set to 0').sum())} demerger day(s) neutralised")

    R = clean.pivot(index="date", columns="symbol", values="ret")[symbols]
    R = R[(R.index > start) & (R.index <= end)]
    idx_ret = np.log(idx_rows.set_index("date")["close"]).diff()
    common = R.index.intersection(idx_ret.dropna().index)
    R, m = R.loc[common], idx_ret.loc[common]
    missing = R.isna().sum()
    if missing.any():
        print(f"     ! missing returns filled with 0: {missing[missing > 0].to_dict()}")
        R = R.fillna(0.0)
    extreme = (R.abs() > np.log(1.2)).stack()
    extreme = extreme[extreme]
    if len(extreme):
        print(f"     ! daily moves beyond +/-20% (check corporate actions): {list(extreme.index)}")
    T = len(R)
    print(f"     return matrix: {T} trading days x {R.shape[1]} stocks, "
          f"{R.index.min().date()} -> {R.index.max().date()}")

    print("4/7  Correlations")
    E, mstats = market_residuals(R, m)
    C = {"Raw": R.corr().values, "Market-neutral": E.corr().values}
    n = len(symbols)
    sector_codes = pd.factorize(cons["sector"])[0]
    same_sector = sector_codes[:, None] == sector_codes[None, :]
    eig = np.linalg.eigvalsh(C["Raw"])[::-1]
    pc1_share = eig[0] / eig.sum()
    for name, M in C.items():
        print(f"     {name:<15} avg pairwise rho = {avg_offdiag(M):.3f}  "
              f"(same sector {avg_offdiag(M, same_sector):.3f} | cross-sector {avg_offdiag(M, ~same_sector):.3f})")
    print(f"     first principal component (the 'market') explains {pc1_share:.1%} of return variance")

    print("5/7  Hierarchical clustering")
    grid = []
    for mname, M in C.items():
        for method in ("average", "complete", "ward"):
            D = corr_distance(M)
            Z = linkage(squareform(D, checks=False), method=method)
            for k in K_RANGE:
                lab = fcluster(Z, k, criterion="maxclust")
                grid.append({
                    "matrix": mname, "method": method, "k": k,
                    "silhouette": silhouette_score(D, lab, metric="precomputed"),
                    "ari_vs_sector": adjusted_rand_score(sector_codes, lab),
                    "nmi_vs_sector": normalized_mutual_info_score(sector_codes, lab),
                    "largest_cluster": int(np.bincount(lab).max()),
                })
    grid = pd.DataFrame(grid)
    k_best = int(K_PRIMARY or cons["sector"].nunique())
    grid["is_primary"] = (grid.matrix == PRIMARY_MATRIX) & (grid.method == PRIMARY_METHOD) & (grid.k == k_best)
    sil = grid.loc[grid.is_primary, "silhouette"].item()
    print(f"     primary model: {PRIMARY_METHOD} linkage on {PRIMARY_MATRIX} correlations, "
          f"k = {k_best} (= number of official sectors); silhouette {sil:.3f}")

    labels, Z, D = hcluster(C[PRIMARY_MATRIX], PRIMARY_METHOD, k_best, ordered=True)
    leaf = leaves_list(Z)
    # Renumber clusters 1..k in dendrogram (heatmap) order.
    remap, nxt = {}, 1
    for i in leaf:
        if labels[i] not in remap:
            remap[labels[i]] = nxt
            nxt += 1
    labels = np.array([remap[c] for c in labels])
    order_pos = np.empty(n, dtype=int)
    order_pos[leaf] = np.arange(1, n + 1)

    # Raw-correlation clustering at the same k, for the "before vs after" comparison.
    labels_raw, _, _ = hcluster(C["Raw"], PRIMARY_METHOD, k_best)

    print("6/7  Clusters vs sectors: significance and stability")
    ari = adjusted_rand_score(sector_codes, labels)
    nmi = normalized_mutual_info_score(sector_codes, labels)
    ari_raw = adjusted_rand_score(sector_codes, labels_raw)
    rng = np.random.default_rng(SEED)
    null = np.array([adjusted_rand_score(rng.permutation(sector_codes), labels) for _ in range(N_PERMUTATIONS)])
    p_value = (1 + (null >= ari).sum()) / (1 + N_PERMUTATIONS)

    co = np.zeros((n, n))
    boot_ari = []
    for _ in range(N_BOOTSTRAP):
        ix = block_bootstrap_index(T, BLOCK_LEN, rng)
        Eb, _ = market_residuals(R.iloc[ix], m.iloc[ix])
        Mb = Eb.corr().values if PRIMARY_MATRIX == "Market-neutral" else R.iloc[ix].corr().values
        lb, _, _ = hcluster(Mb, PRIMARY_METHOD, k_best)
        co += lb[:, None] == lb[None, :]
        boot_ari.append(adjusted_rand_score(sector_codes, lb))
    co /= N_BOOTSTRAP
    boot_ari = np.array(boot_ari)
    same_cluster = labels[:, None] == labels[None, :]
    stability = np.array([co[i, same_cluster[i] & (np.arange(n) != i)].mean() if same_cluster[i].sum() > 1 else np.nan
                          for i in range(n)])
    print(f"     ARI vs sectors = {ari:.3f} (raw-correlation clusters: {ari_raw:.3f}); NMI = {nmi:.3f}")
    print(f"     permutation test: null ARI mean {null.mean():.3f}, 99th pct {np.percentile(null, 99):.3f}, p = {p_value:.4f}")
    print(f"     bootstrap ARI 90% interval: {np.percentile(boot_ari, 5):.3f} - {np.percentile(boot_ari, 95):.3f}")

    print("7/7  Building tables")
    sym = np.array(symbols)
    sec = cons["sector_short"].values
    Cn, Cr = C["Market-neutral"], C["Raw"]

    # cluster summaries
    clusters = []
    for c in range(1, k_best + 1):
        mem = np.where(labels == c)[0]
        mem = mem[np.argsort(order_pos[mem])]
        sc = pd.Series(sec[mem]).value_counts()
        sub = np.ix_(mem, mem)
        name = next((CLUSTER_NAME_HINTS[s] for s in sym[mem] if s in CLUSTER_NAME_HINTS), None)
        purity = sc.iloc[0] / len(mem)
        auto = sc.index[0] if purity >= 0.5 else "Mixed"
        stab = avg_offdiag(co[sub]) if len(mem) > 1 else np.nan
        loose = " (loose)" if stab < LOOSE_STABILITY else ""
        clusters.append({
            "cluster": c,
            "cluster_label": f"C{c} · {name or auto}{loose}",
            "n_stocks": len(mem),
            "members": ", ".join(sym[mem]),
            "dominant_sector": sc.index[0],
            "n_sectors": int(sc.size),
            "purity": purity,
            "avg_corr_market_neutral": avg_offdiag(Cn[sub]) if len(mem) > 1 else np.nan,
            "avg_corr_raw": avg_offdiag(Cr[sub]) if len(mem) > 1 else np.nan,
            "bootstrap_stability": stab,
        })
    clusters = pd.DataFrame(clusters)
    clabel = dict(zip(clusters.cluster, clusters.cluster_label))
    dom = dict(zip(clusters.cluster, clusters.dominant_sector))

    # stocks
    ann = np.sqrt(252)
    adj_index = np.exp(R.cumsum())
    xy = classical_mds(D)
    Cn_off = Cn.copy(); np.fill_diagonal(Cn_off, -np.inf)
    nn = Cn_off.argmax(1)
    Cn_x = np.where(same_sector, -np.inf, Cn)
    best_x = Cn_x.argmax(1)
    stocks = cons.copy()
    stocks = stocks.merge(mstats, on="symbol")
    stocks["cluster"] = labels
    stocks["cluster_label"] = stocks["cluster"].map(clabel)
    stocks["order"] = order_pos
    stocks["label"] = [f"{o:02d} {s}" for o, s in zip(order_pos, sym)]
    stocks["clusters_with_own_sector"] = [dom[c] == s for c, s in zip(labels, sec)]
    stocks["ann_volatility"] = R.std().values * ann
    stocks["idio_vol_share"] = 1 - stocks["r2_market"]
    stocks["total_return_2y"] = adj_index.iloc[-1].values - 1
    stocks["avg_corr_raw"] = [(Cr[i].sum() - 1) / (n - 1) for i in range(n)]
    stocks["avg_corr_market_neutral"] = [(Cn[i].sum() - 1) / (n - 1) for i in range(n)]
    stocks["avg_corr_same_sector_mn"] = [Cn[i, same_sector[i] & (np.arange(n) != i)].mean()
                                         if same_sector[i].sum() > 1 else np.nan for i in range(n)]
    stocks["nearest_neighbour"] = sym[nn]
    stocks["nearest_neighbour_sector"] = sec[nn]
    stocks["nearest_neighbour_corr_mn"] = Cn[np.arange(n), nn]
    stocks["nearest_is_same_sector"] = sec[nn] == sec
    stocks["closest_other_sector_stock"] = sym[best_x]
    stocks["closest_other_sector_corr_mn"] = Cn[np.arange(n), best_x]
    stocks["cluster_stability"] = stability
    stocks["mds_x"], stocks["mds_y"] = xy[:, 0], xy[:, 1]
    stocks = stocks.sort_values("order")

    # long correlation table (heatmap), both matrices
    long = []
    for mname, M in C.items():
        for i in range(n):
            for j in range(n):
                long.append((mname, sym[i], sym[j], f"{order_pos[i]:02d} {sym[i]}", f"{order_pos[j]:02d} {sym[j]}",
                             order_pos[i], order_pos[j], sec[i], sec[j], labels[i], labels[j],
                             M[i, j], bool(same_sector[i, j]), bool(labels[i] == labels[j]), co[i, j]))
    corr_long = pd.DataFrame(long, columns=[
        "matrix", "stock_a", "stock_b", "label_a", "label_b", "order_a", "order_b", "sector_a", "sector_b",
        "cluster_a", "cluster_b", "correlation", "same_sector", "same_cluster", "co_cluster_probability"])

    # unique pairs
    iu = np.triu_indices(n, 1)
    pairs = pd.DataFrame({
        "stock_a": sym[iu[0]], "stock_b": sym[iu[1]],
        "pair": [f"{a} – {b}" for a, b in zip(sym[iu[0]], sym[iu[1]])],
        "sector_a": sec[iu[0]], "sector_b": sec[iu[1]],
        "pair_type": np.where(same_sector[iu], "Same sector", "Cross-sector"),
        "corr_raw": Cr[iu], "corr_market_neutral": Cn[iu],
        "market_share_of_corr": 1 - Cn[iu] / np.where(Cr[iu] == 0, np.nan, Cr[iu]),
        "same_cluster": same_cluster[iu], "co_cluster_probability": co[iu],
    }).sort_values("corr_market_neutral", ascending=False)

    # cluster x sector contingency
    ct = (stocks.groupby(["cluster", "cluster_label", "sector_short"]).size()
          .rename("n_stocks").reset_index())

    # sector cohesion
    sector_rows = []
    for s in sorted(set(sec)):
        mi = np.where(sec == s)[0]
        sub = np.ix_(mi, mi)
        others = np.where(sec != s)[0]
        sector_rows.append({
            "sector_short": s, "n_stocks": len(mi),
            "avg_corr_within_raw": avg_offdiag(Cr[sub]) if len(mi) > 1 else np.nan,
            "avg_corr_within_market_neutral": avg_offdiag(Cn[sub]) if len(mi) > 1 else np.nan,
            "avg_corr_to_other_sectors_market_neutral": float(Cn[np.ix_(mi, others)].mean()),
            "n_clusters_spanned": int(len(set(labels[mi]))),
            "clusters": ", ".join(sorted({clabel[c] for c in labels[mi]})),
        })
    sectors = pd.DataFrame(sector_rows).sort_values("n_stocks", ascending=False)

    # rolling average correlation
    roll = []
    Rv = R.values
    for t in range(ROLL_WINDOW, T + 1):
        W = np.corrcoef(Rv[t - ROLL_WINDOW:t].T)
        roll.append({"date": R.index[t - 1].date(),
                     "avg_corr_all_pairs": avg_offdiag(W),
                     "avg_corr_same_sector": avg_offdiag(W, same_sector),
                     "avg_corr_cross_sector": avg_offdiag(W, ~same_sector),
                     "nifty50_ann_vol_63d": float(m.iloc[t - ROLL_WINDOW:t].std() * ann)})
    rolling = pd.DataFrame(roll)

    # prices (rebased to 100, corporate-action safe)
    prices = (adj_index * 100).stack().rename("price_index").reset_index()
    prices.columns = ["date", "symbol", "price_index"]
    prices["log_return"] = R.stack().values
    prices = prices.merge(stocks[["symbol", "sector_short", "cluster_label"]], on="symbol")
    prices["date"] = prices["date"].dt.date
    nifty = (np.exp(m.cumsum()) * 100).rename("nifty50_index").reset_index()
    nifty["date"] = nifty["date"].dt.date

    kpis = pd.DataFrame([{
        "period_start": R.index.min().date(), "period_end": R.index.max().date(),
        "trading_days": T, "n_stocks": n, "n_sectors": int(len(set(sec))), "n_clusters": k_best,
        "avg_corr_raw": avg_offdiag(Cr), "avg_corr_market_neutral": avg_offdiag(Cn),
        "avg_corr_same_sector_raw": avg_offdiag(Cr, same_sector),
        "avg_corr_cross_sector_raw": avg_offdiag(Cr, ~same_sector),
        "avg_corr_same_sector_mn": avg_offdiag(Cn, same_sector),
        "avg_corr_cross_sector_mn": avg_offdiag(Cn, ~same_sector),
        "market_pc1_variance_share": pc1_share,
        "ari_vs_sector": ari, "ari_vs_sector_raw_clusters": ari_raw, "nmi_vs_sector": nmi,
        "permutation_p_value": p_value, "null_ari_p99": float(np.percentile(null, 99)),
        "bootstrap_ari_p05": float(np.percentile(boot_ari, 5)),
        "bootstrap_ari_p95": float(np.percentile(boot_ari, 95)),
        "share_stocks_with_own_sector": float(stocks["clusters_with_own_sector"].mean()),
        "pair_recall_same_sector": float(same_cluster[iu][same_sector[iu]].mean()),
        "pair_precision_same_cluster": float(same_sector[iu][same_cluster[iu]].mean()),
        "n_same_sector_pairs": int(same_sector[iu].sum()),
        "silhouette": sil,
        "share_nearest_same_sector": float(stocks["nearest_is_same_sector"].mean()),
        "method": f"{PRIMARY_METHOD} linkage, d = sqrt(2(1-rho)), {PRIMARY_MATRIX.lower()} returns",
    }])

    tables = {
        "summary_kpis": kpis, "stocks": stocks, "clusters": clusters, "cluster_sector": ct,
        "sector_cohesion": sectors, "pairs": pairs, "correlation_long": corr_long,
        "k_selection": grid, "rolling_correlation": rolling, "prices": prices, "nifty50": nifty,
        "data_quality_log": dq_log,
    }
    for name, df in tables.items():
        df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6g")
    write_excel(tables, PBI / "nifty50_correlation_powerbi.xlsx")
    (OUT / "run_metadata.json").write_text(json.dumps({
        "run_date": date.today().isoformat(), "window": [str(R.index.min().date()), str(R.index.max().date())],
        "source": "NSE Bhavcopy MCP (https://mcp.nseindia.in/bhavcopy/cm/mcp); constituents: NSE ind_nifty50list.csv",
        "primary_model": {"matrix": PRIMARY_MATRIX, "method": PRIMARY_METHOD, "k": k_best},
        "permutations": N_PERMUTATIONS, "bootstrap": {"reps": N_BOOTSTRAP, "block_len": BLOCK_LEN},
    }, indent=2))

    from figures import make_figures
    make_figures(stocks, clusters, C, Z, symbols, order_pos, labels, k_best, kpis.iloc[0], FIG)

    print(f"\nDone. CSVs -> {OUT.relative_to(ROOT)}/, Power BI workbook -> {PBI.relative_to(ROOT)}/, "
          f"figures -> {FIG.relative_to(ROOT)}/")
    print("\nClusters:")
    for _, r in clusters.iterrows():
        print(f"  {r.cluster_label:<28} n={r.n_stocks:<2} purity={r.purity:.0%} stab={r.bootstrap_stability:.2f}  {r.members}")
    print("\nTop cross-sector pairs (market-neutral):")
    print(pairs[pairs.pair_type == "Cross-sector"].head(8)[["pair", "sector_a", "sector_b", "corr_raw",
                                                            "corr_market_neutral"]].to_string(index=False))


def write_excel(tables: dict[str, pd.DataFrame], path: Path) -> None:
    """One workbook, one formatted Excel table per sheet (Power BI imports Excel tables by name)."""
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.table import Table, TableStyleInfo

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in tables.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            ref = f"A1:{get_column_letter(df.shape[1])}{df.shape[0] + 1}"
            tab = Table(displayName=name, ref=ref)
            tab.tableStyleInfo = TableStyleInfo(name="TableStyleLight9", showRowStripes=True)
            ws.add_table(tab)
            for i, col in enumerate(df.columns, 1):
                ws.column_dimensions[get_column_letter(i)].width = min(max(len(str(col)) + 2, 10), 40)


if __name__ == "__main__":
    main()
