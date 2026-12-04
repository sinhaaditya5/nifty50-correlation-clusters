# Which NIFTY 50 stocks really move together?

Hierarchical clustering of NIFTY 50 daily returns, compared with NSE's official sector classification.
Python for the statistics, Power BI for the interactive dashboard.

> Educational / research project. Not investment advice, and not a recommendation to buy, sell or hold any
> security. The author is not a SEBI-registered research analyst.

![Raw vs market-neutral correlation heatmap](figures/heatmap_raw_vs_market_neutral.png)

## Key results (5 Dec 2024 – 4 Dec 2026, 493 trading days)

| Metric | Value |
|---|---|
| Average pairwise correlation, raw returns | 0.27 |
| Average pairwise correlation after removing each stock's NIFTY 50 beta | 0.01 |
| Return variance explained by the first principal component (the "market") | 30% |
| Same-sector vs cross-sector correlation, market-neutral | 0.15 vs −0.01 |
| Agreement of the 15 clusters with NSE's 15 sectors (Adjusted Rand Index) | 0.38 |
| Permutation test (10,000 label shuffles): null 99th percentile / p-value | 0.08 / p < 0.001 |
| Block-bootstrap 90% interval for the ARI (300 resamples, 20-day blocks) | 0.32 – 0.45 |
| Stocks whose most similar stock (market-neutral) is a sector peer | 38 of 50 |

**Findings**

1. **The market factor dominates.** Once each stock's beta to the NIFTY 50 is removed, the average correlation is
   about zero. Co-movement is regime-dependent: the 63-day average correlation tracks NIFTY volatility (ρ = 0.87).
2. **Some sectors are cohesive, some are labels.** IT (0.66 average market-neutral correlation within the sector), Power (0.49),
   Cement (0.38) and Metals (0.31) are tight. Financial Services (12 stocks) is only 0.05 and splits into 5 clusters:
   private banks, the Bajaj pair, life insurers, a "domestic cyclicals" group (SBIN, Shriram Finance, Jio Financial
   with L&T, BEL, Tata Motors PV, IndiGo) and BSE, which groups with Trent and Eternal. Healthcare splits into
   hospitals (Apollo, Max) and pharma (Sun, Cipla, Dr Reddy's).
3. **Cross-sector links.** Adani Enterprises (Metals & Mining) and Adani Ports (Services) are the 7th most correlated
   pair of all 1,225 (0.62 market-neutral): group beats sector. Coal India–NTPC (0.40), Hindalco–ONGC (0.34) and
   Coal India–Tata Steel (0.33) tie energy and metals into one commodity complex (their two clusters merge one level up
   the tree). After removing the market, IT has the most negative average correlation with the other sectors (−0.10; no other sector is below −0.04).

## Method

1. **Universe and sectors:** the current NIFTY 50 list and its `Industry` field, from NSE's `ind_nifty50list.csv`.
2. **Prices:** daily bhavcopy OHLC for each stock and for the NIFTY 50 index, from the public **NSE Bhavcopy MCP
   server** (`https://mcp.nseindia.in/bhavcopy/cm/mcp`). `src/nse_mcp_client.py` is a small client for the
   Model Context Protocol (JSON-RPC over HTTP), so the pipeline runs without an AI assistant. It caches every response.
3. **Cleaning** (every action is logged in `data/processed/data_quality_log.csv`):
   - *Ticker changes:* ETERNAL was ZOMATO before Apr 2025, and TMPV was TATAMOTORS before Oct 2025. The histories are stitched together.
   - *Splits and bonuses:* bhavcopy prices are unadjusted. Returns use NSE's corporate-action factors from the MCP
     server, `r_t = ln(close_t / (close_{t-1} × factor_t))`. This covers 9 events, including Shriram Finance's 5:1 split,
     Bajaj Finance's split plus 4:1 bonus, and the HDFC Bank, Nestlé and TechM bonuses.
   - *Demergers* (ITC Hotels from ITC, HUL's ice-cream business, the Tata Motors CV split): no adjustment factor is published, so
     the ex-date return is set to 0 for that stock.
   - *Block-deal rows:* on 6 days the cache held the BL-series print instead of the EQ market. Those days use the
     next day's EQ previous close instead.
   - *Special sessions* (Budget Saturday/Sunday, Muhurat) are missing from the cache. Close-to-close returns fold them into
     the next day, for every stock and the index alike.
4. **Market-neutral returns:** OLS single-index model `r_i = a_i + b_i·r_NIFTY + e_i`. The residuals `e_i` are correlated.
5. **Clustering:** Ward linkage on the correlation distance `d = √(2(1−ρ))` (Mantegna 1999). This is the Euclidean
   distance between standardised return series, so Ward's method is valid. k = 15, to match NSE's 15 sectors one
   for one. The silhouette score plateaus around k = 15–17, and the ARI is stable (0.34–0.39) for k from 12 to 20.
   Average and complete linkage, and raw correlations, are reported in `k_selection.csv`.
6. **Validation:** ARI and NMI against the sector labels, a label-permutation test, a block bootstrap of trading days
   (co-clustering probability for every pair and cluster stability), and classical MDS for the 2-D stock map.
   Cluster names (for example "Private banks") are analyst labels added after the clustering. The algorithm never
   sees the sectors.

## Repository layout

```
project2_nifty50_correlation/
├── src/
│   ├── nse_mcp_client.py        # MCP (Streamable HTTP) client for the NSE servers, with disk cache
│   ├── nifty50_correlation.py   # full pipeline: fetch -> clean -> correlate -> cluster -> validate -> export
│   └── figures.py               # static PNGs for the write-up
├── data/
│   ├── reference/ind_nifty50list.csv
│   ├── raw_cache/               # cached MCP responses (git-ignored, re-creatable)
│   └── processed/               # tidy CSVs (Power BI inputs)
├── powerbi/nifty50_correlation_powerbi.xlsx   # all tables in one workbook, one Excel table per sheet
├── figures/                     # heatmap, dendrogram and Power BI screenshots
└── requirements.txt
```

### Output tables (`data/processed/`)

| File | Grain | Used for |
|---|---|---|
| `summary_kpis.csv` | 1 row | KPI cards |
| `stocks.csv` | 1 row per stock | cluster, sector, beta, R², volatility, nearest neighbour, stability, MDS x/y |
| `clusters.csv` | 1 row per cluster | members, purity, average correlations, bootstrap stability |
| `cluster_sector.csv` | cluster × sector | contingency matrix |
| `sector_cohesion.csv` | 1 row per sector | within- vs cross-sector correlation, clusters spanned |
| `pairs.csv` | 1,225 unique pairs | raw / market-neutral correlation, co-clustering probability |
| `correlation_long.csv` | 50 × 50 × 2 matrices | heatmap (labels are zero-padded to sort in dendrogram order) |
| `k_selection.csv` | matrix × linkage × k | silhouette, ARI and NMI robustness grid |
| `rolling_correlation.csv` | daily | 63-day average correlation, same vs cross sector, NIFTY volatility |
| `prices.csv` | daily × stock | adjusted price index (rebased to 100) and log returns |
| `corporate_actions.csv`, `data_quality_log.csv` | events | audit trail |

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/nifty50_correlation.py               # uses cached MCP responses if present
python src/nifty50_correlation.py --refresh     # re-download everything
python src/nifty50_correlation.py --end 2027-03-31
```

A full run from cache takes about 10 seconds. A fresh download makes roughly 500 MCP calls.

## Power BI dashboard (built in the Power BI web service, no Desktop needed)

![Power BI overview page](figures/powerbi_overview.png)

The report "Which NIFTY 50 Stocks Really Move Together" (semantic model "NIFTY50 Correlation Clusters") has 4 pages:

1. **Overview:** KPI cards, within-sector correlation by NSE sector (raw vs market-neutral), and the cluster table
   sorted by bootstrap stability.
2. **Correlation heatmap:** a 50 × 50 matrix in dendrogram order with a diverging red–grey–blue colour scale, and a slicer
   that switches between Raw and Market-neutral.
3. **Clusters vs sectors:** the MDS stock map coloured by cluster, the cluster × sector count matrix, and the strongest pairs.
4. **Over time:** rolling same- vs cross-sector correlation, and price paths for any cluster chosen in the slicer.

![Power BI clusters vs sectors page](figures/powerbi_clusters_vs_sectors.png)

To rebuild it: the Power BI service no longer imports local Excel files from the workspace *Import* menu.
Use **Create → Excel → Upload file**, pick `powerbi/nifty50_correlation_powerbi.xlsx`, tick the sheet names, then **Transform
data**. Change the `date` columns of `prices` and `rolling_correlation` from whole number to **Date**, then
**Create a report**. Each visual reads from one table, so no relationships are needed.

## Limitations

- **Survivorship:** this is the *current* index membership, applied to the past two years.
- **Index overlap:** the NIFTY 50 contains these stocks, so regressing on it removes part of each heavyweight's own
  co-movement. This affects HDFC Bank, ICICI Bank, Reliance and Infosys most, and is why private banks look loosely
  connected once the market is removed. Using PC1 as the market factor is a robustness check left for a later version.
- Correlation is linear and averaged over two years. Relationships change over time (see the rolling chart).
- Demerger days are set to 0 rather than adjusted. Tata Motors before Oct 2025 is the combined PV + CV company.

*Data: NSE bhavcopy via the NSE MCP servers; constituents and sectors from NSE Indices. For education and research only.*
