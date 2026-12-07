---
name: research-guardrails
description: Run automated local meta-research quality gates via the unified `rg-audit` CLI (`research-guardrails v1.2.0`): (1) `fig-audit` for 4-regime (`arch`, `map`, `chart`, `composite`) × 6-channel print-scale scientific figure scene-graph linting, coordinate-level `repair_actions`, multi-variant parity (`DEFERRED_TO_HUMAN`), and manuscript `--series` style-drift locks, (2) `leakage` for test-label-flip 0-drift invariance, spatial/temporal/group embargo firewalls, and cross-fold physical coordinate deduplication (`--coord-dedup-meters`, `--fold-col`), (3) `causal-hygiene` for pre-treatment stratification/collider guards, feature-survey vintage-gap & sensor-break audits, and exposure distance support & cluster dose concentration checks, (4) `repr-audit` for between- vs. within-group shortcut covariance decomposition and training-fold frozen catalogue/threshold target stability, (5) `spatial-agg` for Haversine residual semivariograms, Cochran FPC, and covariance-aware area false-precision ratios, (6) `gate0` for exact bilingual Decimal/negative-sign/inequality/unit/citation conservation across .md/.tex/.docx, and (7) `bib-audit` for live Crossref/DataCite HTTP-200 DOI resolution and manuscript citation-key parity.
---

# Research Guardrails (`rg-audit v1.2.0`)

Executable path (Windows):
```powershell
$RG = "<workspace_path>"
```
Source & Python API: `.\` (`research_guardrails.{fig_audit,leakage,causal_hygiene,repr_audit,spatial_agg,gate0,bib_audit}`).
Exit codes: `0` = PASS, `1` = audit violation detected, `2` = invalid CLI input. Add `--json-out <report.json>` before or after the subcommand to persist full structured receipts.

## 0. `fig-audit` — 4-Regime × 6-Channel Scientific Figure Scene-Graph Linter & Series Style Lock (`v1.2.0`)
Audits compiled `.pdf` (vector+raster scene graph) and `.png` figures at intended 1:1 print scale (`--target-width-mm 159.2` default) across `arch` (ML/control architecture), `map` (GIS cartography), `chart` (statistical plots), and `composite` (multi-panel plates), emitting coordinate-level `repair_actions[]` (`bbox_pt`, offending strings, measured vs. target, and code fix hint):
```powershell
# Single figure (pure-vector chart or map/arch with >=300 DPI rasters):
& $RG fig-audit --figure Fig1.pdf --regime auto --require-font "Times New Roman" --pure-vector
& $RG fig-audit --figure Fig2_Map.pdf --regime map --require-font "Times New Roman" --min-raster-dpi 300

# Multi-variant human-selection hygiene check (always sets aesthetic_winner_selection = DEFERRED_TO_HUMAN):
& $RG fig-audit --variants Fig1_A.pdf Fig1_B.pdf Fig1_C.pdf --require-font "Times New Roman"

# Manuscript-wide cross-figure consistency lock (catches font-family, tick/label pt, spine weight & width drift):
& $RG fig-audit --series Fig1.pdf Fig2.pdf Fig3.pdf Fig4.pdf --require-font "Times New Roman" --strict
```
Or in Python: `from research_guardrails import audit_figure, audit_figure_set`.

## 1. `leakage` — Test-Label-Flip Invariance, Spatio-Temporal/Group Firewall & Physical Coordinate Dedup
- **Tabular split / horizon / Haversine buffer firewall**:
  ```powershell
  & $RG --json-out split_audit.json leakage --data splits.parquet --split-col split --group-col site_id --time-col start_ts --horizon-hours 72 --embargo-hours 12 --lat-col lat --lon-col lon --min-buffer-km 15
  ```
- **Cross-fold physical coordinate deduplication & conflicting fold assignments** (catches identical physical stands/plots crossing folds under renamed country/site labels, e.g., `China` vs `China_XSBN`):
  ```powershell
  & $RG leakage --data plots.csv --fold-col country --group-col siteID --lat-col lat --lon-col lon --coord-dedup-meters 50
  & $RG leakage --data assignments.csv --fold-col fold --group-col spatial_block
  ```
- **Test-label-flip `0.0`-drift check** (perturbs `y_test` across sign-flip, reversal, zero, and `+1e6` outlier while asserting `max_abs_diff == 0.0` on test predictions/routing):
  ```powershell
  & $RG leakage --data splits.csv --split-col split --target-col y --pipeline my_pipeline.py:predict
  ```
  Or in Python tests: `from research_guardrails.leakage import assert_label_flip_invariance, audit_split`.

## 2. `causal-hygiene` — Pre-Treatment Stratifier, Vintage-Gap / Sensor-Break & Distance Support Guards
Enable any combination of checks on one table:
- **Pre-treatment stratification / collider guard** (fails when a grouping/stratifier epoch postdates or equals treatment event time unless `--allow-same-period` / `--max-post-treatment-share` set):
  ```powershell
  & $RG causal-hygiene --data reserves.csv --event-time-col designation_yr --stratifier-time-col pressure_year
  ```
- **Feature–survey vintage-gap & sensor-break audit** (flags retrospective lookahead and median `|feature_year - survey_year| > strict_window_years`, plus transitions straddling `--sensor-break-year`, e.g., `2022` Sentinel-1B):
  ```powershell
  & $RG causal-hygiene --data surveys.parquet --survey-time-col survey_year --feature-year 2020 --strict-window-years 2 --sensor-break-year 2022
  ```
- **Distance support & single-cluster dose concentration guard** (flags zero `< near_threshold` support, missing reference ring support, `<2` informative clusters, or top-cluster demeaned dose energy `> 50%`):
  ```powershell
  & $RG causal-hygiene --data prices.parquet --distance-col dist_park_m --near-threshold 300 --ref-min 1000 --ref-max 5000 --cluster-col city_id --decay-scale 300
  ```

## 3. `repr-audit` — Between/Within Shortcut Decomposition & Frozen Training-Catalogue Target Stability
- **Between- vs. within-group shortcut & physical-purity covariance audit** (exact Law of Total Covariance `Cov(pred, phys) = Cov_between + Cov_within`, pooled vs. within-group $R^2$, flagging macro-biome shortcuts `between_cov_share > 0.90` or inverted physical sign):
  ```powershell
  & $RG repr-audit --data oof_preds.csv --group-col siteID --y-true obs --y-pred pred --physical-col wood_density --max-between-cov-share 0.90 --require-positive-physical-r
  ```
- **Training-fold frozen catalogue / threshold target stability** (recomputes narrow-range occupancy labels or continuous quantile cutoffs strictly inside each outer training fold and reports unseen-taxon / label-flip rates):
  ```powershell
  # Site-by-taxon occupancy catalogue mode:
  & $RG repr-audit --data occurrences.csv --fold-col fold --site-col site_id --taxon-col taxon --cell-col grid_1deg --narrow-max-cells 2 --deficit-threshold 0.25 --max-label-flip-rate 0.05
  # Continuous quantile/threshold cutoff mode:
  & $RG repr-audit --data targets.csv --fold-col fold --threshold-col habitat_cover --quantile-cutoff 0.25 --max-label-flip-rate 0.05
  ```

## 4. `spatial-agg` — Spatial Residual Covariance & False-Precision Ratio
- Fits empirical Haversine semivariograms (Spherical / Exponential), performs exact within- vs. between-block ANOVA MSE decomposition, and computes covariance-aware SE vs. naive `1/N` i.i.d. SE (`false_precision_var_ratio`, Cochran FPC on nugget) across target project/jurisdiction scales (`ha`):
  ```powershell
  & $RG --json-out spatial_audit.json spatial-agg --data oof_preds.parquet --lat-col lat --lon-col lon --y-true y_obs --y-pred y_hat --unit-area-ha 0.1 --scales-ha 10,100,1000,10000,100000
  ```

## 5. `gate0` — Bilingual Fact, Negative-Sign, Unit & Citation Conservation
- Compares `.md`, `.txt`, `.tex`, or `.docx` (including native Word `<w:t>` and OMML `<m:t>` math) using exact `Decimal` multisets:
  ```powershell
  # Full manuscript revision (strict multiset conservation):
  & $RG gate0 --source draft_v1.docx --candidate draft_v2.docx
  # Executive summary / abstract (subset mode: zero hallucinated numbers, 100% sign fidelity):
  & $RG gate0 --source manuscript.md --candidate abstract.md --subset-mode
  ```

## 6. `bib-audit` — Live Crossref / DataCite HTTP-200 & Citation-Key Parity
- Audits `.bib`, `.tex`, `.md`, `.json`, or `.docx` references for syntax, duplicate DOIs, uncited/missing keys against `--manuscript`, and live Crossref/DataCite metadata (`±1` yr & first-author surname check):
  ```powershell
  & $RG --json-out bib_audit.json bib-audit --input refs.bib --manuscript main.tex --cache doi_cache.json
  ```
