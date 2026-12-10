---
name: research-guardrails
description: Run automated local meta-research & pre-submission quality gates via the unified `rg-audit` CLI (`research-guardrails v1.3.0`, 10 subcommands, zero external APIs): (1) `fig-audit` for 4-regime (`arch`, `map`, `chart`, `composite`) × 6-channel print-scale scientific figure scene-graph linting, coordinate-level `repair_actions`, multi-variant parity (`DEFERRED_TO_HUMAN`), and manuscript `--series` style-drift locks, (2) `leakage` for test-label-flip 0-drift invariance, spatial/temporal/group embargo firewalls, and cross-fold physical coordinate deduplication (`--coord-dedup-meters`, `--fold-col`), (3) `causal-hygiene` for pre-treatment stratification/collider guards, feature-survey vintage-gap & sensor-break audits, and exposure distance support & cluster dose concentration checks, (4) `repr-audit` for between- vs. within-group shortcut covariance decomposition and training-fold frozen catalogue/threshold target stability, (5) `spatial-agg` for Haversine residual semivariograms, Cochran FPC, and covariance-aware area false-precision ratios, (6) `gate0` for exact bilingual Decimal/negative-sign/inequality/unit/citation conservation across .md/.tex/.docx, (7) `bib-audit` for live Crossref/DataCite HTTP-200 DOI resolution and manuscript citation-key parity, (8) `claim-code` for explicit/implicit claim extraction, Abstract-vs-Table cross-reference checks, Method-Ablation gap scanning, 100% Claim-ID coverage, and Python AST/YAML/JSON/TOML codebase parameter parity, (9) `page-audit` for compiled multi-page PDF layout, detached captions, orphan headings, and 300-DPI figure/defect crop-zoom PNG export, and (10) `review-ui` for an offline 3-panel bidirectional `PDF Highlights <-> Code Viewer (file:line) <-> WHERE/WHY/HOW Cards` HTML human sign-off workstation.
---

# Research Guardrails (`rg-audit v1.3.0`)

Executable path (Windows):
```powershell
$RG = "D:\anaconda3\envs\ecosystem-services-scenarios\Scripts\rg-audit.exe"
```
Source & Python API: `D:\汇报展示\research_guardrails_cli\` (`research_guardrails.{fig_audit,leakage,causal_hygiene,repr_audit,spatial_agg,gate0,bib_audit,code_claim_audit,page_layout_audit,review_workstation}`).
Exit codes: `0` = PASS, `1` = audit violation detected, `2` = invalid CLI input. Add `--json-out <report.json>` before or after any subcommand to persist full structured receipts.

## 0. `fig-audit` — 4-Regime × 6-Channel Scientific Figure Scene-Graph Linter & Series Style Lock
Audits compiled `.pdf` (vector+raster scene graph) and `.png` figures at intended 1:1 print scale (`--target-width-mm 159.2` default) across `arch`, `map`, `chart`, and `composite`, emitting coordinate-level `repair_actions[]`:
```powershell
& $RG fig-audit --figure Fig1.pdf --regime auto --require-font "Times New Roman" --pure-vector
& $RG fig-audit --figure Fig2_Map.pdf --regime map --require-font "Times New Roman" --min-raster-dpi 300
& $RG fig-audit --variants Fig1_A.pdf Fig1_B.pdf Fig1_C.pdf --require-font "Times New Roman"
& $RG fig-audit --series Fig1.pdf Fig2.pdf Fig3.pdf Fig4.pdf --require-font "Times New Roman" --strict
```

## 1. `leakage` — Test-Label-Flip Invariance, Spatio-Temporal/Group Firewall & Physical Coordinate Dedup
```powershell
& $RG --json-out split_audit.json leakage --data splits.parquet --split-col split --group-col site_id --time-col start_ts --horizon-hours 72 --embargo-hours 12 --lat-col lat --lon-col lon --min-buffer-km 15
& $RG leakage --data plots.csv --fold-col country --group-col siteID --lat-col lat --lon-col lon --coord-dedup-meters 50
& $RG leakage --data splits.csv --split-col split --target-col y --pipeline my_pipeline.py:predict
```

## 2. `causal-hygiene` — Pre-Treatment Stratifier, Vintage-Gap / Sensor-Break & Distance Support Guards
```powershell
& $RG causal-hygiene --data reserves.csv --event-time-col designation_yr --stratifier-time-col pressure_year
& $RG causal-hygiene --data surveys.parquet --survey-time-col survey_year --feature-year 2020 --strict-window-years 2 --sensor-break-year 2022
& $RG causal-hygiene --data prices.parquet --distance-col dist_park_m --near-threshold 300 --ref-min 1000 --ref-max 5000 --cluster-col city_id --decay-scale 300
```

## 3. `repr-audit` — Between/Within Shortcut Decomposition & Frozen Training-Catalogue Target Stability
```powershell
& $RG repr-audit --data oof_preds.csv --group-col siteID --y-true obs --y-pred pred --physical-col wood_density --max-between-cov-share 0.90 --require-positive-physical-r
& $RG repr-audit --data occurrences.csv --fold-col fold --site-col site_id --taxon-col taxon --cell-col grid_1deg --narrow-max-cells 2 --deficit-threshold 0.25 --max-label-flip-rate 0.05
```

## 4. `spatial-agg` — Spatial Residual Covariance & False-Precision Ratio
```powershell
& $RG --json-out spatial_audit.json spatial-agg --data oof_preds.parquet --lat-col lat --lon-col lon --y-true y_obs --y-pred y_hat --unit-area-ha 0.1 --scales-ha 10,100,1000,10000,100000
```

## 5. `gate0` — Bilingual Fact, Negative-Sign, Unit & Citation Conservation
```powershell
& $RG gate0 --source draft_v1.docx --candidate draft_v2.docx
& $RG gate0 --source manuscript.md --candidate abstract.md --subset-mode
```

## 6. `bib-audit` — Live Crossref / DataCite HTTP-200 & Citation-Key Parity
```powershell
& $RG --json-out bib_audit.json bib-audit --input refs.bib --manuscript main.tex --cache doi_cache.json
```

## 7. `claim-code` — Atomic Explicit/Implicit Claim Inventory & Codebase AST / Config Consistency (`v1.3.0`)
Extracts verifiable claims from `.md`, `.tex`, `.docx`, `.txt`, or `.pdf` manuscripts (zero cloud OCR APIs), enforces the **100% Claim-ID Coverage Rule** (zero silent skips), checks Abstract numbers against Results/Tables, scans for Method–Ablation gaps & unbounded scope overclaims, and cross-checks hyperparameters, seeds, bootstrap iterations, fold counts, spatial buffers, optimizers, and script names against Python `ast` defaults/constants and `.yaml/.json/.toml/.ini` configs in `--repo`:
```powershell
& $RG claim-code --manuscript Main_Manuscript.md --repo .\repo_tree --code-index-out work\code_index.json --json-out work\claim_code.json
# Merge optional external/LLM-extracted claims JSON under strict 100% ID coverage:
& $RG claim-code --manuscript Main_Manuscript.docx --repo .\repo_tree --claims-json work\extra_claims.json --strict
```

## 8. `page-audit` — Compiled Multi-Page PDF Layout, Detached Captions & 300-DPI Crop-Zoom (`v1.3.0`)
Audits the compiled full-manuscript PDF after individual figures pass `fig-audit`: detects text/artwork margin overflow or page-edge clipping (`error`), cross-page detached figure captions (`warning`), section headings stranded at page bottoms (`warning`), widow stub lines, tiny `< 5.5 pt` spans, and sparse float-deferral gaps, while exporting crisp **300-DPI cropped PNGs** of every visual plate and defect region into `--crop-dir` so visual inspection never relies on low-res thumbnails:
```powershell
& $RG page-audit --pdf Preprint_v2_1.pdf --crop-dir work\page_crops --crop-dpi 300 --json-out work\page_audit.json
```

## 9. `review-ui` — Offline 3-Panel Bidirectional `PDF ↔ Code ↔ Findings` HTML Sign-Off Workstation (`v1.3.0`)
Generates a zero-CDN, `file://`-ready interactive HTML review workstation combining **Left Panel** (PDF pages with PyMuPDF column-aware quote bounding-box highlights + `Shift+Drag` custom annotations), **Middle Panel** (searchable repository tree & line-highlighted code viewer wired to `file.py:line-end` badges), and **Right Panel** (`WHERE / WHY / HOW` cards with SVG summary donut, status/gate filters, non-destructive human `✓ / ✗ / ?` checkmarks in `localStorage`, and 1-click `Export Sign-Off JSON`). If `--report` is omitted, it automatically runs `claim-code` + `page-audit` in one command; pass `--report` (repeatable) to also overlay `HoloCadence-1D`, `fig-audit`, `gate0`, or `bib-audit` JSONs:
```powershell
# One-command automatic full review workstation (runs claim-code + page-audit + PDF quote locator):
& $RG review-ui --pdf Preprint_v2_1.pdf --manuscript Main_Manuscript.md --repo .\repo_tree --out-dir work\review_ui

# Or merge pre-computed multi-gate & HoloCadence-1D JSON reports onto the PDF + Codebase:
& $RG review-ui --pdf Preprint_v2_1.pdf --repo .\repo_tree --report work\claim_code.json --report work\page_audit.json --report work\holocadence_scan.json --out-dir work\review_ui
```
