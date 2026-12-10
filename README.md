# research-guardrails 1.3.0

Ten unified offline CLI commands (`rg-audit v1.3.0`) audit scientific figures, data leakage, causal design, representation shortcuts, spatial aggregation, manuscript facts, references, claim-to-code AST/config consistency, compiled PDF page layout & crop-zooms, and a 3-panel bidirectional PDF ↔ Code ↔ Findings HTML review workstation.  
十项离线命令覆盖科学插图、数据泄漏、因果设计、表征捷径、空间聚合、稿件事实保真、DOI 核验、论文主张↔代码库 AST/配置一致性对账、合订 PDF 整页排版与 300-DPI 裁剪放大，以及左 PDF 高亮 ↔ 中代码行 ↔ 右卡片三栏交互签批台。

## Quickstart / 快速开始

From the source directory, Python 3.10+ can run the CLI directly. An installed copy provides the equivalent `rg-audit` command. Python 3.10+, NumPy, pandas, and SciPy support the tabular audits. Parquet requires a pandas Parquet engine. Gate-0 and bibliography audits, including DOCX extraction, use the standard library.

在源码目录可直接使用 Python 3.10+ 运行。安装后可用等效的 `rg-audit` 命令。CSV 和空间计算依赖 NumPy、pandas 和 SciPy，Parquet 另需读取引擎。稿件和文献审计仅使用标准库。

```powershell
python -m pip install -e ".[figures]"
rg-audit --help
python -B -m research_guardrails --help
```

Exit codes are `0` for PASS, `1` for a completed audit that found a violation, and `2` for invalid usage or input. Completed audits print JSON to stdout. Put `--json-out report.json` before or after the subcommand to save the same report to disk.

退出码 `0` 表示通过，`1` 表示发现违规，`2` 表示参数或输入错误。审计完成后在标准输出生成 JSON。可使用 `--json-out report.json` 同时保存文件。

### Scientific figures / 科学插图审计 (v1.2.0)

Install the figure readers with `python -m pip install -e ".[figures]"`. Each PDF page supplies text runs, paths, clipping frames, paint order and raster placements. PNGs supply rendered color, whitespace, spatial clusters, edge energy and effective resolution. Quantities that require PDF objects, such as physical font and pen sizes, are reported as null when unavailable.

```powershell
rg-audit fig-audit --figure Fig1.pdf --require-font "Times New Roman" --pure-vector
rg-audit fig-audit --figure Fig1.pdf --figure Fig2.png --target-width-mm 85
rg-audit fig-audit --dir figures --glob "*.pdf" --json-out figure-audit.json
rg-audit fig-audit --variants A.pdf B.pdf C.pdf
rg-audit fig-audit --series Fig1.pdf Fig2.pdf Fig3.pdf --strict
```

Use `--regime auto` (default) or select the intended regime. Each page records the selected route in `detected_regime` and the geometric prediction in `regime_features.auto_regime`, including when an explicit override is used. Labeled containers, geographic labels, raster coverage, clip frames, tags and connected pixel regions supply routing evidence.

| Regime | Rules applied at the intended print size |
|---|---|
| `arch` | Labels can sit inside module boxes. Labels crossing an edge or overlapping another label receive coordinates. Plate aspect outside 0.45–2.8 and connector length above 0.12 pt per square pt produce warnings. Embedded thumbnails have the same DPI floor as other images. |
| `map` | Spatial fills may cover up to 96% of the page. Neatlines are allowed. The audit measures label contrast over local fills and spatial rasters, and lightness reversals along adjacent colorbar swatches or narrow, transversely uniform raster ramps. Use `--allow-diverging-cmap` for an intentional diverging ramp. |
| `chart` | The rendered background-fill ceiling is 50% unless `--allow-filled-bg` is supplied. Data strokes must meet axis weight, grids must be thinner than data, and box borders must be below 2.2 pt. Low-opacity fills and opaque bands covering earlier marks are flagged. Small categorical palettes are compared in Oklab and under full simulated deuteranopia. |
| `composite` | Clip frames, disjoint panel boxes and letter tags locate sub-panels. The default `--max-panel-font-ratio 1.45` applies separately to median tick and body sizes across panels. Aligned tag rows and columns have a 2.5 pt positional tolerance. |

The default print width is **159.2 mm**, with `--width-tol-mm 0.35`. Font sizes, pen weights, alignment distances and effective DPI include the scale from source width to target width. `--no-width-check` skips the native-width gate. The target still defines print scale. A PNG without resolution metadata uses the target width and reports a width warning. `--min-font-pt 6.5` exempts short adjacent super/subscripts. `--require-font` accepts a family substring and checks the embedded font program. Type 3 fonts are flagged. `--pure-vector` requires zero raster images, while the default `--min-raster-dpi 250` checks each placement, including rotated images.

Text contrast uses `--min-oklch-contrast 0.22`, the absolute difference in OKLCH lightness on the estimated local background. PDF text, document properties and XMP metadata are scanned for internal tool names and local filesystem paths unless `--allow-internal-tokens` is supplied.

In variants mode every candidate receives its own hygiene report. The comparison uses observable panel counts and tags, panel-associated labels and numbers, data-path geometry relative to plotting frames, and embedded raster content. A changed label, additional data layer or different raster rendering can require inspection of the plotting source. The report always sets `aesthetic_winner_selection` to `DEFERRED_TO_HUMAN`. In series mode the primary font family must agree and the full spread of representative tick and axis-label sizes, spine weights and native column widths is checked. The default `--max-series-font-drift-pt` is 1.5 and `--max-series-stroke-drift-pt` is 0.35.

The six `channels` expose measurements for color, clarity, relative size, transparency, stroke width and layout. Each `repair_actions` entry identifies its channel, code, severity, 1-based page, offending elements, measured value, target and code-level fix hint. The `bbox_pt` is in unrotated **source** page points from the upper left, rounded to two decimals. Document-wide findings use the page box. Set-level actions also identify the file. Stroke roles, local backgrounds and panel membership are inferred from visible geometry. A completed audit exits 0 with zero errors, or 1 with errors or strict-mode warnings. Input errors exit 2.

```python
from research_guardrails import audit_figure, audit_figure_set

page_report = audit_figure("Fig2.pdf", regime="map", min_raster_dpi=300)
series_report = audit_figure_set(["Fig1.pdf", "Fig2.pdf"], mode="series")
```

### Leakage / 数据泄漏

```powershell
rg-audit --json-out split-audit.json leakage --data splits.parquet --split-col split --group-col site_id --time-col start_ts --horizon-hours 24 --embargo-hours 12 --max-target-ts-col max_target_ts --lat-col lat --lon-col lon --min-buffer-km 5
rg-audit leakage --data splits.csv --split-col split --target-col y --pipeline pipeline.py:predict
rg-audit leakage --check-selector-csv splits.csv --target-col y --split-col split
```

The firewall compares train with both val and test. Timestamps accept ISO-style dates or numeric Unix seconds. Naive timestamps are interpreted as UTC. The final target timestamp plus embargo must meet the next applicable cutoff, including val-to-test when both splits exist. The Haversine buffer checks every evaluation point against every training point in bounded chunks.

标签扰动检查依次比较原始、取反、反序、全零和全为 `1e6` 的测试标签。训练数据、训练标签和测试特征保持一致。可返回预测数组，也可返回包含训练及测试预测或路由结果的映射。演示适配器用训练标签均值生成预测。`--pipeline` 支持 `file.py:callable` 和 `module:callable`，会执行指定的 Python 代码。

```python
import numpy as np
from research_guardrails.leakage import assert_label_flip_invariance, audit_split

split = audit_split("splits.csv", split_col="split", group_col="site_id")

def predict(X_train, y_train, X_test, y_test):
    return {"test_predictions": np.full(len(X_test), np.mean(y_train))}

result = assert_label_flip_invariance(predict, [[1], [2]], [3, 4], [[5], [6]], [7, 8])
assert result["max_abs_diff"] == 0.0
```

On a change, the Python assertion raises `LabelFlipError`, a subclass of `AssertionError` with the JSON-ready report on `.report`.

### Spatial aggregation / 空间聚合不确定性

```powershell
rg-audit spatial-agg --data residuals.parquet --lat-col lat --lon-col lon --residual-col error --block-col region --unit-area-ha 0.1 --scales-ha 1,10,100,1000 --max-lag-km 1000 --n-bins 20 --model auto --sample-fraction 0.2 --max-false-precision-ratio 10
```

Use `--y-true obs --y-pred pred` to compute residuals as `pred − obs`. The default block definition is a 2° grid. The row-weighted ANOVA reports `total_mse = within_block_var + systematic_bias_sq`, up to floating-point rounding. The unbiased systematic estimate subtracts `k/n` times the pooled within-block variance from squared block means, assuming a common within-block variance. Aggregation uses the estimate clipped at zero. With no within-block degrees of freedom, the report identifies the unavailable floor.

经验半变异函数使用所有符合距离上限的点对，每个距离箱的拟合权重为点对数，至少需要三个非空箱。默认按加权残差平方和选择球状或指数模型。指数模型的 `range_km` 是相关性衰减到 `1/e` 的尺度。

For area `A`, quadrature averages the fitted correlation over pairs of uniform points in a square with side `sqrt(A/100)` km. With `N = max(1, A / unit_area_ha)`, the mean variance is `floor + partial_sill × mean_correlation + (1 − sample_fraction) × nugget / N`. The IID baseline is `(floor + partial_sill + nugget) / N`. Total SE multiplies mean SE by `N`, treating residuals as additive unit errors. The threshold applies to `false_precision_var_ratio`. The report also gives `false_precision_se_ratio`, its square root. With zero variance in both models, both ratios are reported as `1`.

每个面积同时输出均值与总量标准误，以及协方差模型相对于 IID 基准的方差比和标准误比。Cochran 有限总体修正只作用于块金项。若方差比超过设定阈值，命令返回 `1`。

```python
from research_guardrails.spatial_agg import audit_spatial_aggregation

result = audit_spatial_aggregation(
    "residuals.parquet", lat_col="lat", lon_col="lon", residual_col="error",
    block_col="region", scales_ha=[1, 100, 1000], max_false_precision_ratio=10,
)
```

### Coordinate duplicates and fold assignments / 坐标重复与跨折冲突

```powershell
rg-audit leakage --data plots.csv --fold-col country --group-col siteID --lat-col lat --lon-col lon --coord-dedup-meters 50
rg-audit leakage --data assignments.csv --fold-col fold --group-col spatial_block
```

The coordinate check compares every unordered pair across different partition values, including val versus test in a named split. The inclusive radius is in meters. `--chunk-size` bounds the Haversine distance blocks. `cross_split_duplicate_rows` counts distinct affected rows and `unique_duplicate_clusters` counts connected components of qualifying edges. Up to ten sample pairs identify zero-based input row positions. `missed_by_group_col` counts edges with different group IDs and is null if group IDs were omitted.

`--fold-col` accepts arbitrary partition IDs. With `--group-col`, the report lists groups assigned to multiple folds. Ordered temporal checks and train-to-evaluation minimum buffers use `--split-col`. Existing split reports retain their v1.0.0 structure when the new options are omitted.

### Causal hygiene / 因果设计

```powershell
rg-audit causal-hygiene --data reserves.csv --event-time-col designation --stratifier-time-col pressure_year
rg-audit causal-hygiene --data surveys.parquet --survey-time-col survey_year --feature-year 2020 --strict-window-years 2 --sensor-break-year 2022
rg-audit causal-hygiene --data prices.csv --distance-col park_m --near-threshold 300 --ref-min 1000 --ref-max 5000 --cluster-col city_id --decay-scale 300
```

Enable any combination of checks on one input. Each uses its own complete cases across the selected columns and reports the denominator. Empty samples, malformed values and infinite measurements are input errors. Numeric times represent calendar years. ISO dates and datetimes use UTC and the fraction of the actual calendar year elapsed. Use integer survey years when reproducing a year-resolution study.

| Check | Quantity and decision |
| --- | --- |
| Pre-treatment stratifier | Supply `--event-time-col` and either `--stratifier-time-col` or `--stratifier-year`. Positive lag means the stratifier postdates treatment. The default fails any same-period or later row. `--allow-same-period` tests only the later share. `--max-post-treatment-share` sets the permitted share, with equality passing. |
| Vintage gap | Supply `--survey-time-col` and either `--feature-time-col` or `--feature-year`. Positive gap means lookahead. With neither limit specified, both gates apply: median absolute gap at most `--strict-window-years` (default 2) and zero lookahead share. Supplying either limit activates only the supplied limits. JSON gives both effective limits. A sensor break counts endpoints on opposite sides of the first new-sensor year, with equality on the new side. `--survey-end-time-col` uses the start/end survey interval for the break count. Gap statistics continue to use survey start. |
| Distance support | The near and reference bounds are inclusive. Either reference bound can be open. Minimum near and reference counts default to 1. With a cluster column, dose is raw distance or `exp(-distance / decay_scale)`. The check demeans dose within each cluster and sums squared deviations. At least 2 clusters must exceed energy `1e-12` and the largest cluster may contribute at most 50%. Use `--min-informative-clusters` and `--max-top-cluster-energy-share` to change these gates. Zero total energy gives a null share. |

### Representation and frozen targets / 表征与冻结标签

```powershell
rg-audit repr-audit --data replay.csv --group-col siteID --y-true observed_packing --y-pred predicted_packing --physical-col wood_density --max-between-cov-share 0.9 --require-positive-physical-r
rg-audit repr-audit --data occurrences.csv --fold-col fold --site-col site --taxon-col taxon --cell-col grid --narrow-max-cells 2 --deficit-threshold 0.25
rg-audit repr-audit --data targets.csv --fold-col fold --threshold-col richness --quantile-cutoff 0.5 --max-label-flip-rate 0.05
```

The two checks can run together. For shortcut decomposition, all metrics use the same complete rows. `between_group_r2` weights each group mean equally. `between_group_r2_weighted` weights it by row count. Within-group predictive R² uses group-demeaned targets and predictions. With no explicit gates, the audit requires a defined within-group R² of at least zero and, when physical measurements are supplied, flags a between-group share above 0.90. The 0.90 threshold is a configurable screening convention. An explicit gate replaces these defaults. Combine `--min-within-r2`, `--max-between-cov-share`, `--require-positive-physical-r`, and `--require-same-physical-sign` as needed.

Physical covariance uses population denominators and group-size weights for both components. The between-group correlation uses the same weights. The signed between/total share can exceed one or be negative. An absolute total covariance at or below `1e-12` gives a null share and skips the share gate. Undefined R² and correlations are JSON null. A required within-group R² or physical correlation must be defined to pass.

For occupancy labels, each site belongs to one fold. Occupancy counts distinct cells per taxon. Each site counts each taxon once. A deficit means its narrow-taxon share is strictly below the threshold. Each held-out site uses the catalogue obtained by removing its entire fold. Unseen taxa are excluded from the share and a site with no known taxa is unclassifiable. Flips use classifiable sites as the denominator. The unclassifiable fraction uses all sites. Either rate exceeding `--max-label-flip-rate` (default 0.05) fails.

For continuous targets, both catalogues use the inclusive label `value >= quantile` with linear quantile interpolation. Each fold reports its training cutoff, signed drift from the full cutoff, and held-out flips. Rows with missing requested fields are omitted from each catalogue check. All new audit functions are importable from `research_guardrails` and accept a DataFrame or table path.

### Gate-0 / 事实保真

```powershell
rg-audit gate0 --source manuscript.docx --candidate revision.docx
rg-audit gate0 --source manuscript.md --candidate abstract.md --subset-mode
```

Strict mode requires matching fact multisets. Subset mode lets an abstract omit source facts and requires each extracted candidate fact, including repeated occurrences, to be present in the source. Checks cover exact Decimal values, negative signs, statistical comparisons, confidence intervals, `±`, bound units, and numeric or author–year citations. DOCX reads the main document XML, including Word and OMML math text. The comparison operates on extracted facts, so attribution in surrounding prose still depends on the text.

严格模式要求提取的事实及其出现次数一致。子集模式允许摘要省略事实，但每条保留事实都须在原文出现。支持中英文单位、负号、统计不等式和引用。

```python
from research_guardrails.gate0 import audit_gate0, compare_texts

result = audit_gate0("manuscript.md", "abstract.md", subset_mode=True)
assert not compare_texts("β = −0.337", "β = +0.337")["passed"]
```

### Bibliography / 文献审计

```powershell
rg-audit bib-audit --input references.bib --manuscript manuscript.tex --offline
rg-audit bib-audit --input references.bib --cache doi-cache.json
rg-audit bib-audit --doi 10.1126/science.aee0747 --doi 10.5281/zenodo.10823314
```

Offline mode checks DOI syntax, duplicates, and requested citation parity without using the network or cache. With a manuscript, missing, uncited, and ambiguous citations are reported. Live mode queries Crossref, DataCite, and the DOI Handle service using a 15-second timeout per attempt. A cached successful resolution can be reused. For `.bib` entries, supplied publication years and first-author surnames are checked against bibliographic metadata. The year tolerance is ±1 year.

离线模式检查格式、重复 DOI 和引用对应关系。在线模式查询注册机构，并核对 `.bib` 的发表年份和第一作者姓氏。若 DOI 已注册，但缺少核对所需的元数据，报告会标明缺少哪一项。

```python
from research_guardrails.bib_audit import audit_bibliography

result = audit_bibliography("references.bib", manuscript="manuscript.tex", offline=True)
```

## Verification / 验证

```powershell
& $python -B -m pytest -q --basetemp .pytest-work
& $python -B examples/run_real_workspace_smoke.py
& $python -B examples/run_real_workspace_smoke.py --live
& $python -B examples/run_real_workspace_smoke_v110.py
& $python -B examples/run_real_workspace_fig_audit_v120.py
```

The test command requires an available pytest installation. Use a dedicated `--basetemp` directory since pytest clears it before the run. The real-workspace smoke test uses a Paper 3f bibliography and abstract plus Paper 11 map predictions. It writes `VERIFICATION_RECEIPT.json` beside this README and compares SHA-256 before and after for each external input. `--live` adds one Crossref and one DataCite lookup. The receipt also records the LaTeX citation-parity finding separately from the smoke checks.

实测脚本读取真实工作区输入，并在本目录保存验证回执。回执包含每个外部输入的前后 SHA-256、各项检查结果和 LaTeX 引用对应诊断。

The offline v1.1 smoke script records each audit and the before/after SHA-256 of every external input in `VERIFICATION_RECEIPT_v110.json`. A reproduced violation has audit status FAIL and smoke verification true. The four checks cover rubber-stand aliases, metro park-distance support, NEON wood-density covariance, and PREDICTS survey timing. The metro receipt includes both the guard's city-demeaned dose share and the historical housing regression's control-adjusted share. An unavailable optional PREDICTS input is identified as skipped in the receipt.

The v1.2 figure smoke script runs the installed Conda launcher on PDF and PNG inputs from the discovery funnel, Paper 6 and Paper 11. It exercises all four regimes, the three-variant comparison and a three-figure series. VERIFICATION_RECEIPT_v120.json records each exit code, finding counts and sample repair coordinates. Its before/after inventories compare filenames, SHA-256, byte sizes and modification times across all three external figure directories and the reference feature script.
### Pre-Submission Claim-to-Code AST Parity, PDF Page Layout & 3-Panel Review Workstation / 投前主张↔代码对账、整页版式与三栏交互签批台 (v1.3.0)

Zero paid OCR or cloud APIs are required: Python `ast`, `tomllib`/`json`, and `PyMuPDF` run 100% locally.

```powershell
# 8. Extract explicit/implicit/cross-ref claims (100% ID coverage) & verify against codebase AST + YAML/JSON/TOML configs:
rg-audit claim-code --manuscript Main_Manuscript.md --repo .\repo_tree --code-index-out code_index.json --json-out claim_code.json

# 9. Audit compiled multi-page manuscript PDF pagination/detached captions & export 300-DPI figure/defect zoom crops:
rg-audit page-audit --pdf Preprint_v2_1.pdf --crop-dir page_crops --crop-dpi 300 --json-out page_audit.json

# 10. Build offline zero-CDN 3-panel bidirectional HTML workstation (PDF Highlights <-> Code Viewer <-> WHERE/WHY/HOW Cards):
rg-audit review-ui --pdf Preprint_v2_1.pdf --manuscript Main_Manuscript.md --repo .\repo_tree --out-dir review_ui
```
