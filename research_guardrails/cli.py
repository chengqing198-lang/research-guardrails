"""Unified command line for the research guardrails."""

import argparse
import json
from pathlib import Path
import sys

from . import __version__
from ._io import AuditInputError, distinct_output, json_text, write_json


def _check_options(parser, name, *, columns=(), numbers=(), counts=(), flags=()):
    group = parser.add_argument_group(name.replace("_", " "))
    for names, options in ((columns, {}), (numbers, {"type": float}), (counts, {"type": int}),
                           (flags, {"action": "store_true"})):
        for key in names:
            group.add_argument("--" + key.replace("_", "-"), default=argparse.SUPPRESS, **options)
    return name, (*columns, *numbers, *counts, *flags)


def _parser():
    parser = argparse.ArgumentParser(prog="rg-audit", description="Audit research splits, scale, manuscript facts, and DOIs.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--json-out", type=Path, help="also write the audit report to this JSON file")
    commands = parser.add_subparsers(dest="command", required=True)

    leakage = commands.add_parser("leakage", help="audit holdout splits or test-label invariance")
    tables = leakage.add_mutually_exclusive_group(required=True)
    tables.add_argument("--data", type=Path, help="CSV or Parquet input")
    tables.add_argument("--check-selector-csv", type=Path, help="labeled split table for the selector demo or a custom pipeline")
    partition = leakage.add_mutually_exclusive_group()
    partition.add_argument("--split-col")
    partition.add_argument("--fold-col", help="arbitrary fold IDs for group and coordinate checks")
    leakage.add_argument("--group-col")
    leakage.add_argument("--time-col")
    leakage.add_argument("--horizon-hours", type=float, default=0)
    leakage.add_argument("--embargo-hours", type=float, default=0)
    leakage.add_argument("--max-target-ts-col", "--max-target-col", help="column holding each sequence's final target timestamp")
    leakage.add_argument("--lat-col")
    leakage.add_argument("--lon-col")
    leakage.add_argument("--min-buffer-km", type=float)
    leakage.add_argument("--coord-dedup-meters", type=float, help="inclusive cross-partition duplicate radius in meters")
    leakage.add_argument("--chunk-size", type=int, default=512)
    leakage.add_argument("--pipeline", help="trusted Python file.py:callable or module:callable")
    leakage.add_argument("--target-col", help="numeric label column for test-label invariance")

    spatial = commands.add_parser("spatial-agg", help="estimate covariance-aware project uncertainty")
    spatial.add_argument("--data", required=True, type=Path)
    spatial.add_argument("--lat-col", required=True)
    spatial.add_argument("--lon-col", required=True)
    spatial.add_argument("--y-true")
    spatial.add_argument("--y-pred")
    spatial.add_argument("--residual-col")
    blocks = spatial.add_mutually_exclusive_group()
    blocks.add_argument("--block-col")
    blocks.add_argument("--grid-deg", type=float, default=2.0)
    spatial.add_argument("--unit-area-ha", type=float, default=0.1)
    spatial.add_argument("--scales-ha", default="1,10,100,1000,10000,100000,1000000")
    spatial.add_argument("--max-lag-km", type=float, default=2000)
    spatial.add_argument("--n-bins", type=int, default=20)
    spatial.add_argument("--model", choices=("auto", "spherical", "exponential"), default="auto")
    spatial.add_argument("--sample-fraction", type=float, default=0, help="Cochran sampling fraction for the nugget")
    spatial.add_argument("--max-false-precision-ratio", type=float, help="fail when Var_cov / Var_iid exceeds this value")
    spatial.add_argument("--chunk-size", type=int, default=512)

    gate = commands.add_parser("gate0", help="verify exact numerical and citation conservation")
    gate.add_argument("--source", required=True, type=Path)
    gate.add_argument("--candidate", required=True, type=Path)
    gate.add_argument("--subset-mode", action="store_true")

    bib = commands.add_parser("bib-audit", help="verify DOIs and bibliography citation parity")
    bib.add_argument("--input", type=Path)
    bib.add_argument("--doi", action="append", default=[])
    bib.add_argument("--manuscript", type=Path)
    bib.add_argument("--offline", action="store_true")
    bib.add_argument("--cache", type=Path)

    causal = commands.add_parser("causal-hygiene", help="audit stratification timing, feature vintage, and distance support")
    causal.add_argument("--data", required=True, type=Path)
    causal.set_defaults(check_options=[
        _check_options(causal, "pretreatment_stratifier", columns=("event_time_col", "stratifier_time_col"),
                       numbers=("stratifier_year", "max_post_treatment_share"), flags=("allow_same_period",)),
        _check_options(causal, "vintage_gap", columns=("survey_time_col", "feature_time_col", "survey_end_time_col"),
                       numbers=("feature_year", "strict_window_years", "sensor_break_year", "max_median_abs_gap_years",
                                "max_lookahead_share")),
        _check_options(causal, "distance_support", columns=("distance_col", "cluster_col"),
                       numbers=("near_threshold", "ref_min", "ref_max", "decay_scale", "max_top_cluster_energy_share"),
                       counts=("min_near_count", "min_ref_count", "min_informative_clusters")),
    ])
    representation = commands.add_parser("repr-audit", help="audit group shortcuts and training-frozen target labels")
    representation.add_argument("--data", required=True, type=Path)
    representation.set_defaults(check_options=[
        _check_options(representation, "shortcut_decomposition", columns=("group_col", "y_true", "y_pred", "physical_col"),
                       numbers=("min_within_r2", "max_between_cov_share"),
                       flags=("require_positive_physical_r", "require_same_physical_sign")),
        _check_options(representation, "frozen_catalogue", columns=("fold_col", "site_col", "taxon_col", "cell_col",
                                                                   "threshold_col"), counts=("narrow_max_cells",),
                       numbers=("deficit_threshold", "quantile_cutoff", "max_label_flip_rate")),
    ])
    figure = commands.add_parser("fig-audit", help="inspect print-scale figure geometry and rendered colors")
    inputs = figure.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--figure", action="append", type=Path)
    inputs.add_argument("--dir", type=Path)
    inputs.add_argument("--variants", nargs="+", type=Path)
    inputs.add_argument("--series", nargs="+", type=Path)
    figure.add_argument("--glob", help="directory search pattern (default *.pdf)")
    figure.add_argument("--regime", choices=("auto", "arch", "map", "chart", "composite"), default="auto")
    figure.add_argument("--require-font")
    for name in ("target-width-mm", "width-tol-mm", "min-font-pt", "min-raster-dpi", "min-oklch-contrast",
                 "max-panel-font-ratio", "max-series-font-drift-pt", "max-series-stroke-drift-pt"):
        figure.add_argument("--" + name, type=float, default=argparse.SUPPRESS)
    for name in ("no-width-check", "pure-vector", "allow-filled-bg", "allow-diverging-cmap", "allow-internal-tokens", "strict"):
        figure.add_argument("--" + name, action="store_true")
    for subparser in (leakage, spatial, gate, bib, causal, representation, figure):
        subparser.add_argument("--json-out", type=Path, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    return parser


def _leakage(args):
    from .leakage import audit_selector_csv, audit_split, load_pipeline

    split_col = "split" if args.split_col is None else args.split_col
    if args.pipeline or args.check_selector_csv is not None:
        if not args.target_col:
            raise AuditInputError("label-flip mode requires --target-col")
        if any((args.group_col, args.time_col, args.horizon_hours, args.embargo_hours, args.max_target_ts_col,
                args.lat_col, args.lon_col, args.min_buffer_km is not None, args.chunk_size != 512,
                args.fold_col, args.coord_dedup_meters is not None)):
            raise AuditInputError("split-audit checks and label-flip mode must be run separately")
        pipeline = load_pipeline(args.pipeline) if args.pipeline is not None else None
        return audit_selector_csv(args.check_selector_csv or args.data, target_col=args.target_col,
                                  split_col=split_col, pipeline_fn=pipeline)
    if args.target_col is not None:
        raise AuditInputError("--target-col requires --pipeline or --check-selector-csv")
    return audit_split(
        args.data, split_col=split_col, group_col=args.group_col, time_col=args.time_col,
        horizon_hours=args.horizon_hours, embargo_hours=args.embargo_hours, max_target_ts_col=args.max_target_ts_col,
        lat_col=args.lat_col, lon_col=args.lon_col, min_buffer_km=args.min_buffer_km, chunk=args.chunk_size,
        fold_col=args.fold_col, coord_dedup_meters=args.coord_dedup_meters,
    )


def _spatial(args):
    from .spatial_agg import audit_spatial_aggregation

    try:
        scales = [float(scale) for scale in args.scales_ha.split(",")]
    except ValueError as exc:
        raise AuditInputError("--scales-ha must be a comma-separated list of areas") from exc
    return audit_spatial_aggregation(
        args.data, lat_col=args.lat_col, lon_col=args.lon_col, y_true=args.y_true, y_pred=args.y_pred,
        residual_col=args.residual_col, block_col=args.block_col, grid_deg=args.grid_deg, unit_area_ha=args.unit_area_ha,
        scales_ha=scales, max_lag_km=args.max_lag_km, n_bins=args.n_bins, model=args.model,
        sample_fraction=args.sample_fraction, max_false_precision_ratio=args.max_false_precision_ratio,
        chunk=args.chunk_size,
    )


def _dispatch(args):
    if args.command == "fig-audit":
        from .fig_audit import audit_figure, audit_figure_set

        paths = args.figure or args.variants or args.series
        if args.dir is not None:
            if not args.dir.is_dir():
                raise AuditInputError(f"missing figure directory: {args.dir}")
            try:
                paths = sorted(p for p in args.dir.glob(args.glob or "*.pdf") if p.is_file())
            except (ValueError, NotImplementedError) as exc:
                raise AuditInputError(f"invalid --glob: {args.glob}") from exc
        elif args.glob is not None:
            raise AuditInputError("--glob requires --dir")
        if args.json_out is not None:
            distinct_output(args.json_out, paths)
        options = {k: v for k, v in vars(args).items()
                   if k not in {"json_out", "command", "figure", "variants", "series", "dir", "glob"}}
        if args.figure and len(paths) == 1:
            return audit_figure(paths[0], **options)
        mode = "variants" if args.variants else "series" if args.series else "figures"
        return audit_figure_set(paths, mode=mode, **options)
    if args.command in {"causal-hygiene", "repr-audit"}:
        from . import causal_hygiene, repr_audit
        from ._geo import read_table

        module = causal_hygiene if args.command == "causal-hygiene" else repr_audit
        identifiers = ("group_col", "fold_col", "site_col", "taxon_col", "cell_col", "cluster_col")
        data = read_table(args.data, text_columns=[getattr(args, key) for key in identifiers if hasattr(args, key)])
        checks = {}
        for name, keys in args.check_options:
            options = {key: getattr(args, key) for key in keys if hasattr(args, key)}
            if options:
                checks[name] = getattr(module, "audit_" + name)(data, **options)
        if not checks:
            raise AuditInputError("enable at least one check")
        return {"passed": all(check["passed"] for check in checks.values()), "checks": checks}
    if args.command == "leakage":
        return _leakage(args)
    if args.command == "spatial-agg":
        return _spatial(args)
    if args.command == "gate0":
        from .gate0 import audit_gate0

        return audit_gate0(args.source, args.candidate, subset_mode=args.subset_mode)
    from .bib_audit import audit_bibliography

    return audit_bibliography(args.input, dois=args.doi, manuscript=args.manuscript, offline=args.offline, cache=args.cache)


def _check_output(args):
    if args.json_out is None:
        return
    sources = [getattr(args, key, None) for key in ("data", "check_selector_csv", "source", "candidate", "input", "manuscript", "cache")]
    if getattr(args, "pipeline", None):
        path = args.pipeline.rpartition(":")[0]
        if path.lower().endswith(".py"):
            sources.append(path)
    distinct_output(args.json_out, sources)


def _print_report(report):
    payload = json_text(report)
    try:
        print(payload)
    except UnicodeEncodeError:
        # Redirected Windows consoles may have a legacy encoding.
        print(json.dumps(report, ensure_ascii=True, allow_nan=False, indent=2))


def main(argv=None):
    """Return 0 for PASS, 1 for FAIL, or 2 for usage/input errors."""
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code
    try:
        _check_output(args)
        result = _dispatch(args)
        report = {"command": args.command, "status": "PASS" if result["passed"] else "FAIL", **result}
        if args.json_out is not None:
            write_json(args.json_out, report)
        _print_report(report)
    except (AuditInputError, OSError, ValueError, OverflowError, ImportError) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 2
    return 0 if result["passed"] else 1
