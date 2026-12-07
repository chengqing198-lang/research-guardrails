"""Group, temporal, geographic, and test-label leakage audits."""

from collections.abc import Mapping
from copy import deepcopy
import importlib
import runpy
from pathlib import Path

import numpy as np
import pandas as pd

from ._geo import chunk_size, column, coordinates, finite_minimum, haversine_matrix, read_table
from ._io import AuditInputError


class LabelFlipError(AssertionError):
    """A prediction or routing output changed under a test-label perturbation."""

    def __init__(self, report):
        super().__init__("pipeline outputs are not invariant to test-label perturbations")
        self.report = report


def split_masks(frame, split_col):
    split = column(frame, split_col).astype("string").str.strip().str.casefold()
    unknown = sorted(set(split) - {"train", "val", "test"})
    if unknown:
        raise AuditInputError(f"unknown split values: {unknown}")
    masks = {name: (split == name).to_numpy(dtype=bool) for name in ("train", "val", "test")}
    if not masks["train"].any() or not (masks["val"] | masks["test"]).any():
        raise AuditInputError("at least one train row and one val/test row are required")
    return masks


def _timestamps(frame, name):
    values = column(frame, name)
    if pd.api.types.is_numeric_dtype(values.dtype):
        timestamps = pd.to_datetime(values, unit="s", utc=True, errors="coerce")
    else:
        timestamps = pd.to_datetime(values, format="mixed", utc=True, errors="coerce")
    if timestamps.isna().any():
        raise AuditInputError(f"invalid UTC-convertible timestamps in {name}")
    return timestamps


def _time_check(start, train, evaluate, required_hours):
    latest = start[train].max()
    earliest = start[evaluate].min()
    gap_hours = (earliest - latest) / pd.Timedelta(hours=1)
    return {
        "max_train_time": latest.isoformat(), "min_eval_time": earliest.isoformat(),
        "gap_hours": gap_hours, "required_gap_hours": required_hours,
        "passed": gap_hours >= required_hours,
    }


def _minimum_eval_distances(train, evaluate, chunk):
    nearest = np.full(len(evaluate), np.inf)
    for eval_start in range(0, len(evaluate), chunk):
        subset = evaluate[eval_start:eval_start + chunk]
        block_min = nearest[eval_start:eval_start + len(subset)]
        for train_start in range(0, len(train), chunk):
            distance = haversine_matrix(subset, train[train_start:train_start + chunk])
            np.minimum(block_min, distance.min(axis=1), out=block_min)
    return nearest


def _coordinate_duplicates(points, partitions, groups, meters, chunk):
    # Track connected components of the cross-partition edges without storing the edges.
    parent = np.arange(len(points))
    touched = np.zeros(len(points), dtype=bool)
    pairs = missed = 0
    samples = []

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a in range(0, len(points), chunk):
        for b in range(a, len(points), chunk):
            cross = partitions[a:a + chunk, None] != partitions[None, b:b + chunk]
            if a == b:
                cross = np.triu(cross, k=1)
            if not cross.any():
                continue
            distances = 1000 * haversine_matrix(points[a:a + chunk], points[b:b + chunk])
            left, right = np.nonzero(cross & (distances <= meters))
            pairs += len(left)
            for i, j in zip(left + a, right + b):
                touched[i] = touched[j] = True
                parent[root(i)] = root(j)
                if groups is not None and groups[i] != groups[j]:
                    missed += 1
                if len(samples) < 10:
                    samples.append({
                        "row_a": int(i), "row_b": int(j), "split_a": str(partitions[i]),
                        "split_b": str(partitions[j]), "group_a": str(groups[i]) if groups is not None else None,
                        "group_b": str(groups[j]) if groups is not None else None,
                        "distance_m": float(distances[i - a, j - b]),
                    })
    return {"passed": pairs == 0, "coord_dedup_meters": meters, "cross_split_duplicate_pairs": pairs,
            "cross_split_duplicate_rows": int(touched.sum()), "unique_duplicate_clusters":
            len({root(i) for i in np.flatnonzero(touched)}), "missed_by_group_col": missed if groups is not None else None,
            "sample_pairs": samples}


def audit_split(data, *, split_col="split", group_col=None, time_col=None,
                horizon_hours=0, embargo_hours=0, max_target_ts_col=None,
                lat_col=None, lon_col=None, min_buffer_km=None, chunk=512, fold_col=None, coord_dedup_meters=None):
    """Audit a DataFrame or CSV/Parquet path and return a JSON-ready report."""
    horizon = finite_minimum("horizon hours", horizon_hours)
    embargo = finite_minimum("embargo hours", embargo_hours)
    required_gap = finite_minimum("horizon plus embargo hours", horizon + embargo)
    chunk_size(chunk)
    if time_col is None and (horizon or embargo or max_target_ts_col is not None):
        raise AuditInputError("horizon, embargo, and target-time checks require a time column")
    needs_coords = min_buffer_km is not None or coord_dedup_meters is not None
    if (lat_col is not None, lon_col is not None) != (needs_coords, needs_coords):
        raise AuditInputError("coordinates and a buffer or deduplication threshold must be supplied together")
    identifiers = [name for name in (fold_col, group_col) if name is not None]
    frame = data if isinstance(data, pd.DataFrame) else read_table(data, text_columns=identifiers)
    checks = {}
    groups = column(frame, group_col) if group_col is not None else None
    if fold_col is not None:
        if time_col is not None or min_buffer_km is not None:
            raise AuditInputError("temporal and minimum-buffer checks require named train/val/test splits")
        partitions = column(frame, fold_col)
        counts = partitions.value_counts(sort=False)
        counts = counts[counts > 0]
        if len(counts) < 2:
            raise AuditInputError("at least two folds are required")
        split_counts = {str(key): int(value) for key, value in counts.items()}
        if groups is not None:
            fold_counts = partitions.groupby(groups, observed=True).nunique()
            overlap = sorted(map(str, fold_counts[fold_counts > 1].index))
            checks["group_overlap"] = {"passed": not overlap, "overlap_groups": overlap,
                                       "n_groups": len(fold_counts), "n_overlap_groups": len(overlap)}
    else:
        masks = split_masks(frame, split_col)
        train = masks["train"]
        evaluate = masks["val"] | masks["test"]
        split_counts = {name: int(mask.sum()) for name, mask in masks.items()}
        if groups is not None:
            train_groups = set(groups[train])
            overlaps = {name: sorted(map(str, train_groups.intersection(groups[masks[name]])))
                        for name in ("val", "test")}
            checks["group_overlap"] = {"passed": not any(overlaps.values()), "overlap_groups": overlaps}

    if coord_dedup_meters is not None:
        meters = finite_minimum("coordinate deduplication meters", coord_dedup_meters)
        if fold_col is None:
            partitions = column(frame, split_col).astype("string").str.strip().str.casefold()
        checks["coord_dedup"] = _coordinate_duplicates(
            coordinates(frame, lat_col, lon_col), partitions.to_numpy(),
            groups.to_numpy() if groups is not None else None, meters, chunk,
        )

    if time_col is not None:
        start = _timestamps(frame, time_col)
        finish = _timestamps(frame, max_target_ts_col) if max_target_ts_col is not None else None
        checks["temporal_gap"] = _time_check(start, train, evaluate, required_gap)
        if finish is not None:
            boundaries = [("train_to_eval", train, evaluate)]
            if masks["val"].any() and masks["test"].any():
                boundaries.append(("val_to_test", masks["val"], masks["test"]))
            cutoff_results = {}
            for name, earlier, later in boundaries:
                cutoff = start[later].min()
                # Compute the difference first to retain the timestamp precision.
                lead = (cutoff - finish[earlier]) / pd.Timedelta(hours=1)
                cutoff_results[name] = {
                    "cutoff_time": cutoff.isoformat(),
                    "max_target_time": finish[earlier].max().isoformat(),
                    "crossing_rows": int((lead < embargo).sum()),
                }
            backward = int((finish < start).sum())
            checks["sequence_target_cutoff"] = {
                "passed": backward == 0 and all(not item["crossing_rows"] for item in cutoff_results.values()),
                "embargo_hours": embargo, "backward_target_rows": backward, "boundaries": cutoff_results,
            }

    if min_buffer_km is not None:
        threshold = finite_minimum("minimum buffer", min_buffer_km)
        points = coordinates(frame, lat_col, lon_col)
        nearest = _minimum_eval_distances(points[train], points[evaluate], chunk)
        violations = int(np.count_nonzero(nearest < threshold))
        checks["spatial_buffer"] = {
            "passed": violations == 0, "min_distance_km": float(nearest.min()),
            "minimum_buffer_km": threshold, "eval_rows_within_buffer": violations,
        }

    return {
        "mode": "split", "passed": all(check["passed"] for check in checks.values()),
        "split_counts": split_counts, "checks": checks,
    }


def _compare_outputs(baseline, observed, path, differences):
    if isinstance(baseline, Mapping) or isinstance(observed, Mapping):
        if isinstance(baseline, Mapping) and isinstance(observed, Mapping) and baseline.keys() == observed.keys():
            return max((_compare_outputs(value, observed[key], f"{path}.{key}", differences)
                        for key, value in baseline.items()), default=0.0)
        differences.append(f"{path}: output keys changed")
        return 0.0
    if isinstance(baseline, tuple) or isinstance(observed, tuple):
        if isinstance(baseline, tuple) and isinstance(observed, tuple) and len(baseline) == len(observed):
            return max((_compare_outputs(a, b, f"{path}[{i}]", differences)
                        for i, (a, b) in enumerate(zip(baseline, observed))), default=0.0)
        differences.append(f"{path}: output tuple changed")
        return 0.0
    if isinstance(baseline, (pd.Series, pd.DataFrame)) or isinstance(observed, (pd.Series, pd.DataFrame)):
        if type(baseline) is not type(observed) or not baseline.axes[0].equals(observed.axes[0]) or (
            isinstance(baseline, pd.DataFrame) and not baseline.columns.equals(observed.columns)
        ):
            differences.append(f"{path}: labeled output axes changed")
            return 0.0
    first, second = np.asarray(baseline), np.asarray(observed)
    if first.shape != second.shape:
        differences.append(f"{path}: output shape changed from {first.shape} to {second.shape}")
        return 0.0
    numeric = first.dtype.kind in "buifc" and second.dtype.kind in "buifc"
    if numeric and not (np.isfinite(first).all() and np.isfinite(second).all()):
        differences.append(f"{path}: non-finite output")
        return 0.0
    if first.dtype != second.dtype:
        equal = np.array_equal(first.astype(object), second.astype(object))
    elif first.dtype.kind == "O":
        first_missing = pd.isna(first)
        second_missing = pd.isna(second)
        if first_missing.any() or second_missing.any():
            differences.append(f"{path}: missing output")
            return 0.0
        equal = np.array_equal(first, second)
    else:
        equal = np.array_equal(first, second)
    if equal:
        return 0.0
    differences.append(f"{path}: output values changed")
    if not numeric:
        return 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        if first.dtype.kind in "bui" or second.dtype.kind in "bui":
            return max(abs(a - b) for a, b in zip(first.astype(object).flat, second.astype(object).flat))
        dtype = np.result_type(first, second, np.float64)
        return float(np.abs(first.astype(dtype) - second.astype(dtype)).max())


def _has_output(output):
    if isinstance(output, Mapping):
        return any(_has_output(value) for value in output.values())
    if isinstance(output, tuple):
        return any(_has_output(value) for value in output)
    return output is not None and np.asarray(output).size > 0


def _like_labels(source, values):
    if isinstance(source, pd.Series):
        return pd.Series(values, index=source.index, name=source.name)
    if isinstance(source, pd.DataFrame):
        return pd.DataFrame(values, index=source.index, columns=source.columns)
    if isinstance(source, list):
        return values.tolist()
    if isinstance(source, tuple):
        return tuple(map(tuple, values.tolist())) if values.ndim == 2 else tuple(values.tolist())
    return values


def _test_label_variants(original, numeric):
    labels = np.asarray(original)
    kind = labels.dtype.kind
    if kind == "i" and labels.min() > np.iinfo(labels.dtype).min or kind == "f":
        sign_flip = -labels
    elif kind in "biu":
        integers = labels.astype(np.int64) if kind == "b" or (kind == "u" and int(labels.max()) <= 2**63 - 1) else labels.astype(object)
        sign_flip = -integers
    else:
        sign_flip = -numeric

    dtype = labels.dtype
    if kind in "iu" and np.iinfo(dtype).max < 1_000_000 or kind == "f" and np.finfo(dtype).max < 1_000_000 or kind not in "iuf":
        dtype = np.float64
    return {"sign_flip": sign_flip, "reversed_perm": labels[::-1].copy(),
            "constant_zero": np.zeros_like(labels if kind in "biuf" else numeric),
            "extreme_outlier": np.full(labels.shape, 1_000_000, dtype=dtype)}


def assert_label_flip_invariance(pipeline_fn, X_train, y_train, X_test, y_test):
    """Return an exact invariance report or raise AssertionError with a .report attribute.

    Return test predictions as an array or return named prediction/routing outputs
    in a mapping. Any training outputs returned in that mapping are checked too.
    """
    if not callable(pipeline_fn):
        raise AuditInputError("pipeline must be callable")
    try:
        labels = np.asarray(y_test, dtype=float)
        sizes_match = len(X_train) == len(y_train) > 0 and len(X_test) == len(labels) > 0
    except (TypeError, ValueError) as exc:
        raise AuditInputError("audit requires sized feature arrays and numeric test labels") from exc
    if not sizes_match or labels.ndim not in {1, 2} or not labels.size or not np.isfinite(labels).all():
        raise AuditInputError("feature/label rows must match and test labels must be finite and nonempty")

    def run(current_labels):
        return deepcopy(pipeline_fn(deepcopy(X_train), deepcopy(y_train), deepcopy(X_test), deepcopy(current_labels)))

    baseline = run(y_test)
    if not _has_output(baseline):
        raise AuditInputError("pipeline must return predictions or routing decisions")
    variants = _test_label_variants(y_test, labels)
    differences = []
    _compare_outputs(baseline, baseline, "output", differences)
    cases = {"original": {"passed": not differences, "max_abs_diff": 0.0, "differences": differences}}
    for name, perturbed in variants.items():
        differences = []
        distance = float(_compare_outputs(baseline, run(_like_labels(y_test, perturbed)), "output", differences))
        cases[name] = {
            "passed": not differences, "max_abs_diff": distance if np.isfinite(distance) else None,
            "differences": differences,
        }
    distances = [case["max_abs_diff"] for case in cases.values()]
    report = {"mode": "label_flip", "passed": all(case["passed"] for case in cases.values()),
              "max_abs_diff": None if None in distances else max(distances), "cases": cases}
    if not report["passed"]:
        raise LabelFlipError(report)
    return report


def load_pipeline(spec):
    target, separator, name = spec.rpartition(":")
    if not separator or not target or not name.isidentifier():
        raise AuditInputError("pipeline must have the form path.py:callable or module:callable")
    try:
        if target.casefold().endswith(".py") or any(char in target for char in ("/", "\\")):
            pipeline = runpy.run_path(str(Path(target).resolve())).get(name)
        else:
            pipeline = getattr(importlib.import_module(target), name, None)
    except Exception as exc:
        raise AuditInputError(f"cannot load pipeline {spec}: {exc}") from exc
    if not callable(pipeline):
        raise AuditInputError(f"pipeline callable not found: {spec}")
    return pipeline


def audit_selector_csv(data, *, target_col, split_col="split", pipeline_fn=None):
    """Run a custom pipeline or a training-mean demo on CSV or Parquet splits."""
    frame = read_table(data)
    masks = split_masks(frame, split_col)
    if not masks["test"].any():
        raise AuditInputError("the label-flip audit requires test rows")
    target = column(frame, target_col)
    if target_col == split_col:
        raise AuditInputError("target and split columns must differ")
    features = frame.drop(columns=[target_col, split_col])

    def training_mean(X_train, y_train, X_test, y_test):
        mean = float(pd.to_numeric(y_train, errors="raise").mean())
        return {"test_predictions": np.full(len(X_test), mean),
                "test_routing": np.full(len(X_test), "training_mean")}

    try:
        return assert_label_flip_invariance(
            pipeline_fn if pipeline_fn is not None else training_mean,
            features[masks["train"]], target[masks["train"]], features[masks["test"]], target[masks["test"]],
        )
    except LabelFlipError as exc:
        return exc.report
    except AuditInputError:
        raise
    except Exception as exc:
        raise AuditInputError(f"pipeline raised {type(exc).__name__}: {exc}") from exc
