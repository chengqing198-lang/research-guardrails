"""Within-group prediction skill, physical covariance, and training-frozen labels."""

import numpy as np
import pandas as pd

from ._geo import complete_rows, count_limit, numeric_column, proportion
from ._io import AuditInputError


def _r2(y, pred):
    if y.min() == y.max():
        return None
    denominator = float(np.sum((y - y.mean()) ** 2))
    return float(1 - np.sum((y - pred) ** 2) / denominator) if denominator else None


def _corr(x, y):
    if x.min() == x.max() or y.min() == y.max():
        return None
    x, y = x - x.mean(), y - y.mean()
    norm_x, norm_y = np.linalg.norm(x), np.linalg.norm(y)
    if not norm_x or not norm_y:
        return None
    return float(np.clip(np.dot(x / norm_x, y / norm_y), -1, 1))


def audit_shortcut_decomposition(data, *, group_col=None, y_true=None, y_pred=None, physical_col=None,
                                min_within_r2=None, max_between_cov_share=None,
                                require_positive_physical_r=False, require_same_physical_sign=False):
    """Decompose predictive skill and population covariance on a common complete-case sample."""
    if None in (group_col, y_true, y_pred):
        raise AuditInputError("shortcut decomposition requires a group, observed target, and prediction")
    physical_gate = max_between_cov_share is not None or require_positive_physical_r or require_same_physical_sign
    if physical_gate and physical_col is None:
        raise AuditInputError("physical gates require a physical column")
    default_limits = min_within_r2 is None and not physical_gate
    if default_limits:
        min_within_r2 = 0.0
        if physical_col is not None:
            max_between_cov_share = 0.90
    for value in (min_within_r2, max_between_cov_share):
        if value is not None and not np.isfinite(value):
            raise AuditInputError("shortcut thresholds must be finite")
    frame = complete_rows(data, [group_col, y_true, y_pred, physical_col], text_columns=[group_col])
    values = pd.DataFrame({"y": numeric_column(frame, y_true), "p": numeric_column(frame, y_pred)})
    if physical_col is not None:
        values["x"] = numeric_column(frame, physical_col)
    grouped = values.groupby(frame[group_col], sort=False, observed=True)
    means = grouped.mean()
    between = grouped.transform("mean")
    within = values - between
    # Roundoff in a repeated non-binary decimal must not create variation in a constant group.
    within = within.mask(grouped.transform("min") == grouped.transform("max"), 0.0)
    # Both demeaned vectors have zero grand mean by construction.
    within_ss = float(np.sum(within.y ** 2))
    within_r2 = float(1 - np.sum((within.y - within.p) ** 2) / within_ss) if within_ss else None
    passed = min_within_r2 is None or (within_r2 is not None and within_r2 >= min_within_r2)
    report = {"passed": passed, "n_rows": len(frame), "n_groups": len(means),
              "pooled_r2": _r2(values.y, values.p), "pooled_rmse": float(np.sqrt(np.mean((values.y - values.p) ** 2))),
              "between_group_r2": _r2(means.y, means.p), "between_group_r2_weighted": _r2(between.y, between.p),
              "within_group_r": _corr(within.y, within.p), "within_group_r2": within_r2,
              "default_thresholds": default_limits, "min_within_r2": min_within_r2}
    if physical_col is not None:
        total = float(((values.p - values.p.mean()) * (values.x - values.x.mean())).mean())
        across = float(((between.p - values.p.mean()) * (between.x - values.x.mean())).mean())
        inside = float((within.p * within.x).mean())
        share = across / total if abs(total) > 1e-12 else None
        pooled_r, obs_r = _corr(values.p, values.x), _corr(values.y, values.x)
        report.update(total_cov=total, between_cov=across, within_cov=inside, between_cov_share=share,
                      identity_residual_abs=abs(total - across - inside), pooled_physical_r=pooled_r,
                      between_physical_r=_corr(between.p, between.x), within_physical_r=_corr(within.p, within.x),
                      obs_physical_r=obs_r, max_between_cov_share=max_between_cov_share,
                      require_positive_physical_r=require_positive_physical_r,
                      require_same_physical_sign=require_same_physical_sign)
        if max_between_cov_share is not None and share is not None:
            report["passed"] &= share <= max_between_cov_share
        if require_positive_physical_r:
            report["passed"] &= pooled_r is not None and pooled_r > 0
        if require_same_physical_sign:
            report["passed"] &= (pooled_r is not None and obs_r is not None
                                 and bool(np.sign(pooled_r) == np.sign(obs_r)))
    return report


def _threshold_stability(frame, fold_col, threshold_col, q, limit):
    values = pd.Series(numeric_column(frame, threshold_col))
    cutoff = float(values.quantile(q))
    flips = 0
    folds = []
    for fold, held in frame.groupby(fold_col, sort=False, observed=True).indices.items():
        train_cutoff = float(values.drop(held).quantile(q))
        test = values.iloc[held]
        changed = int(((test >= cutoff) != (test >= train_cutoff)).sum())
        flips += changed
        folds.append({"fold": str(fold), "n_held_out": len(held), "train_cutoff": train_cutoff,
                      "cutoff_drift": train_cutoff - cutoff, "label_flips": changed})
    rate = flips / len(frame)
    return {"mode": "threshold", "passed": rate <= limit, "n_rows": len(frame), "quantile_cutoff": q,
            "full_cutoff": cutoff, "fold_cutoffs": folds, "label_flips": flips, "label_flip_rate": rate,
            "max_label_flip_rate": limit}


def audit_frozen_catalogue(data, *, fold_col=None, site_col=None, taxon_col=None, cell_col=None,
                           threshold_col=None, narrow_max_cells=None, deficit_threshold=None,
                           quantile_cutoff=None, max_label_flip_rate=0.05):
    """Compare full-sample labels to labels constructed entirely outside each held-out fold."""
    limit = proportion("maximum label flip rate", max_label_flip_rate)
    ids = [site_col, taxon_col, cell_col]
    if fold_col is None:
        raise AuditInputError("frozen catalogue requires a fold column")
    if threshold_col is not None:
        if any(v is not None for v in [*ids, narrow_max_cells, deficit_threshold]):
            raise AuditInputError("threshold and occupancy catalogue options cannot be combined")
        q = proportion("quantile cutoff", 0.5 if quantile_cutoff is None else quantile_cutoff)
        frame = complete_rows(data, [fold_col, threshold_col], text_columns=[fold_col])
    else:
        if None in ids or quantile_cutoff is not None:
            raise AuditInputError("occupancy catalogue requires site, taxon and cell, or use a threshold column")
        narrow = count_limit("narrow maximum cells", 2 if narrow_max_cells is None else narrow_max_cells, 1)
        deficit = proportion("deficit threshold", 0.25 if deficit_threshold is None else deficit_threshold)
        frame = complete_rows(data, [fold_col, *ids], text_columns=[fold_col, *ids])
    if frame[fold_col].nunique() < 2:
        raise AuditInputError("at least two nonempty folds are required")
    if threshold_col is not None:
        return _threshold_stability(frame, fold_col, threshold_col, q, limit)

    # Use role names so a site or a spatial cell can itself be the fold assignment.
    rows = pd.DataFrame({role: frame[col] for role, col in
                         zip(("fold", "site", "taxon", "cell"), [fold_col, *ids])})
    if rows.groupby("site", observed=True).fold.nunique().max() > 1:
        raise AuditInputError("each site must belong to exactly one fold")
    occupied = rows[["fold", "taxon", "cell"]].drop_duplicates()
    full = occupied.groupby("taxon", observed=True).cell.nunique()
    # Holding out a fold removes exactly the taxon/cell pairs unique to that fold.
    exclusive = occupied[~occupied.duplicated(["taxon", "cell"], keep=False)]
    removed = exclusive.groupby(["fold", "taxon"], observed=True).size()
    taxa = rows[["fold", "site", "taxon"]].drop_duplicates().copy()
    keys = pd.MultiIndex.from_frame(taxa[["fold", "taxon"]])
    full_count = taxa.taxon.map(full).astype(int)
    train_count = full_count - removed.reindex(keys, fill_value=0).to_numpy()
    taxa["full_narrow"] = full_count <= narrow
    taxa["train_narrow"] = (train_count <= narrow).astype(float).where(train_count > 0)
    taxa["unseen"] = train_count == 0
    sites = taxa.groupby("site", sort=False, observed=True)
    full_share = sites.full_narrow.mean()
    train_share = sites.train_narrow.mean()
    known = train_share.notna()
    n = len(known)
    classified = int(known.sum())
    flips = int(((full_share[known] < deficit) != (train_share[known] < deficit)).sum())
    rate = flips / classified if classified else None
    unclassified_share = (n - classified) / n
    return {"mode": "occupancy", "passed": (rate is None or rate <= limit) and unclassified_share <= limit,
            "n_sites": n, "sites_with_unseen_taxa": int(sites.unseen.any().sum()),
            "classifiable_sites": classified, "unclassifiable_sites": n - classified,
            "unclassifiable_share": unclassified_share, "label_flips": flips, "label_flip_rate": rate,
            "max_label_flip_rate": limit, "narrow_max_cells": narrow, "deficit_threshold": deficit}
