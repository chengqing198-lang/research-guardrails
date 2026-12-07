"""Temporal ordering, feature vintage, and distance-support audits."""

import numpy as np
import pandas as pd

from ._geo import complete_rows, count_limit, finite_minimum, numeric_column, proportion
from ._io import AuditInputError, calendar_years


def _paired_times(data, primary, other, year, end=None):
    if primary is None or (other is None) == (year is None):
        raise AuditInputError("supply the primary time column and exactly one comparison time column or year")
    frame = complete_rows(data, [primary, other, end])
    start = calendar_years(frame[primary], primary)
    if other is not None:
        comparison = calendar_years(frame[other], other)
    else:
        if not np.isfinite(year):
            raise AuditInputError("comparison year must be finite")
        comparison = year
    finish = calendar_years(frame[end], end) if end is not None else None
    if finish is not None and (finish < start).any():
        raise AuditInputError("survey end precedes survey start")
    return start, comparison, finish


def audit_pretreatment_stratifier(data, *, event_time_col=None, stratifier_time_col=None,
                                  stratifier_year=None, max_post_treatment_share=0.0, allow_same_period=False):
    """Compare the stratifier vintage with the treatment event on each complete row."""
    limit = proportion("maximum post-treatment share", max_post_treatment_share)
    event, stratifier, _ = _paired_times(data, event_time_col, stratifier_time_col, stratifier_year)
    lag = stratifier - event
    pre, same, post = (int(mask.sum()) for mask in (lag < 0, lag == 0, lag > 0))
    n = len(lag)
    tested_share = (post if allow_same_period else same + post) / n
    q25, median, q75 = np.quantile(lag, [.25, .5, .75]).tolist()
    return {"passed": tested_share <= limit, "n_valid": n, "pre_treatment_rows": pre,
            "same_period_rows": same, "post_treatment_rows": post, "non_pre_treatment_share": (same + post) / n,
            "post_treatment_share": post / n, "median_lag": median, "q25_lag": q25, "q75_lag": q75,
            "allow_same_period": allow_same_period, "max_post_treatment_share": limit}


def audit_vintage_gap(data, *, survey_time_col=None, feature_time_col=None, feature_year=None,
                      survey_end_time_col=None, strict_window_years=2.0, sensor_break_year=None,
                      max_median_abs_gap_years=None, max_lookahead_share=None):
    """Summarize signed feature-minus-survey gaps in calendar years."""
    window = finite_minimum("strict window", strict_window_years)
    default_limits = max_median_abs_gap_years is None and max_lookahead_share is None
    if default_limits:
        max_median_abs_gap_years, max_lookahead_share = window, 0.0
    if max_median_abs_gap_years is not None:
        finite_minimum("maximum median absolute gap", max_median_abs_gap_years)
    if max_lookahead_share is not None:
        proportion("maximum lookahead share", max_lookahead_share)
    start, feature, end = _paired_times(data, survey_time_col, feature_time_col, feature_year, survey_end_time_col)
    gap = feature - start
    abs_gap = gap.abs()
    n = len(gap)
    lookahead = int((gap > 0).sum())
    within = int((abs_gap <= window).sum())
    low, q25, median, q75, high = np.quantile(gap, [0, .25, .5, .75, 1]).tolist()
    median_abs = float(abs_gap.median())
    passed = ((max_median_abs_gap_years is None or median_abs <= max_median_abs_gap_years)
              and (max_lookahead_share is None or lookahead / n <= max_lookahead_share))
    report = {"passed": passed, "n_valid": n, "median_gap": median, "q25_gap": q25, "q75_gap": q75,
              "min_gap": low, "max_gap": high, "median_abs_gap": median_abs,
              "lookahead_rows": lookahead, "lookahead_share": lookahead / n,
              "within_strict_window_rows": within, "within_strict_window_share": within / n,
              "strict_window_years": window, "default_thresholds": default_limits,
              "max_median_abs_gap_years": max_median_abs_gap_years, "max_lookahead_share": max_lookahead_share}
    if sensor_break_year is not None:
        if not np.isfinite(sensor_break_year):
            raise AuditInputError("sensor break year must be finite")
        endpoint = feature if end is None else end
        crossing = (start < sensor_break_year) != (endpoint < sensor_break_year)
        report.update(sensor_break_year=sensor_break_year, crossing_break_rows=int(crossing.sum()),
                      crossing_break_share=float(crossing.mean()))
    return report


def audit_distance_support(data, *, distance_col=None, near_threshold=None, ref_min=None, ref_max=None,
                           decay_scale=None, cluster_col=None, min_near_count=1, min_ref_count=1,
                           max_top_cluster_energy_share=0.50, min_informative_clusters=2):
    """Check near/reference support and concentration of within-cluster dose variation."""
    if distance_col is None or near_threshold is None:
        raise AuditInputError("distance support requires a distance column and near threshold")
    near = finite_minimum("near threshold", near_threshold)
    for name, bound in (("reference minimum", ref_min), ("reference maximum", ref_max)):
        if bound is not None:
            finite_minimum(name, bound)
    if ref_min is not None and ref_max is not None and ref_min > ref_max:
        raise AuditInputError("reference minimum exceeds maximum")
    if decay_scale is not None:
        finite_minimum("decay scale", decay_scale, inclusive=False)
    count_limit("minimum near count", min_near_count)
    count_limit("minimum reference count", min_ref_count)
    count_limit("minimum informative clusters", min_informative_clusters)
    proportion("maximum top cluster energy share", max_top_cluster_energy_share)
    frame = complete_rows(data, [distance_col, cluster_col], text_columns=[cluster_col] if cluster_col else [])
    distances = numeric_column(frame, distance_col)
    if distances.min() < 0:
        raise AuditInputError("distances must be nonnegative")
    quantiles = np.quantile(distances, [0, .05, .10, .25, .50]).tolist()
    n_near = int((distances <= near).sum())
    report = {"passed": n_near >= min_near_count, "n_observed": len(distances), "n_near": n_near,
              "near_threshold": near, "min_near_count": min_near_count,
              **dict(zip(("min", "p05", "p10", "p25", "p50"), quantiles))}
    if ref_min is not None or ref_max is not None:
        in_ref = (distances >= (ref_min or 0)) & (distances <= (np.inf if ref_max is None else ref_max))
        n_ref = int(in_ref.sum())
        report.update(ref_min=ref_min, ref_max=ref_max, min_ref_count=min_ref_count, n_ref=n_ref)
        report["passed"] &= n_ref >= min_ref_count
    dose = distances
    if decay_scale is not None:
        dose = np.exp(-distances / decay_scale)
        report.update(decay_scale=decay_scale, max_exp_dose=float(dose.max()))
    if cluster_col is not None:
        groups = frame[cluster_col]
        values = pd.Series(dose)
        centered = values - values.groupby(groups, observed=True).transform("mean")
        energy = centered.pow(2).groupby(groups, sort=False, observed=True).sum()
        total = float(energy.sum())
        if not np.isfinite(total):
            raise AuditInputError("cluster energy exceeds numerical range")
        share = float(energy.max() / total) if total > 0 else None
        informative = int((energy > 1e-12).sum())
        report.update(informative_clusters=informative, largest_cluster_energy_share=share,
                      top_cluster_id=str(energy.idxmax()) if total > 0 else None,
                      max_top_cluster_energy_share=max_top_cluster_energy_share,
                      min_informative_clusters=min_informative_clusters)
        report["passed"] &= (informative >= min_informative_clusters
                             and (share is None or share <= max_top_cluster_energy_share))
    return report
