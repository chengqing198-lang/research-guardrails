"""Residual decomposition, empirical variograms, and regional uncertainty."""

import math

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import least_squares

from ._geo import chunk_size, column, coordinates, finite_minimum, haversine_matrix, numeric_column, read_table
from ._io import AuditInputError

DEFAULT_SCALES_HA = (1, 10, 100, 1000, 10000, 100000, 1000000)
MODELS = ("spherical", "exponential")


def anova_decomposition(residuals, blocks):
    """Decompose the empirical second moment using row-weighted block means."""
    residuals = np.asarray(residuals, dtype=float)
    keys = list(blocks)
    if residuals.ndim != 1 or len(keys) != len(residuals) or not len(keys) or not np.isfinite(residuals).all():
        raise AuditInputError("ANOVA needs one finite residual and block per row")
    codes, labels = pd.factorize(pd.Series(keys, dtype=object), sort=False)
    if np.any(codes < 0):
        raise AuditInputError("block labels must be nonmissing")
    n, k = len(residuals), len(labels)
    counts = np.bincount(codes)
    means = np.bincount(codes, weights=residuals) / counts
    within = float(np.mean((residuals - means[codes]) ** 2))
    systematic = float(np.dot(counts / n, means ** 2))
    total = float(np.mean(residuals ** 2))
    # Under common within-block noise, E[weighted noise in squared means] = k*s²/n.
    pooled = within * n / (n - k) if n > k else None
    unbiased = systematic - k * pooled / n if pooled is not None else None
    if not all(math.isfinite(value) for value in (within, systematic, total)):
        raise AuditInputError("residual magnitudes exceed supported variance precision")
    return {
        "n": n, "n_blocks": k, "total_mse": total, "within_block_var": within,
        "systematic_bias_sq": systematic, "within_block_df": n - k,
        "pooled_within_var": pooled, "systematic_variance_unbiased": unbiased,
        "systematic_variance_floor": max(0.0, unbiased) if unbiased is not None else None,
    }


def empirical_semivariogram(points, residuals, *, max_lag_km=2000, n_bins=20, chunk=512):
    """Bin all unordered pairs within max lag, using radian lat/lon coordinates."""
    max_lag = finite_minimum("maximum lag", max_lag_km, inclusive=False)
    chunk_size(chunk)
    if not isinstance(n_bins, int) or n_bins < 3:
        raise AuditInputError("n_bins must be an integer >= 3")
    residuals = np.asarray(residuals, dtype=float)
    points = np.asarray(points, dtype=float)
    if (residuals.ndim != 1 or points.shape != (len(residuals), 2) or len(residuals) < 2
            or not np.isfinite(points).all() or not np.isfinite(residuals).all()):
        raise AuditInputError("semivariogram needs at least two finite points and residuals")
    edges = np.linspace(0.0, max_lag, n_bins + 1)
    counts = np.zeros(n_bins, dtype=np.int64)
    lag_sums = np.zeros(n_bins)
    gamma_sums = np.zeros(n_bins)
    for i in range(0, len(points), chunk):
        left = points[i:i + chunk]
        left_residuals = residuals[i:i + chunk]
        for j in range(i, len(points), chunk):
            right = points[j:j + chunk]
            distances = haversine_matrix(left, right)
            included = distances <= max_lag
            if i == j:
                included = np.triu(included, k=1)
            rows, cols = np.nonzero(included)
            lags = distances[rows, cols]
            indices = np.minimum(np.searchsorted(edges, lags, side="right") - 1, n_bins - 1)
            gamma = 0.5 * (left_residuals[rows] - residuals[j + cols]) ** 2
            counts += np.bincount(indices, minlength=n_bins)
            lag_sums += np.bincount(indices, weights=lags, minlength=n_bins)
            gamma_sums += np.bincount(indices, weights=gamma, minlength=n_bins)
    if not np.isfinite(gamma_sums).all():
        raise AuditInputError("semivariance exceeds supported numerical precision")
    return [
        {"lower_km": float(edges[i]), "upper_km": float(edges[i + 1]), "pair_count": int(count),
         "lag_km": float(lag_sums[i] / count) if count else None,
         "semivariance": float(gamma_sums[i] / count) if count else None}
        for i, count in enumerate(counts)
    ]


def _correlation(model, ratio):
    if model == "exponential":
        return np.exp(-ratio)
    bounded = np.minimum(ratio, 1)
    return (1 - bounded) ** 2 * (1 + 0.5 * bounded)


def _variogram_shape(model, ratio):
    if model == "exponential":
        return -np.expm1(-ratio)
    bounded = np.minimum(ratio, 1)
    return bounded * (1.5 - 0.5 * bounded ** 2)


def fit_variograms(bins):
    """Fit both variogram families, weighting bins by their pair counts."""
    populated = [item for item in bins if item["pair_count"]]
    if len(populated) < 3:
        raise AuditInputError("variogram fitting requires three populated lag bins; adjust max lag or bin count")
    lag = np.array([item["lag_km"] for item in populated])
    gamma = np.array([item["semivariance"] for item in populated])
    counts = np.array([item["pair_count"] for item in populated])
    magnitude = float(gamma.max())
    max_lag = float(lag.max())
    weights = np.sqrt(counts / counts.max())
    fits = {}
    for model in MODELS:
        if magnitude == 0:
            nugget, partial_sill, range_km, sse = 0.0, 0.0, max_lag, 0.0
        elif np.ptp(gamma) <= 1e-12 * magnitude:
            nugget = float(np.average(gamma, weights=counts))
            partial_sill, range_km = 0.0, max_lag
            sse = float(np.dot(counts, (nugget - gamma) ** 2))
        else:
            def objective(parameters):
                nugget, partial_sill, scaled_range = parameters
                modeled = nugget + partial_sill * _variogram_shape(model, (lag / max_lag) / scaled_range)
                return weights * (modeled - gamma / magnitude)

            starts = (0.1, 0.5, 1.5, 5.0)
            solutions = [least_squares(objective, (0.1, 0.9, start),
                                       bounds=([0, 0, 1e-6], [np.inf, np.inf, 1000])) for start in starts]
            converged = [item for item in solutions if item.success]
            if not converged:
                raise AuditInputError(f"{model} variogram fit did not converge")
            best = min(converged, key=lambda item: item.cost)
            nugget = float(best.x[0] * magnitude)
            partial_sill = float(best.x[1] * magnitude)
            range_km = float(best.x[2] * max_lag)
            sse = float(np.dot(counts, (nugget + partial_sill * _variogram_shape(model, lag / range_km) - gamma) ** 2))
        sill = partial_sill + nugget
        if not all(math.isfinite(value) for value in (sill, range_km, sse)):
            raise AuditInputError("variogram parameters exceed supported numerical precision")
        fits[model] = {
            "model": model, "nugget": nugget, "partial_sill": partial_sill, "sill": sill,
            "range_km": range_km, "nugget_to_sill_ratio": nugget / sill if sill else None,
            "weighted_sse": sse,
        }
    return fits


def _square_distance_density(distance):
    """Distance density for two independent uniform points in a unit square."""
    if distance <= 1:
        return 2 * distance * (math.pi - 4 * distance + distance ** 2)
    root = math.sqrt(distance ** 2 - 1)
    return max(0.0, 2 * distance * (4 * root - (distance ** 2 + 2 - math.pi) - 4 * math.atan(root)))


def square_mean_correlation(side_km, range_km, model):
    """Integrate rho over two independent points in a square of the given side."""
    side = finite_minimum("square side", side_km, inclusive=False)
    scale = finite_minimum("variogram range", range_km, inclusive=False) / side
    if model not in MODELS:
        raise AuditInputError(f"unknown variogram model: {model}")
    if scale == 0:
        return 0.0
    if scale < 0.05:
        # Work in range units so quadrature resolves short-range covariance.
        # Beyond 50 range units the exponential tail is smaller than 2e-22.
        upper = min(math.sqrt(2) / scale, 1 if model == "spherical" else 50)
        points = [1 / scale] if 1 / scale < upper else []
        integral = quad(lambda x: _square_distance_density(x * scale) * _correlation(model, x),
                        0, upper, points=points, epsabs=0, epsrel=1e-9)[0] * scale
    else:
        upper = min(math.sqrt(2), scale) if model == "spherical" else math.sqrt(2)
        points = [1] if upper > 1 else []
        integral = quad(lambda d: _square_distance_density(d) * _correlation(model, d / scale),
                        0, upper, points=points, epsabs=1e-12, epsrel=1e-9)[0]
    return min(1.0, max(0.0, integral))


def regional_uncertainty(scales_ha, *, unit_area_ha=0.1, systematic_variance=0,
                         nugget, partial_sill, range_km, model, sample_fraction=0):
    """Return mean and additive unit-total uncertainties for each square area."""
    unit = finite_minimum("unit area", unit_area_ha, inclusive=False)
    floor = finite_minimum("systematic variance", systematic_variance)
    nugget = finite_minimum("nugget", nugget)
    partial_sill = finite_minimum("partial sill", partial_sill)
    fraction = finite_minimum("sample fraction", sample_fraction)
    if fraction > 1:
        raise AuditInputError("sample fraction must be in [0, 1]")
    point_variance = finite_minimum("point variance", floor + nugget + partial_sill)
    results = []
    for item in scales_ha:
        area = finite_minimum("scale area", item, inclusive=False)
        n_units = max(1.0, finite_minimum("effective units", area / unit))
        side = math.sqrt(area) / 10
        rho = square_mean_correlation(side, range_km, model)
        naive_var = point_variance / n_units
        nugget_mean_var = (1 - fraction) * nugget / n_units
        cov_var = floor + partial_sill * rho + nugget_mean_var
        var_ratio = cov_var / naive_var if naive_var else (1.0 if cov_var == 0 else math.inf)
        naive_se, cov_se = math.sqrt(naive_var), math.sqrt(cov_var)
        naive_total_se, cov_total_se = n_units * naive_se, n_units * cov_se
        if not all(math.isfinite(value) for value in (var_ratio, naive_total_se, cov_total_se)):
            raise AuditInputError("scale calculation exceeds supported numerical precision")
        results.append({
            "area_ha": area, "side_km": side, "n_units_assumed": n_units, "sample_fraction": fraction,
            "mean_spatial_correlation": rho, "nugget_mean_variance": nugget_mean_var,
            "naive_iid_var": naive_var, "cov_aware_var": cov_var,
            "naive_iid_se": naive_se, "cov_aware_se": cov_se,
            "naive_iid_total_se": naive_total_se, "cov_aware_total_se": cov_total_se,
            "false_precision_var_ratio": var_ratio, "false_precision_se_ratio": math.sqrt(var_ratio),
        })
    if not results:
        raise AuditInputError("at least one scale area is required")
    return results


def audit_spatial_aggregation(data, *, lat_col, lon_col, y_true=None, y_pred=None, residual_col=None,
                              block_col=None, grid_deg=2.0, unit_area_ha=0.1, scales_ha=DEFAULT_SCALES_HA,
                              max_lag_km=2000, n_bins=20, model="auto", sample_fraction=0,
                              max_false_precision_ratio=None, chunk=512):
    """Run the spatial aggregation audit on a DataFrame or CSV/Parquet path."""
    if (residual_col is None and (y_true is None or y_pred is None)) or (
        residual_col is not None and (y_true is not None or y_pred is not None)
    ):
        raise AuditInputError("provide a residual column or both observed and predicted columns")
    if model not in (*MODELS, "auto"):
        raise AuditInputError(f"unknown variogram model: {model}")
    threshold = (None if max_false_precision_ratio is None else
                 finite_minimum("maximum false precision ratio", max_false_precision_ratio, inclusive=False))
    frame = data if isinstance(data, pd.DataFrame) else read_table(data, text_columns=[block_col] if block_col else [])
    points = coordinates(frame, lat_col, lon_col)
    if residual_col is not None:
        residuals = numeric_column(frame, residual_col)
    else:
        residuals = numeric_column(frame, y_pred) - numeric_column(frame, y_true)
    if block_col is not None:
        blocks = column(frame, block_col)
    else:
        width = finite_minimum("grid width", grid_deg, inclusive=False)
        if not 1e-9 <= width <= 360:
            raise AuditInputError("grid width must be between 1e-9 and 360 degrees")
        degrees = np.rad2deg(points) + [90, 180]
        degrees[:, 0] = np.minimum(degrees[:, 0], np.nextafter(180.0, 0.0))
        blocks = map(tuple, np.floor(degrees / width).astype(np.int64))
    decomposition = anova_decomposition(residuals, blocks)
    bins = empirical_semivariogram(points, residuals, max_lag_km=max_lag_km, n_bins=n_bins, chunk=chunk)
    fits = fit_variograms(bins)
    selected = min(fits, key=lambda name: fits[name]["weighted_sse"]) if model == "auto" else model
    fit = fits[selected]
    floor = decomposition["systematic_variance_floor"]
    warnings = []
    if floor is None:
        warnings.append("No within-block degrees of freedom. The systematic variance floor is omitted from aggregation.")
    scales = regional_uncertainty(
        scales_ha, unit_area_ha=unit_area_ha, systematic_variance=floor or 0, nugget=fit["nugget"],
        partial_sill=fit["partial_sill"], range_km=fit["range_km"], model=selected, sample_fraction=sample_fraction,
    )
    violations = [item["area_ha"] for item in scales
                  if threshold is not None and item["false_precision_var_ratio"] > threshold]
    if violations:
        warnings.append("The covariance-to-IID variance ratio exceeds the threshold at one or more scales.")
    return {
        "passed": not violations, "decomposition": decomposition, "selected_model": selected,
        "variogram_models": fits, "semivariogram": bins, "scales": scales, "warnings": warnings,
        "systematic_variance_used": floor or 0, "max_false_precision_ratio": threshold,
        "scales_exceeding_threshold_ha": violations,
    }
