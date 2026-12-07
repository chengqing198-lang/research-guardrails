import math

import numpy as np
import pandas as pd
import pytest

from research_guardrails._io import AuditInputError
from research_guardrails.spatial_agg import (
    anova_decomposition, audit_spatial_aggregation, empirical_semivariogram, fit_variograms,
    regional_uncertainty, square_mean_correlation,
)


def test_row_weighted_anova_and_unbiased_floor():
    result = anova_decomposition([0, 2, 3, 5, 7], ["a", "a", "b", "b", "b"])
    assert result["total_mse"] == pytest.approx((0 + 4 + 9 + 25 + 49) / 5)
    assert result["within_block_var"] == pytest.approx(2)
    assert result["systematic_bias_sq"] == pytest.approx(77 / 5)
    assert result["total_mse"] == pytest.approx(result["within_block_var"] + result["systematic_bias_sq"])
    assert result["systematic_variance_floor"] == pytest.approx(77 / 5 - 4 / 3)


def test_unbiased_estimate_is_preserved_before_clipping():
    result = anova_decomposition([-1, 1, -1, 1], [1, 1, 2, 2])
    assert result["systematic_variance_unbiased"] == -1
    assert result["systematic_variance_floor"] == 0
    assert anova_decomposition([1, 2], [1, 2])["systematic_variance_floor"] is None


def test_exact_pair_counts_and_semivariance_across_chunks():
    points = np.deg2rad([[0, 0], [0, 1], [0, 2], [0, 3]])
    for chunk in (1, 2, 8):
        report = empirical_semivariogram(points, [0, 2, 4, 6], max_lag_km=450, n_bins=4, chunk=chunk)
        assert [item["pair_count"] for item in report] == [3, 2, 1, 0]
        assert [item["semivariance"] for item in report] == [2, 8, 18, None]


def test_coincident_points_are_counted_at_lag_zero():
    result = empirical_semivariogram(np.zeros((2, 2)), [0, 2], max_lag_km=50, n_bins=3, chunk=1)
    assert result[0]["pair_count"] == 1
    assert result[0]["lag_km"] == 0
    assert result[0]["semivariance"] == 2


@pytest.mark.parametrize("model", ["spherical", "exponential"])
def test_fit_recovers_exact_synthetic_variogram(model):
    bins = []
    for lag in range(10, 110, 10):
        x = lag / 40
        shape = 1 - math.exp(-x) if model == "exponential" else (1.5 * x - 0.5 * x ** 3 if x < 1 else 1)
        bins.append({"pair_count": 1 + lag, "lag_km": lag, "semivariance": 0.4 + 2 * shape})
    results = fit_variograms(bins)
    fit = results[model]
    assert fit["nugget"] == pytest.approx(0.4, rel=1e-5)
    assert fit["partial_sill"] == pytest.approx(2, rel=1e-5)
    assert fit["range_km"] == pytest.approx(40, rel=1e-5)
    assert fit["nugget_to_sill_ratio"] == pytest.approx(1 / 6, rel=1e-5)
    assert fit["weighted_sse"] == min(result["weighted_sse"] for result in results.values())


def test_analytic_false_precision_variance_is_far_above_ten():
    # A common error of variance 4 plus nugget 1, averaged over 10,000 units.
    result, = regional_uncertainty([1000], unit_area_ha=0.1, systematic_variance=4, nugget=1,
                                   partial_sill=0, range_km=1, model="spherical", sample_fraction=0.2)
    assert result["n_units_assumed"] == 10000
    assert result["cov_aware_var"] == pytest.approx(4 + 0.8 / 10000)
    assert result["naive_iid_var"] == pytest.approx(5 / 10000)
    assert result["false_precision_var_ratio"] == pytest.approx(8000.16)
    assert result["false_precision_se_ratio"] == pytest.approx(math.sqrt(8000.16))
    assert result["cov_aware_total_se"] == pytest.approx(10000 * result["cov_aware_se"])


def test_short_range_square_integral_matches_spherical_polynomial():
    # For range < side the square-distance density is polynomial on the support.
    s = 0.01
    expected = 2 * s ** 2 * (math.pi * 0.1 - 4 * s / 24 + s ** 2 * (3 / 140))
    assert square_mean_correlation(1, s, "spherical") == pytest.approx(expected, rel=1e-10)
    assert square_mean_correlation(1, 1e9, "exponential") == pytest.approx(1, abs=1e-9)


def test_spatially_correlated_model_passes_threshold_only_when_allowed():
    frame = pd.DataFrame({"lat": [0] * 9, "lon": np.arange(9), "residual": np.arange(9), "block": [0] * 9})
    args = dict(lat_col="lat", lon_col="lon", residual_col="residual", block_col="block", max_lag_km=950,
                n_bins=8, scales_ha=[1000], model="spherical")
    result = audit_spatial_aggregation(frame, **args, max_false_precision_ratio=10)
    assert not result["passed"]
    assert result["scales_exceeding_threshold_ha"] == [1000]
    assert result["scales"][0]["false_precision_var_ratio"] > 100
    assert audit_spatial_aggregation(frame, **args)["passed"]


def test_variogram_rejects_unidentifiable_lags():
    with pytest.raises(AuditInputError, match="three populated"):
        fit_variograms([{"pair_count": 1, "lag_km": 1, "semivariance": 0.1}])


def test_census_removes_nugget_only():
    row, = regional_uncertainty([10], nugget=3, partial_sill=1, systematic_variance=2, range_km=100,
                                model="exponential", sample_fraction=1)
    assert row["nugget_mean_variance"] == 0
    assert row["cov_aware_var"] == pytest.approx(2 + row["mean_spatial_correlation"])
