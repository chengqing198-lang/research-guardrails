import json

import numpy as np
import pandas as pd
import pytest

from research_guardrails import audit_distance_support, audit_pretreatment_stratifier, audit_vintage_gap
from research_guardrails._io import AuditInputError, json_text


def test_stratifier_counts_use_only_complete_event_pairs():
    frame = pd.DataFrame({"event": [2019, 2020, 2021, np.nan]})
    options = dict(event_time_col="event", stratifier_year=2020, max_post_treatment_share=1/3)
    result = audit_pretreatment_stratifier(frame, **options)
    assert not result["passed"] and result["n_valid"] == 3
    assert [result[k] for k in ("pre_treatment_rows", "same_period_rows", "post_treatment_rows")] == [1, 1, 1]
    assert [result[k] for k in ("q25_lag", "median_lag", "q75_lag")] == [-.5, 0, .5]
    allowed = audit_pretreatment_stratifier(frame, allow_same_period=True, **options)
    assert allowed["passed"] and allowed["non_pre_treatment_share"] == 2/3
    assert allowed["post_treatment_share"] == 1/3
    assert json.loads(json_text(allowed)) == allowed


def test_iso_utc_order_leap_year_and_float_years():
    frame = pd.DataFrame({"event": pd.to_datetime(["2020-01-01", "2020-07-02"], utc=True),
                          "strat": ["2019-12-31T19:00:00-05:00", "2020.25"]})
    c = audit_pretreatment_stratifier(frame, event_time_col="event", stratifier_time_col="strat")
    assert c["same_period_rows"] == c["pre_treatment_rows"] == 1
    assert not c["passed"] and c["median_lag"] == pytest.approx(-.125)


def test_vintage_defaults_signed_quartiles_and_two_directions_of_break():
    frame = pd.DataFrame({"s": [2018, 2022, 2022, 2020, np.nan], "f": [2022, 2021, 2022, 2019, 2000]})
    c = audit_vintage_gap(frame, survey_time_col="s", feature_time_col="f", sensor_break_year=2022)
    assert [c[k] for k in ("n_valid", "min_gap", "q25_gap", "median_gap", "q75_gap", "max_gap")] == [4,-1,-1,-.5,1,4]
    assert c["median_abs_gap"] == 1 and c["lookahead_share"] == .25
    assert c["within_strict_window_rows"] == 3 and c["within_strict_window_share"] == .75
    assert c["crossing_break_rows"] == 2 and c["crossing_break_share"] == .5
    assert not c["passed"] and c["default_thresholds"]
    assert (c["max_median_abs_gap_years"], c["max_lookahead_share"]) == (2, 0)


def test_vintage_overrides_defaults_and_prefers_survey_interval_for_break():
    frame = pd.DataFrame({"s": [2020, 2022], "end": [2022, 2023]})
    c = audit_vintage_gap(frame, survey_time_col="s", survey_end_time_col="end", feature_year=2010,
                          sensor_break_year=2022, max_lookahead_share=0)
    assert c["passed"] and c["max_median_abs_gap_years"] is None and c["crossing_break_rows"] == 1
    assert not audit_vintage_gap(frame, survey_time_col="s", feature_year=2010)["passed"]
    c = audit_vintage_gap(frame, survey_time_col="s", feature_year=2022, max_median_abs_gap_years=1)
    assert c["passed"] and c["max_lookahead_share"] is None


def test_distance_support_raw_energy_one_sided_reference_and_inclusive_boundaries():
    frame = pd.DataFrame({"d": [0, 2, 5, 7, 9, np.nan], "g": ["a", "a", "b", "b", "c", "c"]}, index=[8]*6)
    c = audit_distance_support(frame, distance_col="d", near_threshold=0, ref_min=5, cluster_col="g")
    assert (c["passed"], c["n_observed"], c["n_near"], c["n_ref"]) == (True, 5, 1, 3)
    assert [c[k] for k in ("min", "p05", "p10", "p25", "p50")] == pytest.approx([0,.4,.8,2,5])
    assert c["largest_cluster_energy_share"] == .5 and c["informative_clusters"] == 2
    c = audit_distance_support(frame, distance_col="d", near_threshold=1, ref_max=0, min_ref_count=2)
    assert not c["passed"] and c["n_ref"] == 1


def test_exponential_energy_and_zero_energy_json():
    frame = pd.DataFrame({"d": [2, 4, 4, 4], "g": [1, 1, 2, 2]})
    opts = dict(distance_col="d", near_threshold=1, cluster_col="g", decay_scale=2)
    c = audit_distance_support(frame, **opts)
    assert not c["passed"] and c["n_near"] == 0 and c["top_cluster_id"] == "1"
    assert c["max_exp_dose"] == pytest.approx(np.exp(-1))
    assert c["largest_cluster_energy_share"] == 1 and c["informative_clusters"] == 1
    c = audit_distance_support(frame.assign(d=5), **opts)
    assert c["informative_clusters"] == 0 and c["top_cluster_id"] is None
    assert json.loads(json_text(c))["largest_cluster_energy_share"] is None


@pytest.mark.parametrize("func,options", [
    (audit_pretreatment_stratifier, {"stratifier_year": 2020}),
    (audit_pretreatment_stratifier, {"event_time_col": "s", "stratifier_year": 2020, "stratifier_time_col": "s"}),
    (audit_pretreatment_stratifier, {"event_time_col": "s", "stratifier_year": 2020, "max_post_treatment_share": 1.1}),
    (audit_vintage_gap, {"survey_time_col": "s", "feature_time_col": "invalid"}),
    (audit_vintage_gap, {"survey_time_col": "s", "feature_year": np.inf}),
    (audit_vintage_gap, {"survey_time_col": "s", "feature_year": 2020, "survey_end_time_col": "end"}),
    (audit_vintage_gap, {"survey_time_col": "empty", "feature_year": 2020}),
    (audit_distance_support, {"distance_col": "end", "near_threshold": 0}),
    (audit_distance_support, {"distance_col": "s", "near_threshold": 1, "ref_min": 2, "ref_max": 1}),
    (audit_distance_support, {"distance_col": "s", "near_threshold": 0, "decay_scale": 0}),
    (audit_distance_support, {"distance_col": "s", "near_threshold": 0, "min_near_count": .5}),
])
def test_invalid_inputs(func, options):
    frame = pd.DataFrame({"s": [2020], "end": [-1], "invalid": ["not-a-date"], "empty": [np.nan]})
    with pytest.raises(AuditInputError):
        func(frame, **options)
