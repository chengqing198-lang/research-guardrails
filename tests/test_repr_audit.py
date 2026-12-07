import json

import numpy as np
import pandas as pd
import pytest

from research_guardrails import audit_frozen_catalogue, audit_shortcut_decomposition
from research_guardrails._io import AuditInputError, json_text


def test_unbalanced_group_covariance_and_predictive_skill_against_independent_formulas():
    frame = pd.DataFrame({"g": list("aaabbbbc"), "y": [0,1,2,5,7,6,8,1], "p": [1,0,2,6,5,7,8,4],
                          "x": [3,1,0,7,5,8,9,np.nan]}, index=[10]*8)
    c = audit_shortcut_decomposition(frame, group_col="g", y_true="y", y_pred="p", physical_col="x")
    groups = [part for _, part in frame.dropna().groupby("g")]
    size = np.array([3, 4])
    means = np.array([part[["y", "p", "x"]].mean() for part in groups])
    y, p, x = frame.dropna()[["y","p","x"]].to_numpy().T
    def r2(obs, pred, weights):
        sst = np.sum(weights * (obs - np.average(obs, weights=weights))**2)
        return 1 - np.sum(weights * (obs - pred)**2) / sst
    assert (c["n_rows"], c["n_groups"]) == (7, 2)
    assert c["pooled_r2"] == pytest.approx(r2(y, p, np.ones(7)))
    assert c["pooled_rmse"] == pytest.approx(np.mean((p-y)**2)**.5)
    assert c["between_group_r2"] == pytest.approx(r2(means[:,0], means[:,1], np.ones(2)))
    assert c["between_group_r2_weighted"] == pytest.approx(r2(means[:,0], means[:,1], size))
    demeaned = np.vstack([part[["y","p","x"]] - part[["y","p","x"]].mean() for part in groups]).T
    assert c["within_group_r2"] == pytest.approx(r2(*demeaned[:2], np.ones(7)))
    assert c["within_group_r"] == pytest.approx(np.corrcoef(*demeaned[:2])[0,1])
    assert c["total_cov"] == pytest.approx(np.cov(p, x, ddof=0)[0,1])
    assert c["between_cov"] == pytest.approx(np.cov(means[:,1], means[:,2], ddof=0, fweights=size)[0,1])
    assert c["within_cov"] == pytest.approx(np.average([np.cov(g.p,g.x,ddof=0)[0,1] for g in groups], weights=size))
    assert c["identity_residual_abs"] < 1e-14
    assert json.loads(json_text(c)) == c


def test_physical_sign_and_share_gates_are_independent_and_inclusive():
    frame = pd.DataFrame({"g": [1,1,2,2], "y": [0,2,4,6], "p": [1,1,-1,-1], "x": [0,2,4,6]})
    opts = dict(group_col="g", y_true="y", y_pred="p", physical_col="x")
    c = audit_shortcut_decomposition(frame, **opts, max_between_cov_share=1)
    assert c["passed"] and c["between_cov_share"] == 1
    default = audit_shortcut_decomposition(frame, **opts)
    assert not default["passed"] and default["max_between_cov_share"] == .9
    assert c["pooled_physical_r"] < 0 and c["obs_physical_r"] > 0
    for gate in ({"max_between_cov_share": .99}, {"require_positive_physical_r": True},
                 {"require_same_physical_sign": True}, {"min_within_r2": .01}):
        assert not audit_shortcut_decomposition(frame, **opts, **gate)["passed"]
    assert audit_shortcut_decomposition(frame.assign(p=-frame.y), **opts)["within_group_r2"] == -3
    assert not audit_shortcut_decomposition(frame.assign(p=-frame.y), **opts)["passed"]


def test_degenerate_correlations_are_null_and_required_undefined_metrics_fail():
    frame = pd.DataFrame({"g": [1,2], "y": [1,2], "x": [2,2]})
    opts = dict(group_col="g", y_true="y", y_pred="y", physical_col="x")
    c = audit_shortcut_decomposition(frame, **opts)
    assert not c["passed"] and c["within_group_r2"] is None
    assert c["pooled_physical_r"] is c["between_cov_share"] is None
    assert audit_shortcut_decomposition(frame, **opts, max_between_cov_share=0)["passed"]
    assert not audit_shortcut_decomposition(frame, **opts, require_same_physical_sign=True)["passed"]
    assert json.loads(json_text(c)) == c


def test_occupancy_excludes_held_cells_deduplicates_taxa_and_tracks_unknowns():
    frame = pd.DataFrame([
        ("A","s1","t","1"), ("A","s1","t","1"), ("A","s1","only-A","1"),
        ("A","s2","unseen","2"), ("B","s3","t","2"), ("B","s3","n","3"), ("C","s4","n","3"),
    ], columns=["fold","site","taxon","cell"])
    opts = dict(fold_col="fold", site_col="site", taxon_col="taxon", cell_col="cell", narrow_max_cells=1,
                deficit_threshold=.75)
    c = audit_frozen_catalogue(frame, **opts)
    assert c["n_sites"] == 4 and c["sites_with_unseen_taxa"] == 2 and c["unclassifiable_sites"] == 1
    assert c["classifiable_sites"] == 3 and c["label_flips"] == 2 and c["label_flip_rate"] == 2/3
    assert not c["passed"] and audit_frozen_catalogue(frame, **opts, max_label_flip_rate=2/3)["passed"]
    assert json.loads(json_text(c)) == c


def test_all_unknown_sites_and_site_fold_conflicts():
    frame = pd.DataFrame({"f": [1,2], "s": ["s1","s2"], "t": ["a","b"]})
    opts = dict(fold_col="f", site_col="s", taxon_col="t", cell_col="s")
    c = audit_frozen_catalogue(frame, **opts)
    assert not c["passed"] and c["unclassifiable_share"] == 1 and c["label_flip_rate"] is None
    with pytest.raises(AuditInputError, match="each site"):
        audit_frozen_catalogue(frame.assign(s="same"), **opts)


def test_thresholds_freeze_outside_fold_deal_with_ties_and_report_drift():
    frame = pd.DataFrame({"f": ["a","a","b","b","c",None], "x": [0,1,2,3,2,999]})
    c = audit_frozen_catalogue(frame, fold_col="f", threshold_col="x")
    assert c["full_cutoff"] == 2 and c["n_rows"] == 5
    assert [row["train_cutoff"] for row in c["fold_cutoffs"]] == [2,1,1.5]
    assert [row["cutoff_drift"] for row in c["fold_cutoffs"]] == [0,-1,-.5]
    assert c["passed"] and c["label_flip_rate"] == 0
    frame = pd.DataFrame({"f": ["a","b","b","b"], "x": [2,0,1,4]})
    c = audit_frozen_catalogue(frame, fold_col="f", threshold_col="x", quantile_cutoff=.25)
    assert not c["passed"] and c["label_flips"] == 1 and c["label_flip_rate"] == .25
    assert json.loads(json_text(c)) == c


@pytest.mark.parametrize("options", [
    {"threshold_col":"x","taxon_col":"t"}, {"threshold_col":"x","quantile_cutoff":1.01},
    {"site_col":"s","taxon_col":"t"}, {"threshold_col":"x","max_label_flip_rate":-1},
    {"site_col":"s","taxon_col":"t","cell_col":"s","narrow_max_cells":0},
])
def test_catalogue_usage_errors(options):
    with pytest.raises(AuditInputError):
        audit_frozen_catalogue(pd.DataFrame({"f":[1,2],"x":[0,1]}), fold_col="f", **options)


def test_catalogue_rejects_empty_training_fold_and_nonfinite_measurements():
    with pytest.raises(AuditInputError, match="two nonempty folds"):
        audit_frozen_catalogue(pd.DataFrame({"f":[1,1],"x":[0,1]}), fold_col="f", threshold_col="x")
    with pytest.raises(AuditInputError, match="finite"):
        audit_frozen_catalogue(pd.DataFrame({"f":[1,2],"x":[0,np.inf]}), fold_col="f", threshold_col="x")
