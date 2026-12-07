import numpy as np
import pandas as pd
import pytest

from research_guardrails._io import AuditInputError
from research_guardrails.leakage import LabelFlipError, assert_label_flip_invariance, audit_split


def test_split_passes_at_exact_embargo_boundary():
    frame = pd.DataFrame({"split": ["train", "val", "test"], "site": ["a", "b", "c"],
                          "time": ["2025-01-01T16:00-08:00", "2025-01-02T03:00Z", "2025-01-04"],
                          "target_end": ["2025-01-02T01:00Z", "2025-01-02T06:00Z", "2025-01-04"]})
    result = audit_split(frame, group_col="site", time_col="time", horizon_hours=1, embargo_hours=2,
                         max_target_ts_col="target_end")
    assert result["passed"]
    assert result["checks"]["temporal_gap"]["gap_hours"] == 3


def test_split_rejects_train_eval_group_overlap():
    frame = pd.DataFrame({"split": ["train", "val", "test"], "site": ["a", "b", "a"]})
    result = audit_split(frame, group_col="site")
    assert not result["passed"]
    assert result["checks"]["group_overlap"]["overlap_groups"] == {"val": [], "test": ["a"]}


def test_split_treats_csv_group_ids_as_literal_strings(tmp_path):
    table = tmp_path / "split.csv"
    table.write_text("split,site\ntrain,001\ntest,1\n", encoding="utf-8")
    assert audit_split(table, group_col="site")["passed"]


def test_fixed_horizon_crosses_cutoff():
    frame = pd.DataFrame({"split": ["train", "test"], "time": [0, 7200]})
    assert not audit_split(frame, time_col="time", horizon_hours=2, embargo_hours=0.01)["passed"]


@pytest.mark.parametrize("boundary,row,end", [("train_to_eval", 0, 7201), ("val_to_test", 1, 14401)])
def test_sequence_targets_cross_cutoff(boundary, row, end):
    frame = pd.DataFrame({"split": ["train", "val", "test"], "time": [0, 7200, 14400], "end": [3600, 10800, 18000]})
    frame.loc[row, "end"] = end
    result = audit_split(frame, time_col="time", horizon_hours=1, max_target_ts_col="end")
    assert not result["passed"]
    assert result["checks"]["temporal_gap"]["passed"]
    assert result["checks"]["sequence_target_cutoff"]["boundaries"][boundary]["crossing_rows"] == 1


def test_haversine_buffer_crosses_antimeridian_and_respects_chunks():
    frame = pd.DataFrame({"split": ["train", "train", "val", "test"], "lat": [0, 0, 0, 0],
                          "lon": [0, 179, 178, -179]})
    fail = audit_split(frame, lat_col="lat", lon_col="lon", min_buffer_km=120, chunk=1)
    assert not fail["passed"]
    spatial = fail["checks"]["spatial_buffer"]
    assert spatial["min_distance_km"] == pytest.approx(111.195, rel=1e-5)
    assert spatial["eval_rows_within_buffer"] == 1
    assert audit_split(frame, lat_col="lat", lon_col="lon", min_buffer_km=110, chunk=2)["passed"]


def test_invalid_split_and_incomplete_buffer_have_input_errors():
    frame = pd.DataFrame({"split": ["train", "unknown"]})
    with pytest.raises(AuditInputError, match="unknown split"):
        audit_split(frame)
    with pytest.raises(AuditInputError, match="supplied together"):
        audit_split(frame, lat_col="lat")


def test_label_flip_isolates_inputs_and_compares_training_outputs():
    train, labels, test = np.array([1, 2]), np.array([3, 4]), np.array([8, 9])
    test_labels = pd.Series([4, 5], index=[9, 10], name="y")
    seen = []

    def pipeline(x, y, z, test_y):
        assert (x == train).all() and (y == labels).all() and (z == test).all()
        assert test_y.index.equals(test_labels.index) and test_y.name == "y"
        seen.append(test_y.tolist())
        x[0], y[0], z[0] = 99, 99, 99
        return {"train_predictions": [3.5, 3.5], "test_predictions": [3.5, 3.5], "routes": ["a", "a"]}

    result = assert_label_flip_invariance(pipeline, train, labels, test, test_labels)
    assert result["max_abs_diff"] == 0.0
    assert seen == [[4, 5], [-4, -5], [5, 4], [0, 0], [1_000_000, 1_000_000]]
    assert train[0] == 1 and labels[0] == 3 and test[0] == 8


def test_leaky_target_standardization_changes_predictions():
    def pipeline(X_train, y_train, X_test, y_test):
        global_mean = np.r_[y_train, y_test].mean()
        global_std = np.r_[y_train, y_test].std()
        return (X_test - global_mean) / global_std

    with pytest.raises(LabelFlipError) as failure:
        assert_label_flip_invariance(pipeline, np.array([1, 2]), [1, 2], np.array([3, 4]), [4, 9])
    assert failure.value.report["cases"]["sign_flip"]["max_abs_diff"] > 0


def test_leaky_target_encoding_changes_categorical_routing_only_on_training():
    def pipeline(X_train, y_train, X_test, y_test):
        encoder = dict(zip(X_test, y_test))
        train_routes = ["high" if encoder[key] > 2 else "low" for key in X_train]
        return {"test_predictions": [1, 1], "training_routing": train_routes}

    with pytest.raises(LabelFlipError) as failure:
        assert_label_flip_invariance(pipeline, ["a", "b"], [0, 0], ["a", "b"], [1, 3])
    assert failure.value.report["cases"]["reversed_perm"]["differences"] == ["output.training_routing: output values changed"]


def test_label_flip_rejects_single_ulp_difference():
    def pipeline(X_train, y_train, X_test, y_test):
        return np.array([1.0 if y_test[0] > 0 else np.nextafter(1.0, 2.0)])

    with pytest.raises(LabelFlipError) as failure:
        assert_label_flip_invariance(pipeline, [0], [1], [0], [1])
    assert failure.value.report["max_abs_diff"] == np.spacing(1.0)


def test_label_flip_rejects_nonfinite_predictions():
    with pytest.raises(LabelFlipError, match="outputs"):
        assert_label_flip_invariance(lambda *args: [np.nan], [0], [1], [0], [1])


@pytest.mark.parametrize("chunk", [1, 2, 512])
def test_coordinate_duplicates_count_cross_fold_edges_rows_and_transitive_clusters(chunk):
    frame = pd.DataFrame({"fold": ["A","B","A","C","D"], "id": ["x","x","z","a","b"],
                          "lat": [0,0,0,90,90], "lon": [179.9998,-180,-179.9998,65,-39]}, index=[3]*5)
    c = audit_split(frame, fold_col="fold", group_col="id", lat_col="lat", lon_col="lon",
                    coord_dedup_meters=25, chunk=chunk)["checks"]
    assert c["group_overlap"] == {"passed": False, "overlap_groups": ["x"], "n_groups": 4, "n_overlap_groups": 1}
    dedup = c["coord_dedup"]
    assert not dedup["passed"] and dedup["cross_split_duplicate_pairs"] == 3
    assert dedup["cross_split_duplicate_rows"] == 5 and dedup["unique_duplicate_clusters"] == 2
    assert dedup["missed_by_group_col"] == 2
    assert {(s["row_a"],s["row_b"]) for s in dedup["sample_pairs"]} == {(0,1),(1,2),(3,4)}
    assert all(s["distance_m"] <= 25 and s["split_a"] != s["split_b"] for s in dedup["sample_pairs"])


def test_binary_duplicates_include_val_test_and_keep_legacy_group_result():
    f = pd.DataFrame({"split":[" Train ","VAL","test"], "lat":[10,0,0], "lon":[0,180,-180], "id":["1","2","2"]})
    c = audit_split(f, group_col="id", lat_col="lat", lon_col="lon", min_buffer_km=1, coord_dedup_meters=0)["checks"]
    assert c["group_overlap"]["passed"] and c["spatial_buffer"]["passed"]
    assert c["coord_dedup"]["sample_pairs"] == [{"row_a":1,"row_b":2,"split_a":"val","split_b":"test",
                                                 "group_a":"2","group_b":"2","distance_m":0}]
    assert audit_split(f) == {"mode":"split","passed":True,"split_counts":{"train":1,"val":1,"test":1},"checks":{}}


def test_sample_cap_and_literal_csv_fold_ids(tmp_path):
    path = tmp_path / "folds.csv"
    path.write_text("fold,lat,lon\n" + "001,0,0\n"*5 + "1,0,0\n"*5)
    c = audit_split(path, fold_col="fold", lat_col="lat", lon_col="lon", coord_dedup_meters=0)
    assert c["split_counts"] == {"001":5,"1":5}
    dedup = c["checks"]["coord_dedup"]
    assert len(dedup["sample_pairs"]) == 10 and dedup["cross_split_duplicate_pairs"] == 25
    assert dedup["missed_by_group_col"] is None and dedup["unique_duplicate_clusters"] == 1


@pytest.mark.parametrize("options", [
    {"coord_dedup_meters":1}, {"lat_col":"x","lon_col":"x","coord_dedup_meters":-1},
    {"fold_col":"single"}, {"fold_col":"f","time_col":"x"}, {"fold_col":"f","lat_col":"x","lon_col":"x","min_buffer_km":1},
    {"fold_col":"missing"},
])
def test_fold_input_errors(options):
    frame = pd.DataFrame({"split":["train","test"],"single":[1,1],"f":[1,2],"x":[0,1]})
    with pytest.raises(AuditInputError):
        audit_split(frame, **options)
