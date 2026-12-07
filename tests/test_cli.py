import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from research_guardrails.cli import main


def _table(tmp_path):
    path = tmp_path / "splits.csv"
    path.write_text("split,id,x,y\ntrain,A,1,4\ntrain,B,2,7\nval,C,3,8\ntest,D,4,9\ntest,E,5,2\n", encoding="utf-8")
    return path


def test_global_json_output_before_and_after_subcommand(tmp_path, capsys):
    table = _table(tmp_path)
    output = tmp_path / "summary.json"
    args = ["leakage", "--data", str(table), "--group-col", "id"]
    for invocation in (["--json-out", str(output), *args], [*args, "--json-out", str(output)]):
        assert main(invocation) == 0
        assert json.loads(output.read_text(encoding="utf-8")) == json.loads(capsys.readouterr().out)


def test_usage_and_input_errors(tmp_path, capsys):
    assert main(["gate0"]) == 2
    assert main(["leakage", "--data", str(tmp_path / "missing.csv")]) == 2
    assert main(["bib-audit", "--offline"]) == 2
    assert "no DOIs" in capsys.readouterr().err


def test_fail_report_and_input_preservation(tmp_path, capsys):
    source = tmp_path / "source.txt"
    edited = tmp_path / "edited.txt"
    source.write_text("−0.337 ha", encoding="utf-8")
    edited.write_text("+0.337 ha", encoding="utf-8")
    args = ["gate0", "--source", str(source), "--candidate", str(edited), "--subset-mode"]
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "FAIL"
    assert main([*args, "--json-out", str(source)]) == 2
    assert source.read_text(encoding="utf-8") == "−0.337 ha"


def test_selector_demo_and_adversarial_file_adapter(tmp_path, capsys):
    table = _table(tmp_path)
    pipeline = tmp_path / "leaky.py"
    pipeline.write_text("def predict(X_train, y_train, X_test, y_test):\n    return y_test.to_numpy()\n", encoding="utf-8")
    assert main(["leakage", "--check-selector-csv", str(table), "--target-col", "y"]) == 0
    assert json.loads(capsys.readouterr().out)["max_abs_diff"] == 0
    assert main(["leakage", "--data", str(table), "--target-col", "y", "--pipeline", f"{pipeline}:predict"]) == 1
    assert json.loads(capsys.readouterr().out)["cases"]["reversed_perm"]["max_abs_diff"] == 7


def test_module_pipeline_adapter_import(tmp_path, capsys, monkeypatch):
    path = tmp_path / "guardrails_cli_test_pipeline.py"
    path.write_text("def predict(X_train, y_train, X_test, y_test):\n    return [len(X_train)] * len(X_test)\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert main(["leakage", "--data", str(_table(tmp_path)), "--target-col", "y",
                 "--pipeline", "guardrails_cli_test_pipeline:predict"]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "label_flip"


def test_spatial_parquet_end_to_end(tmp_path, capsys):
    pytest.importorskip("pyarrow")
    table = tmp_path / "spatial.parquet"
    pd.DataFrame({"lat": [0] * 9, "lon": list(range(9)), "error": [i * 0.5 for i in range(9)]}).to_parquet(table)
    args = ["spatial-agg", "--data", str(table), "--lat-col", "lat", "--lon-col", "lon", "--residual-col", "error",
            "--scales-ha", "1,1000", "--max-lag-km", "1000", "--n-bins", "8"]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["scales"][1]["false_precision_var_ratio"] > 10
    assert main([*args, "--max-false-precision-ratio", "10"]) == 1
    assert json.loads(capsys.readouterr().out)["scales_exceeding_threshold_ha"] == [1000]


def test_module_entrypoint_and_bibliography_exit_codes():
    command = [sys.executable, "-B", "-m", "research_guardrails", "bib-audit", "--offline"]
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    root = Path(__file__).resolve().parents[1]
    good = subprocess.run([*command, "--doi", "10.1234/abc"], cwd=root, env=environment,
                          capture_output=True, encoding="utf-8", check=False)
    assert good.returncode == 0 and json.loads(good.stdout)["dois"] == ["10.1234/abc"]
    duplicate = subprocess.run([*command, "--doi", "10.1234/abc", "--doi", "https://doi.org/10.1234/ABC"],
                               cwd=root, env=environment, capture_output=True, encoding="utf-8", check=False)
    assert duplicate.returncode == 1 and json.loads(duplicate.stdout)["status"] == "FAIL"


@pytest.mark.parametrize("command,options,expected", [
    ("causal-hygiene", ["--event-time-col","x","--stratifier-year","0","--survey-time-col","x",
                        "--feature-time-col","x","--distance-col","x","--near-threshold","1"], 0),
    ("causal-hygiene", ["--survey-time-col","x","--feature-year","2020"], 1),
    ("repr-audit", ["--group-col","split","--y-true","x","--y-pred","x","--positive-invalid"], 2),
    ("repr-audit", ["--group-col","split","--y-true","x","--y-pred","x","--physical-col","x",
                    "--require-same-physical-sign","--fold-col","split","--threshold-col","x","--max-label-flip-rate","1"], 0),
    ("repr-audit", ["--group-col","split","--y-true","x","--y-pred","y","--min-within-r2","1"], 1),
    ("leakage", ["--fold-col","id","--group-col","id","--lat-col","x","--lon-col","y","--coord-dedup-meters","0"], 0),
    ("leakage", ["--fold-col","id","--split-col","split"], 2),
    ("leakage", ["--fold-col","id","--target-col","y","--pipeline","missing.py:f"], 2),
    ("causal-hygiene", [], 2), ("repr-audit", [], 2),
    ("causal-hygiene", ["--survey-time-col","x","--feature-year","2020","--cluster-col","id"], 2),
    ("causal-hygiene", ["--survey-time-col","x","--feature-year","2020","--feature-time-col","y"], 2),
    ("repr-audit", ["--max-between-cov-share",".5"], 2),
    ("repr-audit", ["--y-true","x","--y-pred","y","--group-col","id","--require-positive-physical-r"], 2),
])
def test_new_subcommands_and_combined_checks(tmp_path, capsys, command, options, expected):
    output = tmp_path / "report.json"
    args = [command, "--data", str(_table(tmp_path)), *options, "--json-out", str(output)]
    assert main(args) == expected
    captured = capsys.readouterr()
    if expected == 2:
        assert captured.err and not output.exists()
    else:
        def reject_nonfinite(token):
            pytest.fail(f"nonfinite JSON token {token}")
        report = json.loads(captured.out, parse_constant=reject_nonfinite)
        assert report == json.loads(output.read_text(encoding="utf-8"))
        assert report["passed"] == (expected == 0)
        if "--event-time-col" in options:
            assert set(report["checks"]) == {"pretreatment_stratifier","vintage_gap","distance_support"}
        if "--threshold-col" in options:
            assert set(report["checks"]) == {"shortcut_decomposition","frozen_catalogue"}
