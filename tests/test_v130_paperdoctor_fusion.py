"""Unit & adversarial tests for research-guardrails v1.3.0 (`claim-code`, `page-audit`, `review-ui`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from research_guardrails.cli import main


def _build_repo_and_manuscript(tmp_path: Path, *, boot_in_code: int = 10000, abs_acc: str = "75.1%", opt_in_cfg: str = "AdamW"):
    repo = tmp_path / "repo_tree"
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    (repo / "configs").mkdir(parents=True, exist_ok=True)

    (repo / "scripts" / "train_model.py").write_text(
        f"""SEED = 20261208

class SpatialTrainer:
    def __init__(self, n_folds: int = 5, min_buffer_km: float = 15.0, bootstrap_iters: int = {boot_in_code}):
        self.n_folds = n_folds
        self.min_buffer_km = min_buffer_km
        self.bootstrap_iters = bootstrap_iters
""",
        encoding="utf-8",
    )
    (repo / "configs" / "train.yaml").write_text(
        f"""train:
  optimizer: {opt_in_cfg}
  learning_rate: 0.001
  batch_size: 32
""",
        encoding="utf-8",
    )

    ms = tmp_path / "manuscript.md"
    ms.write_text(
        f"""# Spatial Carbon Verification Across 428 Clusters

## Abstract

Our model reaches {abs_acc} holdout accuracy across 428 spatial clusters (p = 0.0012).

## Methods

We evaluate predictions using 5-fold cross-validation with a 15 km spatial buffer and random seed 20261208 in `scripts/train_model.py`. Optimization uses the AdamW optimizer with learning rate = 0.001 and mini-batch size = 32. Uncertainty intervals use a 10,000-iteration bootstrap.

## Results

Across all 428 clusters, holdout accuracy reaches 75.12% (95% CI: 73.4%–76.8%, p = 0.0012).
""",
        encoding="utf-8",
    )
    return repo, ms


def test_claim_code_happy_path_and_100pct_coverage(tmp_path: Path, capsys):
    repo, ms = _build_repo_and_manuscript(tmp_path)
    idx_out = tmp_path / "code_index.json"
    out_json = tmp_path / "claim_report.json"

    rc = main([
        "claim-code",
        "--manuscript", str(ms),
        "--repo", str(repo),
        "--code-index-out", str(idx_out),
        "--json-out", str(out_json),
    ])
    assert rc == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    capsys.readouterr()
    assert rep["status"] == "PASS"
    assert rep["coverage_rule"]["coverage_complete"] is True
    assert rep["coverage_rule"]["coverage_rate"] == 1.0
    assert rep["summary"]["error"] == 0
    assert idx_out.is_file()
    # Verify code_ref anchors point to actual file:line
    code_refs = [r["code_ref"] for r in rep["results"] if r.get("code_ref")]
    assert any("scripts/train_model.py:" in cr for cr in code_refs)
    assert any("configs/train.yaml:" in cr for cr in code_refs)


def test_claim_code_catches_code_mismatch_and_abstract_orphan(tmp_path: Path, capsys):
    # 1. Code has bootstrap_iters=500 while paper claims 10,000; Abstract claims 89.9% while Results has 75.12%
    repo, ms = _build_repo_and_manuscript(tmp_path, boot_in_code=500, abs_acc="89.9%", opt_in_cfg="Adam")
    rc = main(["claim-code", "--manuscript", str(ms), "--repo", str(repo)])
    out = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert out["status"] == "FAIL"
    assert out["summary"]["error"] >= 2
    reasons = " | ".join(r["reason"] for r in out["results"] if r["status"] in {"error", "warning"})
    assert "bootstrap_iters" in reasons
    assert "89.9%" in reasons
    assert "Adam" in reasons


def test_claim_code_implicit_ablation_gap_and_external_claims_merge(tmp_path: Path, capsys):
    repo, ms = _build_repo_and_manuscript(tmp_path)
    ms.write_text(
        ms.read_text(encoding="utf-8")
        + "\n\n## Additional Methods\n\nWe introduce SpectralMargin loss to regularize boundary curvature.\n",
        encoding="utf-8",
    )
    ext_claims = tmp_path / "ext_claims.json"
    ext_claims.write_text(
        json.dumps({
            "results": [
                {
                    "id": 99,
                    "source": "methods",
                    "quote": "SpatialTrainer initializes fold splits",
                    "claim": "SpatialTrainer class exists in codebase",
                    "evidence_type": ["code"],
                }
            ]
        }),
        encoding="utf-8",
    )
    # Non-strict passes with warning; --strict exits 1 on warning
    assert main(["claim-code", "--manuscript", str(ms), "--repo", str(repo), "--claims-json", str(ext_claims)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["coverage_rule"]["coverage_complete"] is True
    assert rep["summary"]["warning"] >= 1
    assert any(r["id"] == "99" and r["status"] == "pass" for r in rep["results"])

    assert main(["claim-code", "--manuscript", str(ms), "--repo", str(repo), "--strict"]) == 1
    capsys.readouterr()


def test_page_audit_and_review_ui_end_to_end(tmp_path: Path, capsys):
    fitz = pytest.importorskip("fitz")

    # 1. Build a clean 2-page PDF with an embedded vector chart and matching caption
    clean_pdf = tmp_path / "clean_paper.pdf"
    doc = fitz.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 60), "Spatial Carbon Verification Across 428 Clusters", fontsize=15)
    p1.insert_text((50, 95), "Abstract", fontsize=12)
    p1.insert_text((50, 118), "Our model reaches 75.1% holdout accuracy across 428 spatial clusters (p = 0.0012).", fontsize=10)
    p1.insert_text((50, 145), "We evaluate predictions using 5-fold cross-validation with a 15 km spatial buffer", fontsize=10)
    p1.insert_text((50, 162), "and random seed 20261208 in scripts/train_model.py.", fontsize=10)
    # Draw a figure graphic box + adjacent caption on Page 1
    shape = p1.new_shape()
    shape.draw_rect(fitz.Rect(60, 220, 480, 420))
    shape.finish(color=(0.1, 0.3, 0.6), fill=(0.92, 0.95, 0.99), width=1.5)
    shape.commit()
    p1.insert_text((60, 442), "Fig. 1. Spatial cross-validation accuracy across 428 clusters.", fontsize=9.5)
    for idx in range(18):
        p1.insert_text((50, 480 + idx * 16), f" Across all 428 clusters, holdout accuracy reaches 75.12% on stratum {idx + 1}.", fontsize=10)
    doc.save(str(clean_pdf))
    doc.close()

    crop_dir = tmp_path / "crops"
    assert main(["page-audit", "--pdf", str(clean_pdf), "--crop-dir", str(crop_dir)]) == 0
    pl_rep = json.loads(capsys.readouterr().out)
    assert pl_rep["status"] == "PASS"
    assert pl_rep["crop_zoom_count"] >= 1
    assert Path(pl_rep["crop_zooms"][0]["crop_png"]).is_file()

    # 2. Build a defective 2-page PDF: right-margin overflow + detached caption on page 2 + bottom orphan heading
    bad_pdf = tmp_path / "bad_layout.pdf"
    doc2 = fitz.open()
    bp1 = doc2.new_page(width=595, height=842)
    # Overflowing line extending past x=585
    bp1.insert_text((420, 100), "This overflowing equation line extends way past the right physical page margin boundary!", fontsize=11)
    # Bottom graphic on Page 1 without caption
    sh2 = bp1.new_shape()
    sh2.draw_rect(fitz.Rect(60, 560, 480, 730))
    sh2.finish(color=(0.2, 0.2, 0.2), fill=(0.9, 0.9, 0.9), width=1.2)
    sh2.commit()
    # Stranded heading at y=785 near bottom of Page 1
    bp1.insert_text((50, 790), "2. Orphan Section Heading At Page Bottom", fontsize=13)

    bp2 = doc2.new_page(width=595, height=842)
    # Detached caption stranded at top of Page 2!
    bp2.insert_text((50, 72), "Fig. 2. Detached caption stranded on the next page.", fontsize=10)
    for idx in range(25):
        bp2.insert_text((50, 110 + idx * 18), f"Normal body line {idx + 1} on page two filling printable height.", fontsize=10)
    doc2.save(str(bad_pdf))
    doc2.close()

    assert main(["page-audit", "--pdf", str(bad_pdf)]) == 1
    bad_rep = json.loads(capsys.readouterr().out)
    kinds = {r["kind"] for r in bad_rep["results"]}
    assert "margin_overflow_or_clip" in kinds
    assert "detached_caption" in kinds
    assert "heading_orphan_at_bottom" in kinds

    # 3. Build 3-panel interactive offline review workstation (`review-ui`)
    repo, ms = _build_repo_and_manuscript(tmp_path)
    ui_dir = tmp_path / "workstation_out"
    assert main([
        "review-ui",
        "--pdf", str(clean_pdf),
        "--manuscript", str(ms),
        "--repo", str(repo),
        "--out-dir", str(ui_dir),
    ]) == 0
    ui_rep = json.loads(capsys.readouterr().out)
    assert ui_rep["status"] == "PASS"
    assert ui_rep["embedded_code_files"] == 2
    assert ui_rep["pdf_highlighted_findings"] >= 1
    html_file = Path(ui_rep["html_report"])
    assert html_file.is_file()
    html_txt = html_file.read_text(encoding="utf-8")
    assert "scripts/train_model.py" in html_txt
    assert "exportSignOffJson" in html_txt
    assert "https://cdn" not in html_txt  # Strictly 100% offline zero-CDN!
