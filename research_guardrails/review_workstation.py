"""Offline 3-panel bidirectional review workstation (PDF Highlights <-> Code Viewer <-> WHERE/WHY/HOW Cards).

Zero external CDN or server dependencies (`file://` compatible):
  - Left Panel  : Rendered PDF pages with permanent clickable colored highlight boxes (`pass`/`warning`/`error`)
                  plus `Shift + Drag` custom human bounding-box annotation.
  - Middle Panel: Replication codebase file tree & line-numbered code viewer; clicking any card with a
                  `path/to/file.ext:line[-end]` reference jumps straight to and highlights those lines.
  - Right Panel : SVG summary donut, filter pills, `WHERE / WHY / HOW` cards, non-destructive human
                  `✓ / ✗ / ?` verdict buttons & inline notes persisted in `localStorage`, and 1-click
                  `Export Sign-Off JSON`.
"""

from __future__ import annotations

import html as html_mod
import json
from pathlib import Path
import re
from typing import Any

from ._io import AuditInputError, write_json
from .code_claim_audit import audit_claims_and_code, index_codebase
from .page_layout_audit import audit_page_layout

CODE_REF_RE = re.compile(r"^\s*([A-Za-z0-9_./-]+\.[A-Za-z0-9_]+):(\d+)(?:-(\d+))?")
LATEX_MATH_RE = re.compile(r"\$[^$]*\$")
LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})*")
WS_RE = re.compile(r"\s+")

TEXT_CODE_EXTS = frozenset({
    ".py", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".md", ".tex", ".sh", ".bat", ".ps1", ".cff", ".txt", ".r", ".sql",
})


def _strip_code_prefix(quote: Any) -> str:
    if isinstance(quote, list):
        return " ".join(str(x) for x in quote if x)
    s = str(quote or "").strip()
    if "\n\n" in s and CODE_REF_RE.match(s):
        return s.split("\n\n", 1)[1].strip()
    return s


def _quote_candidates(raw_quote: str) -> list[str]:
    if not raw_quote or len(raw_quote.strip()) < 4:
        return []
    q = raw_quote.strip()
    norm = (
        q.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("–", "-")
        .replace("—", "-")
        .replace("−", "-")
        .replace("\u00a0", " ")
    )
    cleaned = LATEX_CMD_RE.sub(" ", LATEX_MATH_RE.sub(" ", norm))
    cleaned = WS_RE.sub(" ", cleaned).strip()

    cands: list[str] = []
    seen: set[str] = set()

    def _push(s: str, min_len: int = 6) -> None:
        s = s.strip().rstrip(",.;:!?")
        if len(s) >= min_len and s not in seen:
            seen.add(s)
            cands.append(s)

    _push(q[:85])
    _push(norm[:85])
    _push(cleaned[:85])
    _push(cleaned[:45])

    tokens = [t.strip(".,;:!?()[]{}\"'`*") for t in (cleaned or norm).split()]
    tokens = [t for t in tokens if t]
    for k in (7, 5, 4, 3):
        if len(tokens) >= k:
            _push(" ".join(tokens[:k]), min_len=8)
    if len(tokens) >= 6:
        mid = len(tokens) // 2
        _push(" ".join(tokens[mid : mid + 4]), min_len=8)
    return cands


def _column_bucket(pw: float, r) -> str:
    if r.x0 < pw * 0.42 and r.x1 > pw * 0.58:
        return "full"
    return "left" if (r.x0 + r.x1) * 0.5 < pw * 0.5 else "right"


def locate_quote_in_pdf(doc, quote_text: str, preferred_page: int | None = None) -> dict[str, Any] | None:
    """Locate `quote_text` inside an open PyMuPDF `doc`, returning 1-based page and `[x0, y0, x1, y1]` pt bbox."""
    candidates = _quote_candidates(quote_text)
    if not candidates:
        return None

    page_order = list(range(len(doc)))
    if preferred_page is not None and 1 <= preferred_page <= len(doc):
        p0 = preferred_page - 1
        page_order = [p0, *[i for i in page_order if i != p0]]

    for cand in candidates:
        for p_idx in page_order:
            page = doc[p_idx]
            hits = page.search_for(cand)
            if not hits:
                continue
            pw = float(page.rect.width)
            first = hits[0]
            col0 = _column_bucket(pw, first)
            ux0, uy0, ux1, uy1 = float(first.x0), float(first.y0), float(first.x1), float(first.y1)
            for rect in hits[1:6]:
                col_r = _column_bucket(pw, rect)
                if (col0 == "full" or col_r == "full" or col0 == col_r) and abs(float(rect.y0) - uy1) <= 28.0:
                    ux0 = min(ux0, float(rect.x0))
                    uy0 = min(uy0, float(rect.y0))
                    ux1 = max(ux1, float(rect.x1))
                    uy1 = max(uy1, float(rect.y1))
            return {
                "page": p_idx + 1,
                "bbox_pt": [round(ux0, 2), round(uy0, 2), round(ux1, 2), round(uy1, 2)],
                "matched_query": cand,
            }
    return None


def _normalize_report_items(report_obj: dict[str, Any], default_gate: str) -> list[dict[str, Any]]:
    """Normalize findings from rg-audit (`claim-code`, `page-audit`, `gate0`, `bib-audit`, `fig-audit`),
    HoloCadence-1D (`paper-ai-detector`), or PaperDoctor (`check_*.json`) into a unified card list.
    """
    cmd = str(report_obj.get("command") or default_gate)
    items: list[dict[str, Any]] = []

    # 1. Standard `results` array (`claim-code`, `page-audit`, PaperDoctor `check_*.json`)
    if isinstance(report_obj.get("results"), list):
        for idx, r in enumerate(report_obj["results"], 1):
            if not isinstance(r, dict):
                continue
            raw_q = r.get("quote", "")
            code_ref = r.get("code_ref")
            if not code_ref and isinstance(raw_q, str):
                m_cr = CODE_REF_RE.match(raw_q)
                if m_cr:
                    end_part = f"-{m_cr.group(3)}" if m_cr.group(3) else ""
                    code_ref = f"{m_cr.group(1)}:{m_cr.group(2)}{end_part}"
            status = str(r.get("status", "warning")).lower()
            if status not in {"pass", "warning", "error"}:
                status = "warning"
            items.append({
                "uid": "",
                "orig_id": str(r.get("id", f"{cmd}-{idx}")),
                "gate": cmd,
                "section": str(r.get("source") or r.get("kind") or (f"Page {r['page']}" if "page" in r else cmd)),
                "status": status,
                "claim": str(r.get("claim") or r.get("kind") or r.get("raw_text") or r.get("reason") or "")[:260],
                "quote": _strip_code_prefix(raw_q),
                "raw_quote": raw_q if isinstance(raw_q, str) else ", ".join(str(x) for x in raw_q),
                "code_ref": code_ref,
                "reason": str(r.get("reason") or ""),
                "suggest": str(r.get("suggest") or ""),
                "page": r.get("page"),
                "bbox_pt": r.get("bbox_pt"),
            })
        return items

    # 2. HoloCadence-1D (`paper-ai-detector`) scan JSON
    if "document_level" in report_obj and "segment_localization" in report_obj:
        seg = report_obj["segment_localization"]
        sents_by_idx = {int(s["sentence_idx"]): s for s in seg.get("sentences", []) if "sentence_idx" in s}
        for p in seg.get("paragraphs", []):
            tier = p.get("risk_tier")
            if tier not in {"HIGH_RISK_1PCT", "ELEVATED_RISK_5PCT"}:
                continue
            s0 = int(p.get("sent_start") or 1)
            first_txt = sents_by_idx.get(s0, {}).get("text", "")
            prob = p.get("para_ai_prob")
            prob_s = f"{prob:.3f}" if isinstance(prob, (int, float)) else "flagged"
            items.append({
                "uid": "",
                "orig_id": f"HC-P{p.get('paragraph_idx', s0)}",
                "gate": "holocadence-1d",
                "section": str(p.get("section") or "Prose"),
                "status": "error" if tier == "HIGH_RISK_1PCT" else "warning",
                "claim": f"Paragraph {p.get('paragraph_idx')} (sentences {p.get('sent_start')}–{p.get('sent_end')}) structural cadence risk ({tier})",
                "quote": first_txt,
                "raw_quote": first_txt,
                "code_ref": None,
                "reason": f"HoloCadence-1D paragraph-adaptive score ({prob_s}) exceeds conformal threshold ({tier}).",
                "suggest": "Apply single-pass 3-tier Anchor–Elaboration–Derivation cadence repair guided by 15-channel IG drivers.",
                "page": None,
                "bbox_pt": None,
            })
        return items

    # 3. `rg-audit fig-audit` JSON (`repair_actions`)
    if cmd == "fig-audit" or "repair_actions" in report_obj:
        figs = report_obj.get("figures") if isinstance(report_obj.get("figures"), list) else [report_obj]
        for f_obj in figs:
            fname = Path(str(f_obj.get("figure", "figure"))).name
            for a_i, act in enumerate(f_obj.get("repair_actions", []), 1):
                sev = "error" if act.get("severity") == "error" else "warning"
                elems = act.get("elements") or [fname]
                q_str = str(elems[0]) if elems else fname
                items.append({
                    "uid": "",
                    "orig_id": f"FIG-{a_i:02d}",
                    "gate": "fig-audit",
                    "section": fname,
                    "status": sev,
                    "claim": f"{fname}: {act.get('channel', 'layout')} ({act.get('code', 'check')})",
                    "quote": q_str,
                    "raw_quote": q_str,
                    "code_ref": None,
                    "reason": f"Measured {act.get('measured')} vs target {act.get('target')}.",
                    "suggest": str(act.get("fix_hint") or "Adjust figure coordinates or typography."),
                    "page": None,
                    "bbox_pt": None,
                })
        return items

    # 4. `rg-audit gate0` or `bib-audit` fallback summary item
    passed = bool(report_obj.get("passed", report_obj.get("status") == "PASS"))
    items.append({
        "uid": "",
        "orig_id": f"{cmd.upper()}-01",
        "gate": cmd,
        "section": "Whole Manuscript",
        "status": "pass" if passed else "error",
        "claim": f"{cmd} automated guardrail verification",
        "quote": "",
        "raw_quote": "",
        "code_ref": None,
        "reason": "All checks passed." if passed else f"{cmd} reported violations; inspect JSON details.",
        "suggest": "" if passed else f"Resolve {cmd} violations before submission.",
        "page": None,
        "bbox_pt": None,
    })
    return items


def _collect_code_files(repo_dir: Path | None, max_file_bytes: int = 180_000, max_total_bytes: int = 2_400_000) -> dict[str, str]:
    if repo_dir is None or not Path(repo_dir).is_dir():
        return {}
    root = Path(repo_dir)
    bundle: dict[str, str] = {}
    used = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        parts = p.relative_to(root).parts
        if any(seg in {".git", "__pycache__", "node_modules", ".venv", "venv", "build", "dist"} for seg in parts):
            continue
        if p.suffix.lower() not in TEXT_CODE_EXTS and p.name not in {"LICENSE", "Makefile", ".gitignore"}:
            continue
        sz = p.stat().st_size
        if sz > max_file_bytes or used + sz > max_total_bytes:
            continue
        try:
            bundle[p.relative_to(root).as_posix()] = p.read_text(encoding="utf-8-sig", errors="replace")
            used += sz
        except OSError:
            continue
    return bundle


def _donut_svg(n_pass: int, n_warn: int, n_err: int) -> str:
    total = max(1, n_pass + n_warn + n_err)
    r = 34.0
    circ = 2.0 * 3.14159265 * r
    segs = [
        (n_err, "#ef4444"),
        (n_warn, "#f59e0b"),
        (n_pass, "#10b981"),
    ]
    offset = 0.0
    circles = [f'<circle cx="44" cy="44" r="{r}" fill="none" stroke="#e5e7eb" stroke-width="11"/>']
    for count, color in segs:
        if count <= 0:
            continue
        dash = circ * (count / total)
        circles.append(
            f'<circle cx="44" cy="44" r="{r}" fill="none" stroke="{color}" stroke-width="11" '
            f'stroke-dasharray="{dash:.2f} {circ:.2f}" stroke-dashoffset="{-offset:.2f}" '
            f'transform="rotate(-90 44 44)"/>'
        )
        offset += dash
    circles.append(
        f'<text x="44" y="48" text-anchor="middle" font-size="14" font-weight="700" fill="#111827">{n_pass + n_warn + n_err}</text>'
    )
    return f'<svg width="88" height="88" viewBox="0 0 88 88">{"".join(circles)}</svg>'


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Research Guardrails v1.3 · Review Workstation — __TITLE__</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; background: #0f172a; color: #111827; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
header { height: 48px; background: #ffffff; border-bottom: 1px solid #e2e8f0; display: flex; align-items: center; justify-content: space-between; padding: 0 16px; flex-shrink: 0; }
header .brand { display: flex; align-items: center; gap: 10px; font-weight: 800; font-size: 15px; color: #0f172a; }
header .brand .pill { background: #eef2ff; color: #4338ca; font-size: 11px; padding: 2px 8px; border-radius: 999px; font-weight: 700; }
header .actions { display: flex; align-items: center; gap: 8px; }
header button { font-size: 12px; font-weight: 600; padding: 5px 11px; border-radius: 6px; border: 1px solid #cbd5e1; background: #fff; color: #1e293b; cursor: pointer; }
header button.primary { background: #4f46e5; color: #fff; border-color: #4f46e5; }
header button:hover { opacity: 0.92; }

.workspace { flex: 1; display: grid; grid-template-columns: 34% 33% 33%; height: calc(100vh - 48px); overflow: hidden; }

/* Left Panel: PDF Pages & BBox Overlays */
.panel-pdf { background: #141821; overflow-y: auto; padding: 14px; border-right: 1px solid #262c3a; }
.pdf-hint-bar { color: #94a3b8; font-size: 11px; margin-bottom: 10px; display: flex; justify-content: space-between; }
.pdf-page-wrap { position: relative; margin: 0 auto 16px auto; background: #fff; box-shadow: 0 6px 18px rgba(0,0,0,0.45); border-radius: 3px; overflow: hidden; user-select: none; }
.pdf-page-wrap img { display: block; width: 100%; height: auto; pointer-events: none; }
.page-badge { position: absolute; top: 6px; left: 6px; background: rgba(15,23,42,0.72); color: #f8fafc; font-size: 10px; font-weight: 700; padding: 2px 6px; border-radius: 4px; z-index: 4; pointer-events: none; }
.hl-box { position: absolute; border: 2px solid; cursor: pointer; z-index: 5; border-radius: 2px; transition: transform 0.12s, box-shadow 0.15s; }
.hl-box.pass { border-color: #10b981; background: rgba(16,185,129,0.14); }
.hl-box.warning { border-color: #f59e0b; background: rgba(245,158,11,0.18); }
.hl-box.error { border-color: #ef4444; background: rgba(239,68,68,0.20); }
.hl-box.human { border-color: #4f46e5; border-style: dashed; background: rgba(79,70,229,0.16); }
.hl-box.active { box-shadow: 0 0 0 3px #6366f1, 0 4px 14px rgba(0,0,0,0.4); z-index: 9; }
.hl-tag { position: absolute; top: -17px; left: -2px; font-size: 10px; font-weight: 800; color: #fff; padding: 1px 5px; border-radius: 4px; white-space: nowrap; }
.hl-box.pass .hl-tag { background: #059669; }
.hl-box.warning .hl-tag { background: #d97706; }
.hl-box.error .hl-tag { background: #dc2626; }
.hl-box.human .hl-tag { background: #4f46e5; }
.rubberband { position: absolute; border: 2px dashed #4f46e5; background: rgba(79,70,229,0.15); pointer-events: none; z-index: 12; }

/* Middle Panel: Code Tree & Code Viewer */
.panel-code { background: #1b1f2a; color: #e2e8f0; display: flex; flex-direction: column; overflow: hidden; border-right: 1px solid #2d3343; }
.code-toolbar { padding: 8px 12px; background: #141821; border-bottom: 1px solid #262c3a; display: flex; align-items: center; gap: 8px; flex-shrink: 0; }
.code-toolbar button { background: #262c3a; color: #cbd5e1; border: 1px solid #374151; border-radius: 5px; padding: 4px 10px; font-size: 12px; font-weight: 600; cursor: pointer; }
.code-toolbar button.active { background: #3b82f6; color: #fff; border-color: #3b82f6; }
.code-path-pill { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; color: #93c5fd; background: rgba(59,130,246,0.14); padding: 3px 8px; border-radius: 4px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }
.code-tree-view { flex: 1; overflow-y: auto; padding: 10px; }
.tree-filter { width: 100%; padding: 6px 9px; border-radius: 5px; border: 1px solid #374151; background: #111827; color: #f1f5f9; font-size: 12px; margin-bottom: 8px; }
.tree-item { padding: 5px 8px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; color: #cbd5e1; border-radius: 4px; cursor: pointer; display: flex; justify-content: space-between; }
.tree-item:hover { background: #262c3a; color: #fff; }
.tree-item.selected { background: rgba(59,130,246,0.22); color: #93c5fd; font-weight: 600; }
.code-file-view { flex: 1; overflow: auto; padding: 8px 0; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; line-height: 1.55; display: none; }
.code-line { display: flex; padding: 0 12px; white-space: pre; }
.code-line.hl { background: rgba(245,158,11,0.22); border-left: 3px solid #f59e0b; }
.ln-num { width: 42px; color: #64748b; text-align: right; padding-right: 12px; user-select: none; flex-shrink: 0; }
.ln-txt { color: #e2e8f0; }

/* Right Panel: Summary + WHERE/WHY/HOW Cards */
.panel-findings { background: #f8fafc; overflow-y: auto; padding: 14px; }
.paper-title { font-size: 15px; font-weight: 800; color: #0f172a; line-height: 1.35; margin-bottom: 12px; }
.summary-box { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 12px; display: flex; align-items: center; gap: 14px; margin-bottom: 10px; }
.legend-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; flex: 1; font-size: 12px; }
.stat-chip { padding: 6px 8px; border-radius: 6px; background: #f1f5f9; text-align: center; }
.stat-chip .n { font-size: 15px; font-weight: 800; display: block; }
.stat-chip.err .n { color: #dc2626; }
.stat-chip.warn .n { color: #d97706; }
.stat-chip.ok .n { color: #059669; }

.filter-bar { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 12px; }
.f-pill { font-size: 11px; font-weight: 700; padding: 4px 9px; border-radius: 999px; border: 1px solid #cbd5e1; background: #fff; color: #334155; cursor: pointer; }
.f-pill.active { background: #0f172a; color: #fff; border-color: #0f172a; }

.card { background: #ffffff; border: 1.5px solid #e2e8f0; border-radius: 8px; padding: 11px 12px; margin-bottom: 10px; box-shadow: 3px 3px 0 #e2e8f0; transition: border-color 0.15s; }
.card.active { border-color: #4f46e5; box-shadow: 3px 3px 0 #c7d2fe; }
.card-head { display: flex; align-items: center; flex-wrap: wrap; gap: 6px; margin-bottom: 7px; }
.badge { font-size: 10px; font-weight: 800; text-transform: uppercase; padding: 2px 7px; border-radius: 4px; color: #fff; }
.badge.pass { background: #10b981; }
.badge.warning { background: #f59e0b; }
.badge.error { background: #ef4444; }
.badge.human { background: #4f46e5; }
.gate-chip { font-size: 10px; font-weight: 700; background: #e2e8f0; color: #334155; padding: 2px 6px; border-radius: 4px; }
.loc-chip { font-size: 10px; font-weight: 700; background: #eff6ff; color: #1d4ed8; padding: 2px 6px; border-radius: 4px; cursor: pointer; }
.code-chip { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 10px; font-weight: 700; background: #fef3c7; color: #92400e; padding: 2px 6px; border-radius: 4px; cursor: pointer; }
.verdict-btns { margin-left: auto; display: inline-flex; gap: 4px; }
.v-btn { width: 22px; height: 22px; border-radius: 50%; border: 1.5px solid #cbd5e1; background: #fff; font-size: 11px; font-weight: 800; cursor: pointer; line-height: 19px; text-align: center; }
.v-btn.ok { color: #059669; border-color: #10b981; }
.v-btn.bad { color: #dc2626; border-color: #ef4444; }
.v-btn.doubt { color: #d97706; border-color: #f59e0b; }
.v-btn.ok.on { background: #10b981; color: #fff; }
.v-btn.bad.on { background: #ef4444; color: #fff; }
.v-btn.doubt.on { background: #f59e0b; color: #fff; }

.claim-title { font-size: 13px; font-weight: 700; color: #0f172a; margin-bottom: 8px; line-height: 1.4; cursor: pointer; }
.triple-block { border-radius: 6px; padding: 7px 9px; margin-top: 6px; font-size: 12px; line-height: 1.45; }
.triple-block .lbl { font-size: 10px; font-weight: 800; letter-spacing: 0.4px; display: block; margin-bottom: 2px; }
.blk-where { background: #f8fafc; border: 1px solid #e2e8f0; color: #334155; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; }
.blk-where .lbl { color: #475569; font-family: inherit; }
.blk-why { background: #fffbeb; border: 1px solid #fde68a; color: #78350f; }
.blk-why .lbl { color: #b45309; }
.blk-how { background: #ecfdf5; border: 1px solid #a7f3d0; color: #064e3b; }
.blk-how .lbl { color: #047857; }
.human-note { width: 100%; margin-top: 7px; padding: 5px 8px; font-size: 11px; border: 1px dashed #cbd5e1; border-radius: 5px; background: #fcfcff; color: #1e293b; resize: vertical; min-height: 28px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>Research Guardrails v1.3 · Review Workstation</span>
    <span class="pill">Offline Bidirectional PDF ↔ Code ↔ Gate Audit</span>
  </div>
  <div class="actions">
    <button onclick="exportSignOffJson()" class="primary">Export Sign-Off JSON</button>
    <button onclick="resetHumanState()">Reset Local Edits</button>
  </div>
</header>

<div class="workspace">
  <div class="panel-pdf" id="pdfPanel">
    <div class="pdf-hint-bar">
      <span>Click any colored box to jump to finding</span>
      <span>Hold <b>Shift + Drag</b> on page to add custom note</span>
    </div>
    <div id="pdfPagesContainer"></div>
  </div>

  <div class="panel-code">
    <div class="code-toolbar">
      <button id="btnTree" class="active" onclick="showCodeTab('tree')">Code Tree (__CODE_COUNT__)</button>
      <button id="btnViewer" onclick="showCodeTab('viewer')">Code Viewer</button>
      <span class="code-path-pill" id="activeCodePath">Select a file or click a code badge</span>
    </div>
    <div class="code-tree-view" id="codeTreeView">
      <input class="tree-filter" id="treeSearch" placeholder="Filter repository files..." oninput="renderCodeTree()">
      <div id="treeList"></div>
    </div>
    <div class="code-file-view" id="codeFileView"></div>
  </div>

  <div class="panel-findings" id="findingsPanel">
    <div class="paper-title">__TITLE__</div>
    <div class="summary-box">
      __DONUT_SVG__
      <div class="legend-grid">
        <div class="stat-chip err"><span class="n" id="cntErr">__N_ERR__</span>Errors</div>
        <div class="stat-chip warn"><span class="n" id="cntWarn">__N_WARN__</span>Warnings</div>
        <div class="stat-chip ok"><span class="n" id="cntPass">__N_PASS__</span>Passed</div>
      </div>
    </div>
    <div class="filter-bar" id="filterBar"></div>
    <div id="cardsContainer"></div>
  </div>
</div>

<script>
const STORAGE_KEY = __STORAGE_KEY_JSON__;
const PAGES_META = __PAGES_META_JSON__;
const FINDINGS = __FINDINGS_JSON__;
const CODE_FILES = __CODE_FILES_JSON__;

let humanState = { verdicts: {}, notes: {}, customBoxes: [] };
try {
  const saved = localStorage.getItem(STORAGE_KEY);
  if (saved) humanState = Object.assign(humanState, JSON.parse(saved));
} catch (e) {}

let activeFilter = "all";
let activeUid = null;
let selectedFile = null;

function saveState() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(humanState)); } catch (e) {}
}

function esc(s) {
  return String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function allFindings() {
  return FINDINGS.concat(humanState.customBoxes || []);
}

function renderPdfPages() {
  const wrap = document.getElementById("pdfPagesContainer");
  wrap.innerHTML = "";
  const byPage = {};
  for (const f of allFindings()) {
    if (f.page && f.rect_pct) {
      (byPage[f.page] = byPage[f.page] || []).push(f);
    }
  }
  for (const pm of PAGES_META) {
    const div = document.createElement("div");
    div.className = "pdf-page-wrap";
    div.id = "pdf-page-" + pm.page;
    div.dataset.page = pm.page;
    let boxesHtml = `<span class="page-badge">Page ${pm.page}</span>`;
    for (const f of (byPage[pm.page] || [])) {
      const r = f.rect_pct;
      const cls = f.is_human ? "human" : f.status;
      boxesHtml += `<div class="hl-box ${cls}" id="hl-${f.uid}" style="left:${r[0]}%;top:${r[1]}%;width:${r[2]}%;height:${r[3]}%;" onclick="focusFinding('${f.uid}', true)"><span class="hl-tag">#${esc(f.orig_id)}</span></div>`;
    }
    div.innerHTML = `<img src="${pm.img_rel}" alt="Page ${pm.page}">` + boxesHtml;
    attachShiftDrag(div, pm.page);
    wrap.appendChild(div);
  }
}

function attachShiftDrag(pageDiv, pageNum) {
  let startX = 0, startY = 0, band = null;
  pageDiv.addEventListener("mousedown", (ev) => {
    if (!ev.shiftKey) return;
    ev.preventDefault();
    const rect = pageDiv.getBoundingClientRect();
    startX = ev.clientX - rect.left;
    startY = ev.clientY - rect.top;
    band = document.createElement("div");
    band.className = "rubberband";
    pageDiv.appendChild(band);
    const onMove = (mv) => {
      const cx = Math.max(0, Math.min(rect.width, mv.clientX - rect.left));
      const cy = Math.max(0, Math.min(rect.height, mv.clientY - rect.top));
      const x0 = Math.min(startX, cx), y0 = Math.min(startY, cy);
      band.style.left = x0 + "px";
      band.style.top = y0 + "px";
      band.style.width = Math.abs(cx - startX) + "px";
      band.style.height = Math.abs(cy - startY) + "px";
    };
    const onUp = (up) => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      if (!band) return;
      const bw = parseFloat(band.style.width || "0"), bh = parseFloat(band.style.height || "0");
      const bx = parseFloat(band.style.left || "0"), by = parseFloat(band.style.top || "0");
      band.remove();
      band = null;
      if (bw < 12 || bh < 10) return;
      const note = prompt("Add review annotation for Page " + pageNum + ":");
      if (!note) return;
      const uid = "H" + Date.now();
      const idx = (humanState.customBoxes || []).length + 1;
      humanState.customBoxes.push({
        uid: uid,
        orig_id: "H" + idx,
        gate: "human",
        section: "Page " + pageNum,
        status: "warning",
        is_human: true,
        claim: note,
        quote: "Custom region on Page " + pageNum,
        code_ref: null,
        reason: note,
        suggest: "",
        page: pageNum,
        rect_pct: [
          +(100 * bx / rect.width).toFixed(2),
          +(100 * by / rect.height).toFixed(2),
          +(100 * bw / rect.width).toFixed(2),
          +(100 * bh / rect.height).toFixed(2)
        ]
      });
      saveState();
      renderPdfPages();
      renderFilters();
      renderCards();
      focusFinding(uid, false);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  });
}

function renderFilters() {
  const bar = document.getElementById("filterBar");
  const all = allFindings();
  const gates = Array.from(new Set(all.map(f => f.gate)));
  const pills = [
    ["all", `All (${all.length})`],
    ["error", `Errors (${all.filter(f => f.status === "error").length})`],
    ["warning", `Warnings (${all.filter(f => f.status === "warning").length})`],
    ["pass", `Passed (${all.filter(f => f.status === "pass").length})`],
    ...gates.map(g => ["gate:" + g, g])
  ];
  bar.innerHTML = pills.map(([k, lbl]) =>
    `<button class="f-pill ${activeFilter === k ? 'active' : ''}" onclick="setFilter('${k}')">${esc(lbl)}</button>`
  ).join("");
}

function setFilter(f) {
  activeFilter = f;
  renderFilters();
  renderCards();
}

function setVerdict(uid, v) {
  if (humanState.verdicts[uid] === v) delete humanState.verdicts[uid];
  else humanState.verdicts[uid] = v;
  saveState();
  renderCards();
}

function updateNote(uid, val) {
  humanState.notes[uid] = val;
  saveState();
}

function renderCards() {
  const box = document.getElementById("cardsContainer");
  const items = allFindings().filter(f => {
    if (activeFilter === "all") return true;
    if (activeFilter.startsWith("gate:")) return f.gate === activeFilter.slice(5);
    return f.status === activeFilter;
  });
  box.innerHTML = items.map(f => {
    const hv = humanState.verdicts[f.uid] || "";
    const note = humanState.notes[f.uid] || "";
    const cls = f.is_human ? "human" : f.status;
    const pageChip = f.page ? `<span class="loc-chip" onclick="scrollToPdf('${f.uid}', ${f.page})">Page ${f.page}</span>` : "";
    const codeChip = f.code_ref ? `<span class="code-chip" onclick="openCodeRef('${esc(f.code_ref)}')">${esc(f.code_ref)}</span>` : "";
    const whereHtml = f.quote ? `<div class="triple-block blk-where"><span class="lbl">WHERE · EVIDENCE</span>${esc(f.quote)}</div>` : "";
    const whyHtml = f.reason ? `<div class="triple-block blk-why"><span class="lbl">WHY · DIAGNOSTIC</span>${esc(f.reason)}</div>` : "";
    const howHtml = f.suggest ? `<div class="triple-block blk-how"><span class="lbl">HOW · ACTIONABLE FIX</span>${esc(f.suggest)}</div>` : "";
    return `
      <div class="card ${activeUid === f.uid ? 'active' : ''}" id="card-${f.uid}">
        <div class="card-head">
          <span class="badge ${cls}">${esc(f.is_human ? 'HUMAN' : f.status)}</span>
          <span class="gate-chip">#${esc(f.orig_id)} · ${esc(f.gate)}</span>
          ${pageChip}
          ${codeChip}
          <span class="verdict-btns">
            <button class="v-btn ok ${hv === 'approved' ? 'on' : ''}" title="Approve / Verified OK" onclick="setVerdict('${f.uid}','approved')">✓</button>
            <button class="v-btn bad ${hv === 'confirmed_issue' ? 'on' : ''}" title="Confirm Defect to Fix" onclick="setVerdict('${f.uid}','confirmed_issue')">✗</button>
            <button class="v-btn doubt ${hv === 'needs_check' ? 'on' : ''}" title="Flag for Discussion" onclick="setVerdict('${f.uid}','needs_check')">?</button>
          </span>
        </div>
        <div class="claim-title" onclick="focusFinding('${f.uid}', false)">${esc(f.claim)}</div>
        ${whereHtml}${whyHtml}${howHtml}
        <textarea class="human-note" placeholder="Author / reviewer sign-off note (auto-saved offline)..." oninput="updateNote('${f.uid}', this.value)">${esc(note)}</textarea>
      </div>`;
  }).join("");
}

function focusFinding(uid, fromPdf) {
  activeUid = uid;
  const f = allFindings().find(x => x.uid === uid);
  document.querySelectorAll(".hl-box.active").forEach(el => el.classList.remove("active"));
  const hl = document.getElementById("hl-" + uid);
  if (hl) hl.classList.add("active");

  if (fromPdf) {
    if (activeFilter !== "all") { activeFilter = "all"; renderFilters(); }
    renderCards();
    const card = document.getElementById("card-" + uid);
    if (card) card.scrollIntoView({ behavior: "smooth", block: "center" });
  } else {
    renderCards();
    if (f && f.page) scrollToPdf(uid, f.page);
  }
  if (f && f.code_ref) openCodeRef(f.code_ref);
}

function scrollToPdf(uid, pageNum) {
  const hl = document.getElementById("hl-" + uid);
  const target = hl || document.getElementById("pdf-page-" + pageNum);
  if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
}

function showCodeTab(tab) {
  document.getElementById("btnTree").classList.toggle("active", tab === "tree");
  document.getElementById("btnViewer").classList.toggle("active", tab === "viewer");
  document.getElementById("codeTreeView").style.display = tab === "tree" ? "block" : "none";
  document.getElementById("codeFileView").style.display = tab === "viewer" ? "block" : "none";
}

function renderCodeTree() {
  const q = (document.getElementById("treeSearch").value || "").toLowerCase();
  const keys = Object.keys(CODE_FILES).filter(k => !q || k.toLowerCase().includes(q));
  const list = document.getElementById("treeList");
  if (!keys.length) {
    list.innerHTML = `<div style="color:#64748b;font-size:12px;padding:8px;">No repository files indexed (pass --repo to embed codebase).</div>`;
    return;
  }
  list.innerHTML = keys.map(k => {
    const lines = CODE_FILES[k].split("\\n").length;
    return `<div class="tree-item ${selectedFile === k ? 'selected' : ''}" onclick="openCodeFile('${esc(k)}', 0, 0)"><span>${esc(k)}</span><span style="color:#64748b">${lines}L</span></div>`;
  }).join("");
}

function openCodeRef(refStr) {
  const m = /^([^:]+):(\\d+)(?:-(\\d+))?/.exec(refStr.trim());
  if (!m) return;
  const path = m[1];
  const l0 = parseInt(m[2], 10) || 1;
  const l1 = parseInt(m[3] || m[2], 10) || l0;
  const exact = CODE_FILES[path] !== undefined ? path : Object.keys(CODE_FILES).find(k => k.endsWith("/" + path) || k.endsWith(path));
  if (exact) openCodeFile(exact, l0, l1);
  else document.getElementById("activeCodePath").textContent = refStr + " (not in embedded tree)";
}

function openCodeFile(path, hlStart, hlEnd) {
  selectedFile = path;
  renderCodeTree();
  showCodeTab("viewer");
  const label = hlStart > 0 ? `${path}:${hlStart}${hlEnd > hlStart ? '-' + hlEnd : ''}` : path;
  document.getElementById("activeCodePath").textContent = label;
  const lines = (CODE_FILES[path] || "").replace(/\\r\\n/g, "\\n").split("\\n");
  const view = document.getElementById("codeFileView");
  view.innerHTML = lines.map((ln, idx) => {
    const n = idx + 1;
    const isHl = hlStart > 0 && n >= hlStart && n <= hlEnd;
    return `<div class="code-line ${isHl ? 'hl' : ''}" id="cl-${n}"><span class="ln-num">${n}</span><span class="ln-txt">${esc(ln)}</span></div>`;
  }).join("");
  if (hlStart > 0) {
    const target = document.getElementById("cl-" + hlStart);
    if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
  }
}

function exportSignOffJson() {
  const payload = {
    title: __TITLE_JSON__,
    exported_at: new Date().toISOString(),
    human_verdicts: humanState.verdicts,
    human_notes: humanState.notes,
    custom_annotations: humanState.customBoxes,
    findings: FINDINGS
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "review_signoff_receipt.json";
  a.click();
}

function resetHumanState() {
  if (!confirm("Clear local human checkmarks and custom boxes for this manuscript?")) return;
  humanState = { verdicts: {}, notes: {}, customBoxes: [] };
  saveState();
  renderPdfPages();
  renderFilters();
  renderCards();
}

renderPdfPages();
renderCodeTree();
renderFilters();
renderCards();
</script>
</body>
</html>
"""


def build_review_workstation(
    pdf_path: Path,
    out_dir: Path,
    *,
    repo_dir: Path | None = None,
    manuscript_source: Path | None = None,
    report_paths: list[Path] | None = None,
    page_dpi: int = 144,
    strict_warnings: bool = False,
) -> dict[str, Any]:
    """Render PDF pages, locate finding quotes on PDF pages, embed codebase viewer, and write offline 3-panel HTML."""
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        raise AuditInputError(f"expected an existing .pdf file: {pdf_path}")

    try:
        import fitz
    except ImportError as exc:  # pragma: no cover
        raise AuditInputError("review-ui requires PyMuPDF (pymupdf)") from exc

    out_dir = Path(out_dir)
    pages_dir = out_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    cards: list[dict[str, Any]] = []
    if report_paths:
        for rp in report_paths:
            rp = Path(rp)
            if not rp.is_file():
                raise AuditInputError(f"missing --report file: {rp}")
            obj = json.loads(rp.read_text(encoding="utf-8-sig"))
            cards.extend(_normalize_report_items(obj, default_gate=rp.stem))
    else:
        # Auto-run integrated `claim-code` + `page-audit` in one shot!
        ms_for_claims = Path(manuscript_source) if manuscript_source is not None else pdf_path
        cc_rep = audit_claims_and_code(ms_for_claims, repo_dir=repo_dir, strict_warnings=strict_warnings)
        pl_rep = audit_page_layout(pdf_path, crop_dir=out_dir / "crops", strict_warnings=strict_warnings)
        cards.extend(_normalize_report_items({**cc_rep, "command": "claim-code"}, default_gate="claim-code"))
        cards.extend(_normalize_report_items({**pl_rep, "command": "page-audit"}, default_gate="page-audit"))

    for i, c in enumerate(cards, 1):
        c["uid"] = f"F{i:03d}"

    pages_meta: list[dict[str, Any]] = []
    matched_quotes = 0
    with fitz.open(pdf_path) as doc:
        if len(doc) == 0:
            raise AuditInputError(f"empty PDF document: {pdf_path}")
        raw_title = (doc.metadata or {}).get("title") or ""
        title = raw_title.strip() or pdf_path.stem

        page_dims: dict[int, tuple[float, float]] = {}
        for p_idx, page in enumerate(doc):
            p_num = p_idx + 1
            pw, ph = float(page.rect.width), float(page.rect.height)
            page_dims[p_num] = (pw, ph)
            img_name = f"page-{p_num:03d}.png"
            img_dst = pages_dir / img_name
            if not img_dst.exists():
                pix = page.get_pixmap(dpi=page_dpi, alpha=False)
                pix.save(str(img_dst))
            pages_meta.append({
                "page": p_num,
                "width_pt": round(pw, 2),
                "height_pt": round(ph, 2),
                "img_rel": f"pages/{img_name}",
            })

        # Map every card to a PDF page + percentage rectangle
        for c in cards:
            if c.get("page") and isinstance(c.get("bbox_pt"), list) and len(c["bbox_pt"]) == 4:
                p_num = int(c["page"])
                if p_num in page_dims:
                    pw, ph = page_dims[p_num]
                    x0, y0, x1, y1 = (float(v) for v in c["bbox_pt"])
                    c["rect_pct"] = [
                        round(max(0.0, 100.0 * x0 / pw), 2),
                        round(max(0.0, 100.0 * y0 / ph), 2),
                        round(min(100.0, max(1.2, 100.0 * (x1 - x0) / pw)), 2),
                        round(min(100.0, max(1.0, 100.0 * (y1 - y0) / ph)), 2),
                    ]
                    matched_quotes += 1
                    continue

            loc = locate_quote_in_pdf(doc, c.get("quote", ""), preferred_page=c.get("page"))
            if loc is not None:
                p_num = loc["page"]
                pw, ph = page_dims[p_num]
                x0, y0, x1, y1 = loc["bbox_pt"]
                c["page"] = p_num
                c["bbox_pt"] = loc["bbox_pt"]
                c["rect_pct"] = [
                    round(max(0.0, 100.0 * x0 / pw), 2),
                    round(max(0.0, 100.0 * y0 / ph), 2),
                    round(min(100.0, max(1.2, 100.0 * (x1 - x0) / pw)), 2),
                    round(min(100.0, max(1.0, 100.0 * (y1 - y0) / ph)), 2),
                ]
                matched_quotes += 1
            else:
                c["rect_pct"] = None

    code_files = _collect_code_files(repo_dir)
    code_idx_summary = None
    if repo_dir is not None and Path(repo_dir).is_dir():
        idx_obj = index_codebase(Path(repo_dir))
        code_idx_summary = {
            "file_count": idx_obj["file_count"],
            "symbol_count": idx_obj["symbol_count"],
            "parameter_count": idx_obj["parameter_count"],
        }

    n_err = sum(1 for c in cards if c["status"] == "error")
    n_warn = sum(1 for c in cards if c["status"] == "warning")
    n_pass = sum(1 for c in cards if c["status"] == "pass")

    html_path = out_dir / "review_workstation.html"
    merged_json_path = out_dir / "merged_review.json"

    html_str = (
        _HTML_TEMPLATE
        .replace("__TITLE__", html_mod.escape(title))
        .replace("__TITLE_JSON__", json.dumps(title, ensure_ascii=False))
        .replace("__STORAGE_KEY_JSON__", json.dumps(f"rg_v13_review::{pdf_path.stem}", ensure_ascii=False))
        .replace("__DONUT_SVG__", _donut_svg(n_pass, n_warn, n_err))
        .replace("__N_ERR__", str(n_err))
        .replace("__N_WARN__", str(n_warn))
        .replace("__N_PASS__", str(n_pass))
        .replace("__CODE_COUNT__", str(len(code_files)))
        .replace("__PAGES_META_JSON__", json.dumps(pages_meta, ensure_ascii=False))
        .replace("__FINDINGS_JSON__", json.dumps(cards, ensure_ascii=False))
        .replace("__CODE_FILES_JSON__", json.dumps(code_files, ensure_ascii=False))
    )
    html_path.write_text(html_str, encoding="utf-8")

    merged_payload = {
        "title": title,
        "pdf": str(pdf_path),
        "repo_dir": str(repo_dir) if repo_dir is not None else None,
        "html_report": str(html_path),
        "n_pages": len(pages_meta),
        "embedded_code_files": len(code_files),
        "codebase_summary": code_idx_summary,
        "pdf_highlighted_findings": matched_quotes,
        "summary": {
            "total": len(cards),
            "error": n_err,
            "warning": n_warn,
            "pass": n_pass,
        },
        "results": cards,
    }
    write_json(merged_json_path, merged_payload)

    passed = (n_err == 0) and (not strict_warnings or n_warn == 0)
    return {
        "passed": passed,
        "html_report": str(html_path),
        "merged_review_json": str(merged_json_path),
        "n_pages": len(pages_meta),
        "embedded_code_files": len(code_files),
        "pdf_highlighted_findings": matched_quotes,
        "summary": merged_payload["summary"],
    }
