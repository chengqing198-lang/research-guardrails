"""Whole-page compiled manuscript PDF layout, pagination & deterministic crop-zoom auditor.

Complements `fig_audit.py` (which audits standalone figure PDFs) by auditing the compiled
multi-page manuscript PDF (`Main_Manuscript.pdf`, `Preprint.pdf`) for page-level typesetting defects:
  1. `margin_overflow_or_clip` (`error`): text or visual blocks protruding past printable margins;
  2. `detached_caption` (`warning`): figure caption stranded at the top of page p+1 while the
     figure graphic sits on page p, or excessive vertical gap (> 60 pt) between graphic and caption;
  3. `heading_orphan_at_bottom` (`warning`): section heading stranded near page bottom with zero
     following body lines before a page break;
  4. `widow_top_stub_line` (`warning`): isolated short trailing line stranded at the top of a new page;
  5. `tiny_illegible_page_text` (`warning`): non-script prose/table spans rendered below `min_text_pt`;
  6. `sparse_interior_page` (`warning`): interior prose page with abnormal whitespace float gap;
  7. Deterministic high-DPI region crop-zoom PNG export (`crop_dir`, `crop_dpi=300`) for figures,
     dense tables, and all flagged regions so reviewers inspect full-resolution crops without guessing.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
from typing import Any

from ._io import AuditInputError

FIG_CAPTION_RE = re.compile(
    r"^\s*(?:Figs?\.|Figures?|Extended\s+Data\s+Figs?\.?|Supplementary\s+Figs?\.?|附图|图)\s*S?\d+[A-Za-z]?(?:[.:：\s]|$)",
    re.I,
)
TAB_CAPTION_RE = re.compile(
    r"^\s*(?:Tables?|Extended\s+Data\s+Tables?|Supplementary\s+Tables?|附表|表)\s*S?\d+[A-Za-z]?(?:[.:：\s]|$)",
    re.I,
)
HEADING_RE = re.compile(
    r"^\s*(?:(?:\d+(?:\.\d+){0,2}\.?|[IVX]+\.?)\s+[A-Z\u3400-\u9fff]|(?:Abstract|Introduction|Methods?|Materials?\s+and\s+Methods?|Results?|Discussion|Conclusions?|References|Supplementary\s+Materials?|摘要|引言|绪论|研究方法|实验结果|讨论|结论)\s*$)"
)
PAGE_NUM_RE = re.compile(r"^\s*(?:Page\s+)?\d+(?:\s*(?:/|of)\s*\d+)?\s*$", re.I)


def _merge_boxes(boxes: list[tuple[float, float, float, float]], gap: float = 14.0) -> list[tuple[float, float, float, float]]:
    if not boxes:
        return []
    rects = [list(b) for b in sorted(boxes, key=lambda r: (r[1], r[0]))]
    changed = True
    while changed:
        changed = False
        out: list[list[float]] = []
        while rects:
            cur = rects.pop(0)
            i = 0
            while i < len(rects):
                other = rects[i]
                horiz_overlap = not (cur[2] + gap < other[0] or other[2] + gap < cur[0])
                vert_overlap = not (cur[3] + gap < other[1] or other[3] + gap < cur[1])
                if horiz_overlap and vert_overlap:
                    cur = [
                        min(cur[0], other[0]),
                        min(cur[1], other[1]),
                        max(cur[2], other[2]),
                        max(cur[3], other[3]),
                    ]
                    rects.pop(i)
                    changed = True
                else:
                    i += 1
            out.append(cur)
        rects = out
    return [tuple(round(v, 2) for v in r) for r in rects]  # type: ignore[misc]


def _visual_regions_on_page(page) -> list[tuple[float, float, float, float]]:
    w, h = float(page.rect.width), float(page.rect.height)
    raw_boxes: list[tuple[float, float, float, float]] = []

    for img in page.get_images(full=True):
        try:
            for rect in page.get_image_rects(img[0]):
                if rect.width >= 28 and rect.height >= 24:
                    raw_boxes.append((rect.x0, rect.y0, rect.x1, rect.y1))
        except Exception:
            continue

    for d in page.get_drawings():
        r = d.get("rect")
        if r is None:
            continue
        # Ignore full-page background fills and tiny 1-pt rules/underlines
        if r.width >= 0.96 * w and r.height >= 0.96 * h:
            continue
        if r.width < 12 and r.height < 12:
            continue
        if r.height < 2.5 and r.width > 40:
            # Horizontal table rule — keep only if inside printable body, don't treat a single rule as a figure
            continue
        raw_boxes.append((float(r.x0), float(r.y0), float(r.x1), float(r.y1)))

    merged = _merge_boxes(raw_boxes, gap=16.0)
    return [b for b in merged if (b[2] - b[0]) >= 60.0 and (b[3] - b[1]) >= 42.0]


def _export_crop_png(page, bbox: tuple[float, float, float, float], dst: Path, dpi: int = 300, pad: float = 8.0) -> str:
    import fitz

    r = fitz.Rect(
        max(page.rect.x0, bbox[0] - pad),
        max(page.rect.y0, bbox[1] - pad),
        min(page.rect.x1, bbox[2] + pad),
        min(page.rect.y1, bbox[3] + pad),
    )
    pix = page.get_pixmap(clip=r, dpi=dpi, alpha=False)
    dst.parent.mkdir(parents=True, exist_ok=True)
    pix.save(str(dst))
    return str(dst)


def audit_page_layout(
    pdf_path: Path,
    *,
    min_margin_pt: float = 14.0,
    min_text_pt: float = 5.5,
    min_interior_fill: float = 0.16,
    crop_dir: Path | None = None,
    crop_dpi: int = 300,
    strict_warnings: bool = False,
) -> dict[str, Any]:
    """Audit a compiled multi-page manuscript PDF for page layout defects and export high-DPI zoom crops."""
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        raise AuditInputError(f"expected an existing .pdf file: {pdf_path}")

    try:
        import fitz
    except ImportError as exc:  # pragma: no cover
        raise AuditInputError("page-audit requires PyMuPDF (pymupdf)") from exc

    findings: list[dict[str, Any]] = []
    crops_exported: list[dict[str, Any]] = []
    fid = 0

    def _next_id() -> str:
        nonlocal fid
        fid += 1
        return f"P{fid:03d}"

    with fitz.open(pdf_path) as doc:
        n_pages = len(doc)
        if n_pages == 0:
            raise AuditInputError(f"empty PDF document: {pdf_path}")

        # Pass 1: estimate dominant body font size across the document
        size_counter: Counter[float] = Counter()
        for page in doc:
            d = page.get_text("dict")
            for blk in d.get("blocks", []):
                if blk.get("type") != 0:
                    continue
                for ln in blk.get("lines", []):
                    for sp in ln.get("spans", []):
                        txt = (sp.get("text") or "").strip()
                        if len(txt) >= 12:
                            size_counter[round(float(sp.get("size", 10.0)), 1)] += len(txt)
        body_font_pt = size_counter.most_common(1)[0][0] if size_counter else 10.0

        prev_page_had_bottom_visual = False
        in_back_matter = False

        for p_idx, page in enumerate(doc):
            p_num = p_idx + 1
            pw, ph = float(page.rect.width), float(page.rect.height)
            header_y = 0.065 * ph
            footer_y = 0.935 * ph

            visual_boxes = _visual_regions_on_page(page)
            d = page.get_text("dict")

            lines_info: list[dict[str, Any]] = []
            tiny_spans_on_page: list[tuple[str, float, tuple[float, float, float, float]]] = []

            for blk in d.get("blocks", []):
                if blk.get("type") != 0:
                    continue
                for ln in blk.get("lines", []):
                    spans = ln.get("spans", [])
                    line_txt = "".join(sp.get("text", "") for sp in spans).strip()
                    if not line_txt:
                        continue
                    lb = tuple(float(v) for v in ln["bbox"])
                    max_sz = max((float(sp.get("size", body_font_pt)) for sp in spans), default=body_font_pt)
                    is_bold = any(bool(int(sp.get("flags", 0)) & 16) or "bold" in str(sp.get("font", "")).lower() for sp in spans)
                    # Skip running header / footer page numbers, but never skip section headings stranded at bottom
                    if (
                        (lb[3] <= header_y or lb[1] >= footer_y)
                        and (PAGE_NUM_RE.match(line_txt) or (len(line_txt) <= 45 and not HEADING_RE.match(line_txt) and max_sz <= body_font_pt + 0.8))
                    ):
                        continue
                    lines_info.append({
                        "text": line_txt,
                        "bbox": lb,
                        "size": round(max_sz, 2),
                        "bold": is_bold,
                    })

                    # Check tiny illegible non-script text (ignore 1-4 char super/subscripts or math symbols)
                    for sp in spans:
                        stxt = (sp.get("text") or "").strip()
                        ssz = float(sp.get("size", body_font_pt))
                        if len(stxt) >= 6 and ssz < min_text_pt and re.search(r"[A-Za-z\u3400-\u9fff]{3,}", stxt):
                            sb = tuple(float(v) for v in sp["bbox"])
                            tiny_spans_on_page.append((stxt, round(ssz, 2), sb))

            lines_info.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))

            if any(re.match(r"^\s*(?:References|Bibliography|Supplementary\s+Materials?|参考文献)\s*$", ln["text"], re.I) for ln in lines_info):
                in_back_matter = True

            # 1. Margin overflow / page-edge clipping check
            for ln in lines_info:
                x0, y0, x1, y1 = ln["bbox"]
                if x0 < min_margin_pt or x1 > (pw - min_margin_pt) or y0 < 6.0 or y1 > (ph - 6.0):
                    bbox_r = tuple(round(v, 2) for v in (x0, y0, x1, y1))
                    crop_path = (
                        _export_crop_png(page, bbox_r, Path(crop_dir) / f"page_{p_num:03d}_{fid + 1:02d}_overflow.png", dpi=crop_dpi)
                        if crop_dir is not None
                        else None
                    )
                    findings.append({
                        "id": _next_id(),
                        "page": p_num,
                        "kind": "margin_overflow_or_clip",
                        "status": "error",
                        "bbox_pt": list(bbox_r),
                        "quote": ln["text"][:180],
                        "crop_png": crop_path,
                        "reason": f"Text line on page {p_num} extends outside printable margin ({min_margin_pt} pt): bbox={list(bbox_r)} on {round(pw,1)}×{round(ph,1)} pt page.",
                        "suggest": "Wrap or resize the overflowing text/equation/table column so it stays inside the page margins.",
                    })
                    break

            for vb in visual_boxes:
                if vb[0] < -1.0 or vb[2] > pw + 1.0 or vb[1] < -1.0 or vb[3] > ph + 1.0:
                    crop_path = (
                        _export_crop_png(page, vb, Path(crop_dir) / f"page_{p_num:03d}_{fid + 1:02d}_fig_clip.png", dpi=crop_dpi)
                        if crop_dir is not None
                        else None
                    )
                    findings.append({
                        "id": _next_id(),
                        "page": p_num,
                        "kind": "visual_clipped_at_page_edge",
                        "status": "error",
                        "bbox_pt": list(vb),
                        "quote": [f"Visual block on page {p_num}"],
                        "crop_png": crop_path,
                        "reason": f"Figure or table graphic on page {p_num} clips past physical page boundary ({list(vb)}).",
                        "suggest": "Constrain figure width to the text column width (e.g. 159.20 mm on A4) so zero artwork is clipped.",
                    })

            # 2. Detached figure caption check
            for ln in lines_info:
                if FIG_CAPTION_RE.match(ln["text"]):
                    cx0, cy0, cx1, cy1 = ln["bbox"]
                    # Is there any visual region above (or slightly below) this caption on the same page?
                    above_dists = [cy0 - vb[3] for vb in visual_boxes if vb[3] <= cy0 + 18.0]
                    below_dists = [vb[1] - cy1 for vb in visual_boxes if vb[1] >= cy1 - 18.0]
                    nearest_dist = min([*(abs(d) for d in above_dists), *(abs(d) for d in below_dists)], default=None)

                    if nearest_dist is None and cy0 < 0.28 * ph and prev_page_had_bottom_visual:
                        bbox_r = tuple(round(v, 2) for v in (cx0, cy0, cx1, cy1))
                        findings.append({
                            "id": _next_id(),
                            "page": p_num,
                            "kind": "detached_caption",
                            "status": "warning",
                            "bbox_pt": list(bbox_r),
                            "quote": ln["text"][:180],
                            "crop_png": None,
                            "reason": f"Figure caption '{ln['text'][:48]}...' sits at the top of page {p_num} without any figure graphic on page {p_num}, detached from the graphic at the bottom of page {p_num - 1}.",
                            "suggest": "Keep the figure graphic and its caption together on the same page (e.g., place both inside a single float/keep-together block or slightly reduce figure height).",
                        })
                    elif nearest_dist is not None and nearest_dist > 68.0:
                        bbox_r = tuple(round(v, 2) for v in (cx0, cy0, cx1, cy1))
                        findings.append({
                            "id": _next_id(),
                            "page": p_num,
                            "kind": "detached_caption",
                            "status": "warning",
                            "bbox_pt": list(bbox_r),
                            "quote": ln["text"][:180],
                            "crop_png": None,
                            "reason": f"Figure caption on page {p_num} is separated by {round(nearest_dist, 1)} pt (> 68 pt) from the nearest figure graphic.",
                            "suggest": "Tighten vertical padding between the figure artwork and its caption.",
                        })

            # 3. Orphan section heading stranded at bottom of page
            if lines_info and p_num < n_pages:
                last_ln = lines_info[-1]
                lx0, ly0, lx1, ly1 = last_ln["bbox"]
                is_heading = (
                    (last_ln["size"] >= body_font_pt + 1.2 or last_ln["bold"])
                    and HEADING_RE.match(last_ln["text"])
                    and not FIG_CAPTION_RE.match(last_ln["text"])
                    and not TAB_CAPTION_RE.match(last_ln["text"])
                    and len(last_ln["text"]) <= 110
                )
                if is_heading and ly1 >= 0.84 * ph:
                    bbox_r = tuple(round(v, 2) for v in (lx0, ly0, lx1, ly1))
                    findings.append({
                        "id": _next_id(),
                        "page": p_num,
                        "kind": "heading_orphan_at_bottom",
                        "status": "warning",
                        "bbox_pt": list(bbox_r),
                        "quote": last_ln["text"][:180],
                        "crop_png": None,
                        "reason": f"Section heading '{last_ln['text'][:60]}' is stranded near the bottom of page {p_num} with zero following body text lines.",
                        "suggest": "Enable keep-with-next on headings or insert a clean page break before the heading.",
                    })

            # 4. Widow ultra-short trailing stub line at the very top of a page
            if len(lines_info) >= 3 and p_num > 1 and not visual_boxes:
                top_ln = lines_info[0]
                next_ln = lines_info[1]
                tx0, ty0, tx1, ty1 = top_ln["bbox"]
                line_w = tx1 - tx0
                words = top_ln["text"].split()
                is_plain_stub = (
                    len(words) <= 2
                    and line_w < 0.16 * pw
                    and abs(top_ln["size"] - body_font_pt) <= 0.8
                    and not top_ln["bold"]
                    and not HEADING_RE.match(top_ln["text"])
                    and top_ln["text"].endswith((".", "。", ")", "]"))
                    and (next_ln["bbox"][1] - ty1) > 1.35 * body_font_pt
                )
                if is_plain_stub:
                    bbox_r = tuple(round(v, 2) for v in (tx0, ty0, tx1, ty1))
                    findings.append({
                        "id": _next_id(),
                        "page": p_num,
                        "kind": "widow_top_stub_line",
                        "status": "warning",
                        "bbox_pt": list(bbox_r),
                        "quote": top_ln["text"][:180],
                        "crop_png": None,
                        "reason": f"Page {p_num} opens with an isolated 1–2 word paragraph-ending widow stub ('{top_ln['text']}').",
                        "suggest": "Enable widow/orphan control or tighten the preceding paragraph slightly so the stub stays on the previous page.",
                    })

            # 5. Tiny illegible text spans (< min_text_pt)
            if tiny_spans_on_page:
                stxt, ssz, sb = min(tiny_spans_on_page, key=lambda item: item[1])
                bbox_r = tuple(round(v, 2) for v in sb)
                crop_path = (
                    _export_crop_png(page, bbox_r, Path(crop_dir) / f"page_{p_num:03d}_{fid + 1:02d}_tiny_text.png", dpi=max(crop_dpi, 400), pad=24.0)
                    if crop_dir is not None
                    else None
                )
                findings.append({
                    "id": _next_id(),
                    "page": p_num,
                    "kind": "tiny_illegible_page_text",
                    "status": "warning",
                    "bbox_pt": list(bbox_r),
                    "quote": stxt[:140],
                    "crop_png": crop_path,
                    "reason": f"Page {p_num} contains {len(tiny_spans_on_page)} text span(s) smaller than {min_text_pt} pt (smallest: '{stxt[:40]}' at {ssz} pt vs {body_font_pt} pt body font).",
                    "suggest": f"Enlarge embedded figure/table labels to at least 6.5–7.0 pt at 1:1 print width ({round(body_font_pt,1)} pt body).",
                })

            # 6. Sparse interior page whitespace gap (float deferral)
            if 1 < p_num < n_pages and not in_back_matter:
                printable_h = max(1.0, footer_y - header_y)
                intervals: list[tuple[float, float]] = []
                for ln in lines_info:
                    intervals.append((max(header_y, ln["bbox"][1]), min(footer_y, ln["bbox"][3])))
                for vb in visual_boxes:
                    intervals.append((max(header_y, vb[1]), min(footer_y, vb[3])))
                intervals = [(a, b) for a, b in sorted(intervals) if b > a]
                covered_v = 0.0
                cur_a, cur_b = -1.0, -1.0
                for a, b in intervals:
                    if a > cur_b + 18.0:
                        if cur_b > cur_a:
                            covered_v += cur_b - cur_a
                        cur_a, cur_b = a, b
                    else:
                        cur_b = max(cur_b, b)
                if cur_b > cur_a:
                    covered_v += cur_b - cur_a
                v_fill = covered_v / printable_h
                if v_fill < min_interior_fill:
                    findings.append({
                        "id": _next_id(),
                        "page": p_num,
                        "kind": "sparse_interior_page",
                        "status": "warning",
                        "bbox_pt": [round(min_margin_pt, 1), round(header_y, 1), round(pw - min_margin_pt, 1), round(footer_y, 1)],
                        "quote": [f"Page {p_num} vertical fill = {round(100.0 * v_fill, 1)}%"],
                        "crop_png": None,
                        "reason": f"Interior page {p_num} utilizes only {round(100.0 * v_fill, 1)}% of vertical printable height (< {round(100.0 * min_interior_fill, 1)}%), leaving an awkward float deferral gap.",
                        "suggest": "Allow prose or a nearby float to flow onto page {p_num} instead of forcing an early page break.".format(p_num=p_num),
                    })

            # 7. Export high-DPI zoom crops for visual/figure blocks when --crop-dir is requested
            if crop_dir is not None:
                for v_i, vb in enumerate(visual_boxes, 1):
                    if (vb[2] - vb[0]) >= 110.0 and (vb[3] - vb[1]) >= 75.0:
                        dst = Path(crop_dir) / f"page_{p_num:03d}_visual_{v_i:02d}.png"
                        _export_crop_png(page, vb, dst, dpi=crop_dpi, pad=10.0)
                        crops_exported.append({
                            "page": p_num,
                            "region_index": v_i,
                            "bbox_pt": list(vb),
                            "dpi": crop_dpi,
                            "crop_png": str(dst),
                        })

            prev_page_had_bottom_visual = any(vb[3] >= 0.62 * ph for vb in visual_boxes)

    counts = {"error": 0, "warning": 0}
    for f in findings:
        counts[f["status"]] = counts.get(f["status"], 0) + 1

    passed = (counts["error"] == 0) and (not strict_warnings or counts["warning"] == 0)
    return {
        "passed": passed,
        "pdf": str(pdf_path),
        "n_pages": n_pages,
        "dominant_body_font_pt": body_font_pt,
        "crop_zoom_count": len(crops_exported),
        "crop_zooms": crops_exported,
        "summary": {
            "total_issues": len(findings),
            "error": counts["error"],
            "warning": counts["warning"],
        },
        "results": findings,
    }
