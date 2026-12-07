"""Exercise the public API and CLI with actual PDF content streams and PNG pixels."""
import io
import json
import os
import subprocess
import sys

import pymupdf as pdf
import pytest
from PIL import Image, ImageDraw

from research_guardrails import audit_figure, audit_figure_set
from research_guardrails._io import AuditInputError
from research_guardrails.cli import main


WIDTH = 159.2*72/25.4


@pytest.fixture
def make(tmp_path):
    def write(draw=None, name="figure.pdf", width=WIDTH, height=230, metadata=None):
        path = tmp_path/name
        with pdf.open() as doc:
            page = doc.new_page(width=width, height=height)
            if draw:
                draw(page)
            if metadata:
                doc.set_metadata(metadata)
            doc.save(path)
        return path
    return write


def codes(report):
    return {a["code"] for a in report["repair_actions"]}


def raster(p, rect, size):
    buf = io.BytesIO()
    Image.new("RGB", size, "lightblue").save(buf, "PNG")
    p.insert_image(rect, stream=buf.getvalue(), keep_proportion=False)


def modules(p):
    for x, name in [(20, "Input"), (160, "Decoder")]:
        p.draw_rect((x, 30, x+100, 80), fill=(.8, .85, .95))
        p.insert_text((x+15, 60), name)
    p.draw_line((120, 50), (160, 50))


def panels(p, size=10, y=30, x=240):
    for tag, left, baseline, pt in [("(a)", 20, 30, 10), ("(b)", x, y, size)]:
        p.insert_text((left, baseline), tag)
        p.draw_rect((left, 45, left+150, 165), width=.8)
        p.insert_text((left+10, 105), "Body label", fontsize=pt)
        p.insert_text((left+10, 155), "20", fontsize=pt)


def test_clean_chart_channels(make):
    r = audit_figure(make(lambda p: p.insert_text((20, 30), "Response")))
    assert r["passed"] and r["detected_regime"] == "chart"
    assert set(r["channels"]) == {"clarity", "color", "relative_size", "transparency", "stroke_width", "layout"}
    assert r["channels"]["relative_size"]["min_body_pt"] == pytest.approx(11)


def test_arch_containment_and_routing(make):
    r = audit_figure(make(modules))
    assert r["passed"] and r["detected_regime"] == "arch"
    assert r["regime_features"]["labeled_containers"] == 2


def test_crossing_module_edge(make):
    def draw(p):
        modules(p)
        p.insert_text((110, 60), "crossing")
    r = audit_figure(make(draw))
    a = next(a for a in r["repair_actions"] if a["code"] == "container_border")
    assert "crossing" in a["elements"] and a["bbox_pt"][2] == 120


def test_text_collision_and_action_schema(make):
    def draw(p):
        p.insert_text((20, 40), "First")
        p.insert_text((25, 40), "Second")
    r = audit_figure(make(draw))
    a = next(a for a in r["repair_actions"] if a["code"] == "text_overlap")
    assert a.keys() >= {"code", "channel", "page", "bbox_pt", "elements", "measured", "target", "severity", "fix_hint"}
    assert a["page"] == 1 and a["severity"] == "error"
    assert a["elements"] == ["First", "Second"] and len(a["bbox_pt"]) == 4


def test_aspect_warning_and_strict_cli(make, capsys):
    path = make(modules, height=100)
    args = ["fig-audit", "--figure", str(path)]
    assert main(args) == 0 and json.loads(capsys.readouterr().out)["warnings"] == 1
    assert main([*args, "--strict"]) == 1


def test_connector_density(make):
    def draw(p):
        modules(p)
        for i in range(40):
            p.draw_line((10, 130+i), (440, 130+i))
    assert "connector_density" in codes(audit_figure(make(draw)))


def test_thumbnail_dpi(make):
    def draw(p):
        modules(p)
        raster(p, (20, 100, 92, 172), (100, 100))
    r = audit_figure(make(draw))
    a = next(a for a in r["repair_actions"] if a["code"] == "low_raster_dpi")
    assert a["measured"] == pytest.approx(100) and a["bbox_pt"] == [20, 100, 92, 172]


def test_full_page_low_dpi(make):
    path = make(lambda p: raster(p, p.rect, (200, 100)))
    assert "low_raster_dpi" in codes(audit_figure(path))


def test_map_raster_and_neatline(make):
    def draw(p):
        raster(p, (18, 25, 425, 200), (1800, 800))
        p.draw_rect((18, 25, 425, 200), width=2.5)
    path = make(draw)
    r = audit_figure(path)
    assert r["detected_regime"] == "map" and r["passed"]
    assert "raster_present" in codes(audit_figure(path, pure_vector=True))
    assert "heavy_border" in codes(audit_figure(path, regime="chart"))


def test_chart_fill_limit_and_override(make):
    path = make(lambda p: p.draw_rect((10, 10, 440, 210), fill=(.8, .8, .8)))
    assert "background_fill" in codes(audit_figure(path, regime="chart"))
    assert audit_figure(path, regime="chart", allow_filled_bg=True)["passed"]
    assert audit_figure(path, regime="map")["passed"]


def test_map_fill_ceiling(make):
    path = make(lambda p: p.draw_rect(p.rect, fill=(.5, .7, .9)))
    assert "background_fill" in codes(audit_figure(path, regime="map"))


@pytest.mark.parametrize("colors,bad", [([.15,.45,.75], False), ([.15,.85,.40], True)])
def test_vector_ramp(make, colors, bad):
    def draw(p):
        for i, shade in enumerate(colors):
            p.draw_rect((30+30*i, 60, 60+30*i, 67), color=None, fill=(shade,)*3)
    path = make(draw)
    assert ("ramp_reversal" in codes(audit_figure(path, regime="map"))) == bad
    assert "ramp_reversal" not in codes(audit_figure(path, regime="map", allow_diverging_cmap=True))


def test_map_label_local_raster_contrast(make):
    def draw(p):
        raster(p, (18, 25, 425, 200), (1800, 800))
        p.insert_text((50, 100), "River", color=(.68, .85, .90))
    r = audit_figure(make(draw))
    assert "text_contrast" in codes(r)


def test_local_paint_order(make):
    def draw(p):
        p.draw_rect((15, 15, 150, 50), fill=(.1,)*3)
        p.insert_text((30, 40), "White on black", color=(1,)*3)
        p.insert_text((30, 100), "White on white", color=(1,)*3)
    r = audit_figure(make(draw))
    assert [a["elements"] for a in r["repair_actions"] if a["code"] == "text_contrast"] == [["White on white"]]


def test_axis_data_grid_hierarchy(make):
    def draw(p):
        p.draw_line((20, 100), (400, 100), width=1.5)
        p.draw_line((20, 80), (400, 80), color=(.8,)*3, width=1.3)
        p.draw_line((20, 95), (390, 115), color=(.1,.2,.8), width=1)
    assert {"heavy_grid", "thin_data"} <= codes(audit_figure(make(draw)))


def test_category_and_cvd(make):
    def draw(p):
        for dy, shade in [(10,.91), (45,.88)]:
            p.draw_line((10, 20+dy), (200, 40+dy), color=(shade,.15,.2))
    assert {"category_contrast", "deuteranopia_distance"} <= codes(audit_figure(make(draw)))


@pytest.mark.parametrize("alpha,behind,expected", [
    (1, False, {"opaque_occlusion"}), (.25, False, set()), (.02, False, {"invisible_fill"}), (1, True, set())])
def test_alpha_band(make, alpha, behind, expected):
    def draw(p):
        p.insert_text((120, 115), "Estimate")
        p.draw_line((20, 120), (300, 120), color=(0,0,1))
        p.draw_polyline([(30,90), (300,90), (295,150), (25,145)], color=None, fill=(.6,.7,.9),
                        fill_opacity=alpha, closePath=True, overlay=not behind)
    r = audit_figure(make(draw), regime="chart")
    assert {a["code"] for a in r["repair_actions"] if a["channel"] == "transparency"} == expected
    if "opaque_occlusion" in expected:
        assert any("Estimate" in a["elements"] for a in r["repair_actions"])


def test_composite_consistency(make):
    r = audit_figure(make(panels))
    assert r["detected_regime"] == "composite" and r["passed"]
    assert r["channels"]["layout"]["panel_count"] == 2


def test_composite_rescaling(make):
    r = audit_figure(make(lambda p: panels(p, size=6)))
    assert {"small_font", "panel_font_ratio"} <= codes(r)
    assert "panel_font_ratio" not in codes(audit_figure(r["path"], max_panel_font_ratio=2))


def test_panel_row_baseline(make):
    assert "tag_row_alignment" in codes(audit_figure(make(lambda p: panels(p,y=34))))


def test_panel_column_alignment(make):
    def draw(p):
        p.insert_text((30, 30), "a")
        p.insert_text((34, 150), "b")
    assert "tag_column_alignment" in codes(audit_figure(make(draw)))


def test_subscript_and_superscript_units(make):
    def draw(p):
        p.insert_text((20, 45), "Mg ha", fontsize=10)
        x = 20+pdf.get_text_length("Mg ha", fontsize=10)
        p.insert_text((x, 41), "-1", fontsize=5)
        p.insert_text((80, 90), "CO", fontsize=10)
        p.insert_text((80+pdf.get_text_length("CO", fontsize=10), 92), "2", fontsize=5)
    r = audit_figure(make(draw))
    assert r["passed"] and r["channels"]["relative_size"]["exempt_scripts"] == 2


def test_standalone_small_digits_fail(make):
    assert "small_font" in codes(audit_figure(make(lambda p: p.insert_text((40, 40), "10", fontsize=4))))


def test_final_print_scale(make):
    r = audit_figure(make(lambda p: p.insert_text((40, 40), "Text", fontsize=10), width=WIDTH*2))
    assert {"small_font", "column_width"} <= codes(r)
    assert r["channels"]["relative_size"]["min_body_pt"] == pytest.approx(5)


def test_missing_font_program(make):
    path = make(lambda p: p.insert_text((40, 40), "Value"))
    assert codes(audit_figure(path, require_font="Helvetica")) == {"font_program"}
    assert "font_family" in codes(audit_figure(path, require_font="Times"))


@pytest.mark.parametrize("fonttype", [3, 42])
def test_matplotlib_font_embedding_and_scientific_units(tmp_path, fonttype):
    import matplotlib as mpl
    from matplotlib.figure import Figure
    path = tmp_path/"plot.pdf"
    with mpl.rc_context({"pdf.fonttype":fonttype, "font.family":"DejaVu Sans"}):
        fig = Figure(figsize=(159.2/25.4, 2))
        fig.text(.2, .5, "Mg ha⁻¹", fontsize=10)
        fig.savefig(path)
    r = audit_figure(path, require_font="DejaVu Sans")
    assert ("type3_font" in codes(r)) == (fonttype == 3)
    if fonttype == 42:
        assert r["passed"]


@pytest.mark.parametrize("token", ["Codex", "Antigravity", "gpt-6", "C:\\", "D:\\", "/Users/", "/home/"])
def test_leaks(make, token):
    path = make(lambda p: p.insert_text((30, 60), "source "+token), metadata={"subject":"source "+token})
    assert {"internal_token", "metadata_token"} <= codes(audit_figure(path))
    assert audit_figure(path, allow_internal_tokens=True)["passed"]


def test_all_pages(make):
    path = make()
    with pdf.open(path) as doc:
        doc.new_page(width=WIDTH, height=230).insert_text((45, 50), "Hidden on page two", fontsize=4)
        doc.saveIncr()
    r = audit_figure(path)
    assert len(r["pages"]) == 2 and r["repair_actions"][0]["page"] == 2


def test_png_resolution_alpha_and_width(tmp_path):
    path = tmp_path/"panel.png"
    Image.new("RGBA", (1880, 700), (50, 20, 80, 0)).save(path, dpi=(300,300))
    r = audit_figure(path)
    assert r["passed"] and r["regime_features"]["bg_fill_ratio"] == 0
    assert r["channels"]["clarity"]["min_dpi"] == pytest.approx(300, abs=.1)
    assert "raster_present" in codes(audit_figure(path, pure_vector=True))


def test_png_missing_dpi(tmp_path):
    path = tmp_path/"low.png"
    Image.new("RGB", (300,120), "white").save(path)
    assert codes(audit_figure(path)) == {"low_raster_dpi", "unknown_width"}


def test_png_regime_uses_pixels(tmp_path):
    path = tmp_path/"untitled.png"
    im = Image.new("RGB", (1800,800), "white")
    draw = ImageDraw.Draw(im)
    for x in (200,900):
        draw.rectangle((x,200,x+500,580), fill="lightblue")
    im.save(path)
    assert audit_figure(path)["detected_regime"] == "arch"


def test_variants_style_only(make):
    def variant(color):
        return lambda p: p.draw_line((30, 40), (100, 90), color=color)
    a = make(variant((1,0,0)), name="A.pdf")
    b = make(variant((0,0,1)), name="B.pdf")
    r = audit_figure_set([a,b], mode="variants")
    assert r["passed"] and r["aesthetic_winner_selection"] == "DEFERRED_TO_HUMAN"


def test_variants_changed_values_and_marks(make):
    def variant(y):
        def draw(p):
            p.insert_text((20, 110), str(y))
            p.draw_line((20, 40), (100, y), color=(1,0,0))
        return draw
    a = make(variant(60), name="a.pdf")
    b = make(variant(70), name="b.pdf")
    r = audit_figure_set([a,b], mode="variants")
    assert {"variant_numbers","variant_marks"} <= codes(r) and not r["passed"]


def test_all_variants_checked(make):
    a, b = make(panels, name="a.pdf"), make(lambda p: p.insert_text((20,30), "Codex"), name="b.pdf")
    r = audit_figure_set([a,b], mode="variants")
    assert {"internal_token", "variant_panel_count", "variant_tags"} <= codes(r)
    assert r["figures"][0]["passed"] and not r["figures"][1]["passed"]


def test_series_pairwise_extremes_and_coordinates(make):
    def draw(size, pen, family):
        def paint(p):
            p.insert_text((20,40), "12", fontsize=size, fontname=family)
            p.draw_line((20,160),(420,160),width=pen)
        return paint
    paths = [make(draw(9,.9,"helv"),"a.pdf"), make(draw(8,.65,"helv"),"b.pdf"), make(draw(10,1.15,"cour"),"c.pdf")]
    r = audit_figure_set(paths, mode="series")
    assert {"series_tick_pt","series_spine_pt","series_primary_font"} <= codes(r)
    a = next(a for a in r["repair_actions"] if a["code"]=="series_tick_pt")
    assert a["path"] == str(paths[2]) and "12" in a["elements"] and a["target"]["reference"] == pytest.approx(8)


def test_series_native_width(make):
    a = make(name="a.pdf")
    b = make(name="b.pdf", width=WIDTH+3)
    assert "series_width_mm" in codes(audit_figure_set([a,b], mode="series", no_width_check=True))


def test_cli_directory_glob_repeat_and_json(make, tmp_path, capsys):
    a,b = make(name="one.pdf"), make(name="two.pdf")
    for args, n in [(["--dir",str(tmp_path),"--glob","one*.pdf"], 1),
                    (["--figure",str(a),"--figure",str(b)], 2),
                    (["--series",str(a),str(b)], 2), (["--variants",str(a),str(b)], 2)]:
        out = tmp_path/"report.json"
        assert main(["fig-audit",*args,"--json-out",str(out)]) == 0
        r = json.loads(capsys.readouterr().out)
        assert len(r["figures"]) == n and json.loads(out.read_text("utf-8")) == r


def test_output_alias_and_invalid_usage(make, tmp_path):
    path = make()
    link = tmp_path/"alias.json"
    os.link(path, link)
    data = path.read_bytes()
    for args in [[], ["--dir",str(tmp_path),"--json-out",str(link)], ["--dir",str(tmp_path),"--glob","*.eps"],
                 ["--variants",str(path)], ["--series",str(path),"--figure",str(path)],
                 ["--figure",str(path),"--min-raster-dpi","nan"], ["--figure",str(path),"--target-width-mm","0"]]:
        assert main(["fig-audit",*args]) == 2
    assert path.read_bytes() == data


@pytest.mark.parametrize("suffix", [".pdf",".png",".txt"])
def test_corrupt_input(tmp_path, suffix):
    path = tmp_path/("bad"+suffix)
    path.write_bytes(b"broken")
    with pytest.raises(AuditInputError):
        audit_figure(path)
    assert main(["fig-audit","--figure",str(path)]) == 2


def test_core_import_stays_lazy():
    cmd = "import sys;from research_guardrails.cli import main;main(['--version']);assert 'pymupdf' not in sys.modules and 'PIL' not in sys.modules"
    subprocess.run([sys.executable,"-B","-c",cmd], check=True)


def test_categorical_panel_label_parity(make):
    a = make(lambda p: p.insert_text((40,40), "Control"), "a.pdf")
    b = make(lambda p: p.insert_text((40,40), "Treated"), "b.pdf")
    r = audit_figure_set([a,b],mode="variants")
    notes = [a for a in r["repair_actions"] if a["code"] == "variant_labels"]
    assert {a["elements"][0] for a in notes} == {"Control", "Treated"}
    assert all(a["bbox_pt"][0] == 40 and a["bbox_pt"][2] < 100 for a in notes)


def test_opaque_band_near_line_endpoint(make):
    def draw(p):
        p.draw_line((10, 80), (420, 82), color=(0,0,1))
        p.draw_rect((350, 50, 430, 115), color=None, fill=(.8,.6,.5))
    assert "opaque_occlusion" in codes(audit_figure(make(draw), regime="chart"))


def test_triangle_bbox_alone_isnt_occlusion(make):
    def draw(p):
        p.insert_text((130, 135), "Outside")
        p.draw_polyline([(30,30), (210,30), (30,150)], closePath=True, fill=(.8,.5,.2))
    assert "opaque_occlusion" not in codes(audit_figure(make(draw), regime="chart"))


def test_rotated_image_dpi(make):
    def draw(p):
        buf = io.BytesIO()
        Image.new("RGB", (400, 1200), "gray").save(buf, "PNG")
        p.insert_image((25, 25, 241, 97), stream=buf.getvalue(), rotate=90)
    r = audit_figure(make(draw))
    assert r["channels"]["clarity"]["min_dpi"] == pytest.approx(400, abs=.001)


def test_print_scaled_pdf_form(make):
    src = make(lambda p: p.insert_text((30,45), "Data label", fontsize=10), "original.pdf")
    def draw(p):
        with pdf.open(src) as source:
            p.show_pdf_page(pdf.Rect(20, 30, 20+WIDTH/2, 145), source, 0)
    r = audit_figure(make(draw, "scaled.pdf"))
    assert r["channels"]["relative_size"]["min_body_pt"] == pytest.approx(5, abs=.01)
    assert "small_font" in codes(r)


def test_rotated_page_print_width_and_coordinates(make):
    def draw(p):
        p.insert_text((25, 60), "Small", fontsize=5)
        p.set_rotation(90)
    r = audit_figure(make(draw, width=200, height=WIDTH))
    assert codes(r) == {"small_font"}
    assert r["repair_actions"][0]["bbox_pt"][0] == 25


def test_xmp_and_hidden_text_leaks(make):
    def draw(p):
        p.insert_text((40,50), "Codex", render_mode=3)
        p.parent.set_xml_metadata("<metadata>/home/author</metadata>")
    assert codes(audit_figure(make(draw))) >= {"metadata_token","internal_token"}


def test_png_colorbar_reversal(tmp_path):
    path = tmp_path/"map.png"
    image = Image.new("RGB", (1200, 540), "white")
    draw = ImageDraw.Draw(image)
    for i, color in enumerate(["#144060", "#91e8cd", "#255485"]):
        draw.rectangle((120+i*200, 300, 319+i*200, 332), fill=color)
    image.save(path)
    r = audit_figure(path, regime="map")
    assert "ramp_reversal" in codes(r)
    assert "ramp_reversal" not in codes(audit_figure(path, regime="map", allow_diverging_cmap=True))


def test_wide_spatial_raster_isnt_colorbar(make):
    def draw(p):
        buf = io.BytesIO()
        img = Image.new("RGB", (1800,200))
        pen = ImageDraw.Draw(img)
        for y in range(4):
            for x in range(9):
                pen.rectangle((x*200,y*50,x*200+199,y*50+49), fill=((x%4)*65,(y%3)*90,80))
        img.save(buf,"PNG")
        p.insert_image((20,50,430,96), stream=buf.getvalue())
    assert "ramp_reversal" not in codes(audit_figure(make(draw),regime="map"))


def test_gray_chart_with_colored_background_still_chart(make):
    def draw(p):
        p.draw_rect(p.rect, fill=(.7,.8,.9))
        p.draw_line((10,180),(430,180))
        p.draw_line((10,45),(430,165))
    r = audit_figure(make(draw))
    assert r["detected_regime"] == "chart" and "background_fill" in codes(r)
