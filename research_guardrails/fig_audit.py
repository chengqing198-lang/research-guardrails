"""Print-scale scientific figure audits. Coordinates use unrotated, top-left page points."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import math
from pathlib import Path
import re
from statistics import median

import numpy as np
from scipy import ndimage

from ._io import AuditInputError


CHANNELS = ("color", "clarity", "relative_size", "transparency", "stroke_width", "layout")
REGIMES = ("arch", "map", "chart", "composite")
TOKEN = re.compile(r"Codex|Antigravity|gpt-6|[CD]:\\|/Users/|/home/", re.I)
TAG = re.compile(r"(?:\(([a-z])\)|([a-z])\)?)$", re.I)
NUMBER = re.compile(r"[−+-]?(?:\d+(?:[.,]\d+)*|\.\d+)(?:[eE][−+-]?\d+)?%?$")
MM = 25.4 / 72


@dataclass(frozen=True)
class _Options:
    regime: str = "auto"
    target_width_mm: float = 159.2
    width_tol_mm: float = .35
    no_width_check: bool = False
    min_font_pt: float = 6.5
    require_font: str | None = None
    pure_vector: bool = False
    min_raster_dpi: float = 250
    min_oklch_contrast: float = .22
    allow_internal_tokens: bool = False
    allow_filled_bg: bool = False
    allow_diverging_cmap: bool = False
    max_panel_font_ratio: float = 1.45
    max_series_font_drift_pt: float = 1.5
    max_series_stroke_drift_pt: float = .35
    strict: bool = False

    def __post_init__(self):
        if self.regime not in ("auto", *REGIMES):
            raise AuditInputError("unknown figure regime")
        for key, val in vars(self).items():
            if isinstance(val, (float, int)) and (not math.isfinite(val) or val < 0):
                raise AuditInputError(f"{key} must be finite and nonnegative")
        if self.target_width_mm <= 0 or self.max_panel_font_ratio < 1 or self.min_oklch_contrast > 1:
            raise AuditInputError("invalid target width, panel font ratio or lightness contrast")
        if self.require_font is not None and not self.require_font.strip():
            raise AuditInputError("require_font needs a font family name")


def _area(b):
    return max(0., b[2] - b[0]) * max(0., b[3] - b[1])


def _intersection(a, b):
    return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])


def _union(a, b):
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _inside(point, box, margin=0):
    x, y = point
    return box[0]-margin <= x <= box[2]+margin and box[1]-margin <= y <= box[3]+margin


def _action(channel, code, page, box, elements, measured, target, hint, severity="error"):
    return dict(channel=channel, code=code, severity=severity, page=page,
                bbox_pt=[round(float(v), 2) for v in box], elements=list(elements),
                measured=measured, target=target, fix_hint=hint)


def _lab(rgb, cvd=False):
    """IEC sRGB to Oklab. Optionally apply the Machado full-deuteranopia matrix in linear RGB."""
    rgb = np.asarray(rgb)
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    if cvd:
        linear = np.clip(linear @ np.array([[.367322, .860646, -.227968],
                                            [.280085, .672501, .047413],
                                            [-.011820, .042940, .968881]]).T, 0, 1)
    lms = np.cbrt(linear @ np.array([[.41222147, .53633254, .05144599],
                                      [.21190350, .68069955, .10739696],
                                      [.08830246, .28171884, .62997870]]).T)
    return lms @ np.array([[.21045426, .79361779, -.00407205], [1.97799850, -2.42859221, .45059371],
                           [.02590404, .78277177, -.80867577]]).T


def _rgb(color):
    if color is None:
        return None
    col = np.atleast_1d(color)
    if len(col) == 4:
        col = (1-col[:3]) * (1-col[3])
    return tuple(float(x) for x in np.broadcast_to(col, (3,)))


@dataclass
class _Text:
    value: str
    box: tuple
    origin: tuple
    size: float
    font: str
    color: tuple
    alpha: float
    seq: int


def _text_runs(page, fitz):
    raw = page.get_text("rawdict", flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)
    visible = {tuple(round(v, 2) for v in ch["origin"]) for block in raw["blocks"] if block["type"] == 0
               for line in block["lines"] for span in line["spans"] for ch in span["chars"]}
    runs = []
    for s in page.get_texttrace():
        if s["type"] == 3 or s["opacity"] <= 0:
            continue
        dx, dy = s["dir"]
        prev = None
        run = None
        for code, _, pos, box in s["chars"]:
            if tuple(round(v, 2) for v in pos) not in visible:
                run = prev = None
                continue
            if prev:
                x, y = pos[0]-prev[0], pos[1]-prev[1]
                along, across = x*dx+y*dy, abs(y*dx-x*dy)
                if across > .20*s["size"] or not -.2*s["size"] <= along <= 1.5*s["size"]:
                    run = None
            char = chr(code) if 0 <= code <= 0x10ffff else "\ufffd"
            if run is None:
                run = _Text(char, box, pos, s["size"], s["font"], _rgb(s["color"]), s["opacity"], s["seqno"])
                runs.append(run)
            else:
                run.value += char
                if char.strip():
                    run.box = _union(run.box, box)
            prev = pos
    return [r for r in runs if r.value.strip() and _area(r.box)]


@dataclass
class _Path:
    box: tuple
    raw: tuple
    items: list
    rect: bool
    fill: tuple | None
    stroke: tuple | None
    width: float
    alpha: float
    seq: int
    role: str

    @property
    def label(self):
        return f"{self.role} path #{self.seq} ({len(self.items)} segments)"


def _paths(page):
    paths, clips, panels = [], {}, set()
    for p in page.get_drawings(extended=True):
        level = p["level"]
        clips = {k: b for k, b in clips.items() if k < level}
        clip = clips[max(clips)] if clips else tuple(page.rect)
        if p["type"] == "clip":
            clip = clips[level] = _intersection(clip, p["scissor"])
            if .035 < _area(clip)/page.rect.get_area() < .90:
                panels.add(clip)
            continue
        if p["type"] not in ("s", "f", "fs") or not p["items"]:
            continue
        raw = tuple(p["rect"])
        box = _intersection(raw, clip)
        if box[2] < box[0] or box[3] < box[1]:
            continue
        items = p["items"]
        rect = len(items) == 1 and items[0][0] == "re"
        stroke, fill = _rgb(p.get("color")), _rgb(p.get("fill"))
        if p.get("stroke_opacity") == 0:
            stroke = None
        w, h = raw[2]-raw[0], raw[3]-raw[1]
        axial = min(w, h) < .1 and max(w, h) >= .10*min(page.rect.width, page.rect.height)
        neutral = stroke and max(stroke)-min(stroke) < .08
        if rect and stroke and neutral and (fill is None or min(fill) > .99) and .025 < _area(box)/page.rect.get_area() < .99:
            role = "axis"
        elif axial and stroke and (neutral or (min(stroke) > .62 and max(stroke)-min(stroke) < .16)):
            dashed = p.get("dashes", "[] 0").split("]")[0].strip("[ ")
            role = "grid" if min(stroke) > .48 or dashed else "axis"
        elif stroke and not rect and (not neutral or max(w, h) > 4):
            role = "data"
        elif fill and min(fill) < .98:
            role = "mark"
        else:
            role = "shape"
        paths.append(_Path(box, raw, items, rect, fill, stroke, p.get("width") or 0.,
                           p.get("fill_opacity") if fill else 1., p["seqno"], role))
    return paths, sorted(panels)


def _disjoint(boxes):
    result = []
    for box in sorted(boxes, key=_area, reverse=True):
        if all(_area(_intersection(box, b)) < .22*min(_area(box), _area(b)) for b in result):
            result.append(box)
    return sorted(result, key=lambda b: (b[1], b[0]))


def _raster_features(image):
    from PIL import Image

    rgb = np.asarray(image.resize((300, 200), Image.Resampling.BOX), dtype=float)/255
    lab = _lab(rgb)
    light = lab[:, :, 0]
    chroma = np.linalg.norm(lab[:, :, 1:], axis=-1)
    ink = (light < .975) | (chroma > .025)
    edge = np.maximum(np.abs(np.diff(light, prepend=light[:, :1], axis=1)),
                      np.abs(np.diff(light, prepend=light[:1], axis=0)))
    # Connected ink regions separated by gutters are candidate panels. Compact uniform
    # pastel regions are also evidence for diagram containers in a flattened export.
    labels, _ = ndimage.label(ndimage.binary_closing(ink, structure=np.ones((3, 4))))
    clusters = []
    for sl in ndimage.find_objects(labels):
        y, x = sl
        if x.stop-x.start >= 36 and y.stop-y.start >= 28:
            clusters.append((x.start/300, y.start/200, x.stop/300, y.stop/200))
    flat = (chroma > .023) & (light > .62) & (edge < .018)
    components, _ = ndimage.label(flat)
    modules = 0
    for i, sl in enumerate(ndimage.find_objects(components), 1):
        region = components[sl]
        if min(region.shape) >= 7 and 120 <= region.size < .35*ink.size and (region == i).mean() > .78:
            modules += 1
    return dict(bg_fill_ratio=float((ink & (edge < .018)).mean()), whitespace_ratio=float((~ink).mean()),
                chromatic_area_ratio=float((chroma > .035).mean()), edge_rms=float(np.sqrt(np.mean(edge**2))),
                raster_modules=modules, raster_clusters=clusters)


def _tag(text):
    m = TAG.fullmatch(text.value.strip())
    return (m[1] or m[2]).lower() if m else None


def _geometry(box, texts, paths, images, clips, pixels):
    area = _area(box)
    frames = [p.box for p in paths if p.rect and p.role != "mark" and .024 < _area(p.box)/area < .93]
    frames.extend(i["bbox"] for i in images if .024 < _area(i["bbox"])/area < .93)
    panels = _disjoint(clips or frames)
    by_tag = defaultdict(list)
    for t in texts:
        if _tag(t):
            by_tag[_tag(t)].append(t)
    tags = []
    for letter in "abcdefghijklmnopqrstuvwxyz":
        if len(by_tag[letter]) != 1:
            break
        tags.append(by_tag[letter][0])
    if len(tags) < 2:
        tags = []
    modules = sum(p.fill is not None and min(p.fill) < .99 and .003 < _area(p.box)/area < .7 and
                  (p.rect or (len(p.items) <= 12 and any(it[0] == "c" for it in p.items))) and
                  any(_inside(_center(t.box), p.box) for t in texts) for p in paths)
    spatial = max((_area(i["bbox"])/area for i in images), default=0.)
    image_share = sum(_area(_intersection(i["bbox"], box))/area for i in images)
    geography = any(re.search(r"[°º]\s*[NSEW]\b|\blongitude\b|\blatitude\b", t.value, re.I) for t in texts)
    flat_only = not (paths or texts)
    if modules >= 2 and not clips:
        detected = "arch"
    elif len(images) >= 3 and image_share > .40 and pixels["chromatic_area_ratio"] > .18:
        detected = "map"
    elif tags or (len(_disjoint(clips)) >= 2 and not modules):
        detected = "composite"
    elif modules >= 2 or (flat_only and pixels["raster_modules"] >= 2):
        detected = "arch"
    elif geography or (.16 < spatial < .96):
        detected = "map"
    elif any(p.role == "axis" for p in paths) and any(p.role == "data" for p in paths):
        detected = "chart"
    elif pixels["bg_fill_ratio"] > .30 and pixels["chromatic_area_ratio"] > .16:
        detected = "map"
    elif len(panels) >= 2 or (flat_only and len(pixels["raster_clusters"]) >= 2):
        detected = "composite"
    else:
        detected = "chart"
    if flat_only and not panels:
        panels = [tuple(v*box[j % 2+2] for j, v in enumerate(b)) for b in pixels["raster_clusters"]]
    features = dict(**pixels, text_runs=len(texts), vector_paths=len(paths), embedded_images=len(images),
                    largest_image_area_share=spatial, labeled_containers=modules, geo_labels=geography,
                    panel_boxes_pt=panels, panel_tags=[t.value for t in tags], auto_regime=detected)
    return features, panels, tags


def _script(t, texts):
    if len(t.value.strip()) >= 4:
        return False
    for base in texts:
        if base.size <= t.size*1.12:
            continue
        gap = min(abs(t.box[0]-base.box[2]), abs(base.box[0]-t.box[2]))
        offset = abs(t.origin[1]-base.origin[1])/base.size
        modifier = all(char in "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿᵢ₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎" for char in t.value.strip())
        if gap <= .38*base.size and offset <= .85 and (offset >= .13 or modifier):
            return True
    return False


def _check_text_tokens(page, texts, emit):
    # Scan extracted lines as well as visible runs. A tool name may span two fonts
    # or be painted with PDF's invisible text rendering mode.
    def report(value, box, token):
        emit("clarity", "internal_token", box, [value], token, "no internal tokens",
             "Replace this artist's label with Text.set_text(public_label).")
    for t in texts:
        for match in TOKEN.finditer(t.value):
            report(t.value, t.box, match[0])
    for block in page.get_text("dict", flags=0)["blocks"]:
        for line in block.get("lines", []):
            value = "".join(s["text"] for s in line["spans"])
            for match in TOKEN.finditer(value):
                if not any(match[0].lower() in t.value.lower() and
                           _area(_intersection(t.box, line["bbox"])) for t in texts):
                    report(value, line["bbox"], match[0])


def _font_key(font):
    return re.sub(r"[^a-z0-9]", "", re.sub(r"^[A-Z]{6}\+", "", font).lower())


def _family(font):
    family = re.sub(r"(?:ps|mt|bold|italic|oblique|regular)+$", "", _font_key(font))
    return "times" if family == "timesroman" else family


def _font_programs(page, texts, required, emit):
    fonts = defaultdict(list)
    for t in texts:
        fonts[_font_key(t.font)].append(t)
        if required and _font_key(required) not in _font_key(t.font):
            emit("relative_size", "font_family", t.box, [t.value], t.font, required,
                 f"Set the Text artist's fontfamily={required!r}.")
    for xref, _, kind, name, *_ in page.get_fonts():
        matches = fonts.get(_font_key(name), [])
        sample = matches[0] if matches else None
        box = sample.box if sample else tuple(page.rect)
        elements = [name] + ([sample.value] if sample else [])
        if kind == "Type3":
            emit("clarity", "type3_font", box, elements, kind, "embedded TrueType/OpenType",
                 "Set matplotlib.rcParams['pdf.fonttype'] = 42 before saving.")
        elif required:
            _, ext, _, program = page.parent.extract_font(xref)
            if not program or ext.lower() not in {"ttf", "otf", "ttc"}:
                emit("clarity", "font_program", box, elements, {"type": kind, "extension": ext},
                     "embedded TrueType/OpenType", "Use a .ttf font file and set rcParams['pdf.fonttype'] = 42.")


def _sample(image, box, pagebox):
    w, h = image.size
    x0, y0, x1, y1 = [int(v*n/pagebox[i % 2 + 2]) for i, (v, n) in enumerate(zip(box, (w, h, w, h)))]
    x0, y0 = max(0, min(x0, w-1)), max(0, min(y0, h-1))
    return np.asarray(image.crop((x0, y0, max(x0+1, min(w, x1)), max(y0+1, min(h, y1)))), dtype=float)/255


def _polygon(p):
    # Ordered subpaths for coverage tests. Cubic curves are sampled in page coordinates.
    rings = []
    for item in p.items:
        kind = item[0]
        if kind == "re":
            r = item[1]
            rings.append([r.tl, r.tr, r.br, r.bl, r.tl])
        elif kind == "qu":
            q = item[1]
            rings.append([q.ul, q.ur, q.lr, q.ll, q.ul])
        elif kind in ("l", "c"):
            a, b = item[1:3]
            if not rings or rings[-1][-1] != a:
                rings.append([a])
            if kind == "l":
                rings[-1].append(b)
            else:
                c, d = item[3:5]
                for u in (.25, .50, .75, 1.):
                    rings[-1].append(a*(1-u)**3 + b*(3*(1-u)**2*u) + c*(3*(1-u)*u*u) + d*u**3)
    return rings


def _covers(p, point):
    if not _inside(point, p.box):
        return False
    if p.rect:
        return True
    x, y = point
    odd = False
    for ring in _polygon(p):
        prev = ring[-1]
        for cur in ring:
            if (cur[1] > y) != (prev[1] > y):
                if x < (prev[0]-cur[0])*(y-cur[1])/(prev[1]-cur[1])+cur[0]:
                    odd = not odd
            prev = cur
    return odd


def _check_text(texts, body, paths, images, image, box, scale, cfg, emit):
    low = []
    fills = [p for p in paths if p.fill and p.alpha > 0]
    for t in texts:
        if id(t) in body and t.size*scale + 1e-5 < cfg.min_font_pt:
            emit("relative_size", "small_font", t.box, [t.value], t.size*scale, cfg.min_font_pt,
                 f"Set fontsize to at least {math.ceil(cfg.min_font_pt/scale*100)/100:g} source pt.")
        center = _center(t.box)
        under_image = any(_inside(center, i["bbox"]) for i in images)
        if under_image:
            bg = np.median(_sample(image, t.box, box), axis=(0, 1))
        else:
            bg = np.ones(3)
            for p in fills:
                if p.seq >= t.seq:
                    break
                if _covers(p, center):
                    bg = np.asarray(p.fill)*p.alpha + bg*(1-p.alpha)
        fg = np.asarray(t.color)*t.alpha + bg*(1-t.alpha)
        contrast = float(abs(_lab(fg)[0]-_lab(bg)[0]))
        low.append(contrast)
        if contrast < cfg.min_oklch_contrast:
            emit("color", "text_contrast", t.box, [t.value], contrast, cfg.min_oklch_contrast,
                 f"Use Text.set_color('{('black' if _lab(bg)[0] >= .5 else 'white')}') on this background.")
    return min(low, default=None)


def _layout_checks(texts, paths, regime, box, scale, emit):
    active = []
    for t in sorted(texts, key=lambda t: t.box[0]):
        active = [s for s in active if s.box[2] > t.box[0]]
        for s in active:
            overlap = _intersection(t.box, s.box)
            frac = _area(overlap)/min(_area(t.box), _area(s.box))
            if frac > (.001 if regime == "arch" else .05):
                emit("layout", "text_overlap", overlap, [s.value, t.value], frac, 0,
                     "Move one label with Text.set_position((x, y)) until the boxes clear.")
        active.append(t)
    if regime != "arch":
        return None
    aspect = box[2]/box[3]
    if not .45 <= aspect <= 2.8:
        emit("layout", "plate_aspect", box, ["architecture plate"], aspect, [.45, 2.8],
             "Adjust fig.set_size_inches(width, height) and rearrange modules.", "warning")
    containers = [p for p in paths if (p.rect or (p.fill and len(p.items) <= 12 and
                  any(item[0] == "c" for item in p.items))) and .003 < _area(p.box)/_area(box) < .95]
    for p in containers:
        for t in texts:
            overlap = _intersection(t.box, p.box)
            if 0 < _area(overlap) < _area(t.box)-.01:
                emit("layout", "container_border", overlap, [t.value, p.label], list(t.box), list(p.box),
                     "Move the label with Text.set_position toward the module interior.")
    links = [p for p in paths if p.stroke and not p.fill and not p.rect]
    length = sum(math.dist(a, b) for p in links for ring in _polygon(p) for a,b in zip(ring, ring[1:]))
    density = length/(_area(box)*scale)
    if density > .12:
        emit("layout", "connector_density", box, [f"{len(links)} connector candidates"], density, .12,
             "Shorten FancyArrowPatch routes or move connected modules closer.", "warning")
    return density


def _chart_checks(paths, box, scale, emit):
    axes = [p for p in paths if p.role == "axis"]
    data = [p for p in paths if p.role == "data"]
    grid = [p for p in paths if p.role == "grid"]
    w_axis = max((p.width*scale for p in axes), default=None)
    for p in paths:
        if p.rect and p.stroke and p.width*scale >= 2.2 and _area(p.box) > .02*_area(box):
            emit("stroke_width", "heavy_border", p.box, [p.label], p.width*scale, "< 2.2 pt",
                 "Reduce the spine or Rectangle linewidth with set_linewidth(0.8).")
        if p.role == "data" and w_axis is not None and p.width*scale+1e-5 < w_axis:
            emit("stroke_width", "thin_data", p.box, [p.label], p.width*scale, w_axis,
                 f"Set Line2D.set_linewidth({w_axis/scale:.3f}) or reduce spine widths.")
        if not p.fill:
            continue
        if p.alpha < .05:
            emit("transparency", "invisible_fill", p.box, [p.label], p.alpha, ">= 0.05",
                 "Set the intended band's alpha to 0.2 or remove the invisible artist.")
    if data:
        w_data = min(p.width*scale for p in data)
        for p in grid:
            if p.width*scale >= w_data-1e-5:
                emit("stroke_width", "heavy_grid", p.box, [p.label], p.width*scale, f"< {w_data:g} pt",
                     f"Use ax.grid(linewidth={.5*w_data/scale:.3f}).")
    palette = {}
    for p in paths:
        color = p.stroke if p.role == "data" else p.fill if p.role == "mark" else None
        if color and max(color)-min(color) > .04:
            palette.setdefault(color, p)
    if 2 <= len(palette) <= 16:
        for (c, p), (d, q) in combinations(palette.items(), 2):
            for cvd, limit, code in ((False, .08, "category_contrast"), (True, .055, "deuteranopia_distance")):
                dist = float(np.linalg.norm(_lab(c, cvd)-_lab(d, cvd)))
                if dist < limit:
                    emit("color", code, _union(p.box, q.box), [p.label, q.label], dist, limit,
                         "Replace one series color in ax.set_prop_cycle(color=palette).", "warning")


def _covered_segment(p, a, b):
    # Clip to the candidate fill's frame before testing its polygon interior.
    dx, dy = b.x-a.x, b.y-a.y
    low, high = 0., 1.
    for start, step, v0, v1 in ((a.x, dx, p.box[0], p.box[2]), (a.y, dy, p.box[1], p.box[3])):
        if step:
            u, v = sorted(((v0-start)/step, (v1-start)/step))
            low, high = max(low, u), min(high, v)
        elif not v0 <= start <= v1:
            return False
    return low < high and any(_covers(p, (a.x+dx*f, a.y+dy*f))
                              for f in (low*.75+high*.25, (low+high)/2, low*.25+high*.75))


def _occlusion(paths, texts, box, emit):
    for p in paths:
        if not p.fill or p.alpha != 1 or _area(p.box) < .025*_area(box):
            continue
        victims = [(t.box, t.value) for t in texts if t.seq < p.seq and _covers(p, _center(t.box))]
        for q in paths:
            if q.seq >= p.seq or not q.stroke:
                continue
            clipped = _intersection(q.box, p.box)
            if clipped[2] < clipped[0] or clipped[3] < clipped[1]:
                continue
            if any(_covered_segment(p,a,b) for ring in _polygon(q) for a,b in zip(ring,ring[1:])):
                victims.append((q.box, q.label))
        for bounds, label in victims:
            emit("transparency", "opaque_occlusion", _intersection(p.box, bounds), [p.label, label],
                 p.alpha, "place below data, or alpha < 1", "Set the band's zorder below data and labels or use fill_between(..., alpha=0.2).")


def _ramp(values, bounds, elements, emit):
    light = _lab(values)[:, 0]
    # A monotone increasing or decreasing ramp has zero excursion in one direction.
    reversal = min(float((np.maximum.accumulate(light)-light).max()),
                   float((light-np.minimum.accumulate(light)).max()))
    if reversal > .025:
        emit("color", "ramp_reversal", bounds, elements, reversal, "<= 0.025 OKLCH L reversal",
             "Use a sequential colormap such as cmap='viridis', or declare an intentional diverging ramp.")


def _map_checks(paths, images, image, box, emit):
    groups = defaultdict(list)
    for p in paths:
        if p.fill and p.rect:
            for axis in (0, 1):
                groups[(axis, round(p.box[1-axis], 1), round(p.box[3-axis], 1))].append(p)
    for (axis, _, _), paths_in_row in groups.items():
        run = []
        for p in sorted(paths_in_row, key=lambda q: q.box[axis]) + [None]:
            if run and (p is None or abs(p.box[axis]-run[-1].box[axis+2]) > 1):
                if len(run) >= 3:
                    bounds = _union(run[0].box, run[-1].box)
                    if bounds[axis+2]-bounds[axis] >= 2*(bounds[3-axis]-bounds[1-axis]):
                        _ramp([q.fill for q in run], bounds, [q.label for q in run], emit)
                run = []
            if p:
                run.append(p)
    for img in images:
        b = img["bbox"]
        w, h = b[2]-b[0], b[3]-b[1]
        if max(w,h) >= 3*min(w,h) > 0:
            pixels = _sample(image, b, box)
            strip = pixels if w > h else pixels.transpose(1, 0, 2)
            profile = np.median(strip, axis=0)
            if np.quantile(np.max(abs(strip-profile), axis=2), .85) < .04:
                _ramp(profile, b, ["raster colorbar"], emit)


def _panel_checks(panels, tags, body, box, scale, cfg, emit):
    frames = {}
    if len(panels) == len(tags):
        for t in tags:
            frames[id(t)] = min(panels, key=lambda b: math.dist(t.origin, b[:2]))
        if len(set(tuple(b) for b in frames.values())) != len(tags):
            frames.clear()
    for a, b in combinations(tags, 2):
        for axis, name in ((1, "row"), (0, "column")):
            jitter = abs(a.origin[axis]-b.origin[axis])
            if frames and abs(frames[id(a)][axis]-frames[id(b)][axis])*scale > 2.5:
                continue
            if abs(a.origin[1-axis]-b.origin[1-axis]) < .09*box[3-axis]:
                continue
            if jitter <= .12*box[axis+2] and jitter*scale > 2.5+1e-5:
                emit("layout", "tag_"+name+"_alignment", _union(a.box, b.box), [a.value, b.value],
                     jitter*scale, 2.5, "Align panel labels with fig.text in a shared figure coordinate system.")
    if len(panels) >= 2:
        centers = [_center(b) for b in panels]
    elif tags:
        centers = [t.origin for t in tags]
    else:
        return []
    groups = defaultdict(list)
    for t in body:
        pos = _center(t.box)
        if len(panels) >= 2:
            # Distance to the frame, including tick labels just outside the axes.
            def distance(i):
                x, y, u, v = panels[i]
                return math.hypot(max(x-pos[0], 0, pos[0]-u), max(y-pos[1], 0, pos[1]-v))
            idx = min(range(len(panels)), key=distance)
        else:
            # Labels follow the upper left tag of their panel.
            candidates = [i for i,(x,y) in enumerate(centers) if x <= pos[0]+8 and y <= pos[1]+8]
            idx = min(candidates or range(len(centers)), key=lambda i: math.dist(pos, centers[i]))
        groups[idx].append(t)
    sizes = []
    for role in ("body", "tick"):
        representatives = []
        for group in groups.values():
            selected = [t for t in group if bool(NUMBER.fullmatch(t.value.strip())) == (role == "tick")]
            if selected:
                size = median(t.size for t in selected)*scale
                representatives.append((size, min(selected, key=lambda t: abs(t.size*scale-size))))
                sizes.append(size)
        if len(representatives) >= 2:
            ordered = sorted(representatives, key=lambda pair: pair[0])
            (small, a), (large, b) = ordered[0], ordered[-1]
            if large/small > cfg.max_panel_font_ratio:
                emit("relative_size", "panel_font_ratio", _union(a.box, b.box), [a.value, b.value],
                     {"role": role, "small_pt": small, "large_pt": large, "ratio": large/small},
                     cfg.max_panel_font_ratio, "Compose panels at final size and set matching fontsize and tick_params(labelsize=...).")
    return sizes


def _variant_evidence(paths, panels, box, tags, texts, images):
    """Observable mark geometry relative to its plotting frame, independent of ink and pen width."""
    records = defaultdict(list)
    def panel_at(pos):
        if panels:
            return min(range(len(panels)), key=lambda j: math.hypot(
                max(panels[j][0]-pos[0], 0, pos[0]-panels[j][2]),
                max(panels[j][1]-pos[1], 0, pos[1]-panels[j][3])))
        if tags:
            candidates = [j for j,t in enumerate(tags) if all(v <= u+8 for v,u in zip(t.origin, pos))]
            return min(candidates or range(len(tags)), key=lambda j: math.dist(pos, tags[j].origin))
        return 0
    for t in texts:
        value = t.value.strip()
        index = panel_at(_center(t.box))
        records["labels"].append(((index, value), t.box, t.value))
        for n in re.findall(r"[−+-]?\d+(?:\.\d+)?", value):
            records["numbers"].append(((index, n), t.box, t.value))
    for t in tags:
        records["tags"].append((_tag(t), t.box, t.value))
    for i in images:
        records["rasters"].append(((panel_at(_center(i["bbox"])), i["digest"].hex()), i["bbox"], f"image {i['number']}"))
    for p in paths:
        if p.role not in ("data", "mark"):
            continue
        idx = panel_at(_center(p.box))
        frame = panels[idx] if panels else box
        def point(pt):
            return tuple(round((pt[i]-frame[i])/max(.001, frame[i+2]-frame[i]), 4) for i in (0, 1))
        vertices = []
        for item in p.items:
            if item[0] == "re":
                vertices.extend([point(item[1].tl), point(item[1].br)])
            elif item[0] == "qu":
                vertices.extend(map(point, item[1]))
            else:
                vertices.extend(map(point, item[1:]))
        digest = sha256(repr(vertices).encode()).hexdigest()
        records["marks"].append(((idx, digest), p.box, p.label))
    return records


def _raster_ramps(image, box, emit):
    """Find narrow, transversely uniform color strips against a different surround."""
    from PIL import Image

    small = image.copy()
    small.thumbnail((400, 400), Image.Resampling.BOX)
    rgb = np.asarray(small, dtype=float)/255
    found = []
    for vertical in (False, True):
        field = rgb.transpose(1, 0, 2) if vertical else rgb
        h, w, _ = field.shape
        for y in range(2, h-2, 2):
            row = field[y]
            same = np.max(abs(field[y-2]-row)+abs(field[y+2]-row), axis=1) < .045
            foreground = row.min(axis=1) < .96
            strip = ndimage.binary_closing(same & foreground, structure=np.ones(3))
            for sl in ndimage.find_objects(ndimage.label(strip)[0]):
                x0, x1 = sl[0].start, sl[0].stop
                if x1-x0 < max(20, w*.10):
                    continue
                profile = row[x0:x1]
                if np.max(np.ptp(profile, axis=0)) < .15:
                    continue
                # A colorbar ends on both transverse sides within a fraction of its length.
                reach = max(4, (x1-x0)//4)
                surrounds = [field[max(0,y-reach), x0:x1], field[min(h-1,y+reach), x0:x1]]
                if any(np.mean(np.max(abs(r-profile), axis=1) > .10) < .70 for r in surrounds):
                    continue
                bounds = (x0/w, (y-2)/h, x1/w, (y+2)/h)
                if vertical:
                    bounds = bounds[1], bounds[0], bounds[3], bounds[2]
                bounds = tuple(v*box[i%2+2] for i,v in enumerate(bounds))
                if not any(math.dist(_center(bounds), _center(b)) < .12*max(box) for b in found):
                    _ramp(profile, bounds, ["rendered colorbar strip"], emit)
                    found.append(bounds)


def _page_report(cfg, number, box, display_width, image, *, compare=False, page=None, images=(), paths=(), clips=(),
                 texts=(), metadata=None, native_width=True):
    actions = []
    def emit(channel, code, bounds, elements, measured, target, hint, severity="error"):
        actions.append(_action(channel, code, number, bounds, elements, measured, target, hint, severity))

    scale = cfg.target_width_mm/(display_width*MM)
    features, panels, tags = _geometry(box, texts, paths, images, clips, _raster_features(image))
    regime = features["auto_regime"] if cfg.regime == "auto" else cfg.regime
    if not cfg.no_width_check:
        if not native_width:
            emit("layout", "unknown_width", box, ["PNG without physical resolution"], None, cfg.target_width_mm,
                 "Save with fig.savefig(path, dpi=300) to record physical resolution.", "warning")
        elif abs(display_width*MM-cfg.target_width_mm) > cfg.width_tol_mm+1e-5:
            emit("layout", "column_width", box, ["page width"], display_width*MM, cfg.target_width_mm,
                 f"Use fig.set_figwidth({cfg.target_width_mm/25.4:.6f}) and save without bbox_inches='tight'.")
    if metadata and not cfg.allow_internal_tokens:
        for key, value in metadata.items():
            for match in TOKEN.finditer(value or ""):
                emit("clarity", "metadata_token", box, [key, match[0]], match[0], "no internal tokens",
                     "Edit this field using doc.set_metadata(...) or doc.set_xml_metadata(...).")
    if cfg.require_font and not texts:
        emit("clarity", "font_unverifiable", box, ["no extractable text"], None, cfg.require_font,
             "Export editable text with the required font and rcParams['pdf.fonttype'] = 42.")
    if page is not None:
        _font_programs(page, texts, cfg.require_font, emit)
        if not cfg.allow_internal_tokens:
            _check_text_tokens(page, texts, emit)
    if cfg.pure_vector and page is not None:
        placed = {i.get("xref") for i in images}
        for xref, _, w, h, *_ in page.get_images(full=True):
            if xref not in placed:
                emit("clarity", "raster_present", box, [f"PDF image resource xref {xref} ({w} x {h} px)"],
                     1, 0, "Remove unused image references and save the vector document with garbage collection.")
    dpis = []
    for i in images:
        a,b,c,d,_,_ = i["transform"]
        dpi = min(72*i["width"]/max(math.hypot(a,b), 1e-8), 72*i["height"]/max(math.hypot(c,d), 1e-8))/scale
        dpis.append(dpi)
        label = f"image {i['number']} ({i['width']} x {i['height']} px)"
        if cfg.pure_vector:
            emit("clarity", "raster_present", i["bbox"], [label], 1, 0,
                 "Export the artist as PDF paths with rasterized=False and replace imshow with vector geometry.")
        elif dpi+1e-4 < cfg.min_raster_dpi:
            emit("clarity", "low_raster_dpi", i["bbox"], [label], dpi, cfg.min_raster_dpi,
                 f"Regenerate the source raster at >= {math.ceil(cfg.min_raster_dpi)} dpi at final print size.")
    bg_limit = {"chart": .50, "map": .96}.get(regime)
    if bg_limit and features["bg_fill_ratio"] > bg_limit and not (regime == "chart" and cfg.allow_filled_bg):
        emit("color", "background_fill", box, ["rendered background"], features["bg_fill_ratio"], bg_limit,
             "Use ax.set_facecolor('white') and reduce the area of filled patches.")
    scripts = {id(t) for t in texts if t.size*scale < cfg.min_font_pt and _script(t, texts)}
    body = [t for t in texts if id(t) not in scripts]
    contrast = _check_text(texts, {id(t) for t in body}, paths, images, image, box, scale, cfg, emit)
    density = _layout_checks(texts, paths, regime, box, scale, emit)
    if regime == "chart":
        _chart_checks(paths, box, scale, emit)
        _occlusion(paths, texts, box, emit)
    if regime == "map" and not cfg.allow_diverging_cmap:
        _map_checks(paths, images, image, box, emit)
        if not paths and features["largest_image_area_share"] > .96:
            _raster_ramps(image, box, emit)
    body = [t for t in body if t not in tags]
    panel_sizes = _panel_checks(panels, tags, body, box, scale, cfg, emit) if regime == "composite" else []
    fonts = Counter()
    for t in body:
        fonts[_family(t.font)] += len(t.value.strip())
    axes = [p for p in paths if p.role == "axis"]
    axis_width = median(p.width*scale for p in axes) if axes else None
    def typical(items):
        return median(t.size*scale for t in items) if items else None
    ticks = [t for t in body if NUMBER.fullmatch(t.value.strip())]
    labels = [t for t in body if not NUMBER.fullmatch(t.value.strip())]
    if panels:
        # Exclude titles, legends, and annotations inside axes when axis-label positions are visible.
        axis_labels = [t for t in labels for x,y,u,v in panels if
                       (x <= _center(t.box)[0] <= u and v <= t.box[1] <= v+5*t.size) or
                       (y <= _center(t.box)[1] <= v and x-5*t.size <= t.box[2] <= x)]
        if axis_labels:
            labels = axis_labels
    primary = fonts.most_common(1)[0][0] if fonts else None
    style = dict(primary_font=primary, tick_pt=typical(ticks), label_pt=typical(labels),
                 spine_pt=axis_width, width_mm=display_width*MM if native_width else None)
    evidence = {}
    for key, candidates in (("primary_font", [t for t in body if _family(t.font)==primary]),
                            ("tick_pt", ticks), ("label_pt", labels)):
        if candidates:
            t = min(candidates, key=lambda t: abs(t.size*scale-(style[key] if key != "primary_font" else 0)))
            evidence[key] = [t.box, t.value]
    if axes:
        p = min(axes, key=lambda p: abs(p.width*scale-axis_width))
        evidence["spine_pt"] = [p.box, p.label]
    evidence["width_mm"] = [box, "page width"]
    panel_count = max(len(panels), len(tags), 1)
    channels = dict(color=dict(bg_fill_ratio=features["bg_fill_ratio"], min_text_delta_l=contrast),
                    clarity=dict(min_dpi=min(dpis, default=None), edge_rms=features["edge_rms"]),
                    relative_size=dict(min_body_pt=min((t.size*scale for t in body), default=None),
                                       panel_font_pt=panel_sizes, exempt_scripts=len(scripts)),
                    transparency=dict(min_fill_alpha=min((p.alpha for p in paths if p.fill), default=None)),
                    stroke_width=dict(axis_pt=axis_width, median_data_pt=median([p.width*scale for p in paths if p.role=="data"])
                                      if any(p.role=="data" for p in paths) else None),
                    layout=dict(panel_count=panel_count, connector_length_per_pt2=density))
    return dict(page=number, bbox_pt=list(box), print_scale=scale, detected_regime=regime,
                regime_features=features, channels=channels, repair_actions=actions,
                style=style, style_evidence=evidence,
                **({"_evidence": _variant_evidence(paths, panels, box, tags, body, images)} if compare else {}))


def _finish(report, actions, strict):
    errors = sum(a["severity"] == "error" for a in actions)
    passed = not errors and not (strict and actions)
    return dict(**report, repair_actions=actions, errors=errors, warnings=len(actions)-errors,
                passed=passed, status="PASS" if passed else "FAIL")


def audit_figure(path, **options):
    """Audit every PDF page or a single PNG. All thresholds are measured at target print width."""
    return _audit_figure(path, _Options(**options))


def _audit_figure(path, cfg, compare=False):
    path = Path(path)
    if not path.is_file() or path.suffix.lower() not in (".pdf", ".png"):
        raise AuditInputError(f"expected an existing PDF or PNG: {path}")
    from PIL import Image

    pages = []
    try:
        if path.suffix.lower() == ".pdf":
            import pymupdf as fitz
            with fitz.open(path) as doc:
                if not doc.is_pdf or not len(doc) or doc.needs_pass:
                    raise AuditInputError(f"expected an unencrypted PDF with pages: {path}")
                for p in doc:
                    width = p.rect.width
                    if p.rotation:
                        p.set_rotation(0)  # Only this in-memory document; coordinates remain source-relative.
                    box = tuple(p.rect)
                    zoom = min(2.5, 1100/max(box))
                    pix = p.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csRGB, alpha=False)
                    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    paths, clips = _paths(p)
                    images = [i for i in p.get_image_info(hashes=True, xrefs=cfg.pure_vector)
                              if _area(_intersection(i["bbox"], box))]
                    metadata = {**doc.metadata, "XMP": doc.get_xml_metadata()} if p.number == 0 else None
                    pages.append(_page_report(cfg, p.number+1, box, width, image, page=p, images=images,
                                              paths=paths, clips=clips, texts=_text_runs(p, fitz), metadata=metadata,
                                              compare=compare))
        else:
            with Image.open(path) as src:
                if src.format != "PNG":
                    raise AuditInputError(f"expected PNG content: {path}")
                dpi = src.info.get("dpi")
                native = bool(dpi and min(dpi) > 0)
                w = src.width*72/dpi[0] if native else cfg.target_width_mm/MM
                h = src.height*72/dpi[1] if native else w*src.height/src.width
                rgba = src.convert("RGBA")
                image = Image.new("RGB", src.size, "white")
                image.paste(rgba, mask=rgba.getchannel("A"))
                box = (0., 0., w, h)
                img = dict(number=1, bbox=box, transform=(w, 0, 0, h, 0, 0), width=src.width, height=src.height,
                           digest=sha256(image.tobytes()).digest())
                image.thumbnail((1100, 1100))
                pages.append(_page_report(cfg, 1, box, w, image, images=[img], native_width=native, compare=compare))
    except (RuntimeError, OSError, ValueError, ZeroDivisionError, Image.DecompressionBombError) as exc:
        raise AuditInputError(f"cannot audit {path}: {exc}") from exc
    regimes = {p["detected_regime"] for p in pages}
    report = dict(path=str(path), pages=pages, detected_regime=next(iter(regimes)) if len(regimes)==1 else "composite",
                  regime_features=pages[0]["regime_features"] if len(pages)==1 else [p["regime_features"] for p in pages],
                  channels={k: pages[0]["channels"][k] if len(pages)==1 else [p["channels"][k] for p in pages]
                            for k in CHANNELS})
    return _finish(report, [a for p in pages for a in p["repair_actions"]], cfg.strict)


def _variants(reports):
    actions = []
    first = reports[0]
    for other in reports[1:]:
        if len(other["pages"]) != len(first["pages"]):
            actions.append(dict(path=other["path"], **_action("layout", "variant_page_count", 1, other["pages"][0]["bbox_pt"],
                                [first["path"], other["path"]], len(other["pages"]), len(first["pages"]),
                                "Export every variant with the same source pages.")))
        for a,b in zip(first["pages"], other["pages"]):
            count = a["channels"]["layout"]["panel_count"]
            actual = b["channels"]["layout"]["panel_count"]
            if actual != count:
                actions.append(dict(path=other["path"], **_action("layout", "variant_panel_count", b["page"],
                                    b["bbox_pt"], [first["path"], other["path"]], actual, count,
                                    "Build the same panel list before rendering variant layouts.")))
            for key in sorted(set(a["_evidence"]) | set(b["_evidence"])):
                old, new = a["_evidence"][key], b["_evidence"][key]
                for entries, baseline, source, counterpart, change in (
                    (new, old, other, first, "extra"), (old, new, first, other, "missing in counterpart")
                ):
                    remaining = Counter(identity for identity, _, _ in baseline)
                    for identity, box, label in entries:
                        if remaining[identity]:
                            remaining[identity] -= 1
                            continue
                        actions.append(dict(path=source["path"], **_action(
                            "layout", "variant_"+key, b["page"], box, [label, counterpart["path"]],
                            {"difference": change, "identity": identity}, "matching panel content",
                            "Render this panel in both variants from the same source data and artist specification.")))
    for r in reports:
        for p in r["pages"]:
            del p["_evidence"]
    return actions


def _series(reports, cfg):
    actions = []
    pages = [(r["path"], p) for r in reports for p in r["pages"]]
    for key, channel, limit, hint in (
        ("primary_font", "relative_size", None, "Set rcParams['font.family'] consistently across figures."),
        ("tick_pt", "relative_size", cfg.max_series_font_drift_pt, "Use matching ax.tick_params(labelsize=...) at print size."),
        ("label_pt", "relative_size", cfg.max_series_font_drift_pt, "Set rcParams['axes.labelsize'] in the shared stylesheet."),
        ("spine_pt", "stroke_width", cfg.max_series_stroke_drift_pt, "Set rcParams['axes.linewidth'] in the shared stylesheet."),
        ("width_mm", "layout", cfg.width_tol_mm, "Set the same fig.set_figwidth(...) and PDF export bounds."),
    ):
        values = [(p["style"][key], path, p) for path,p in pages if p["style"][key] is not None]
        if len(values) < 2:
            continue
        base, reference, refpage = values[0] if limit is None else min(values, key=lambda x: x[0])
        for value, path, p in values:
            if (value != base if limit is None else value-base > limit+1e-5):
                box, label = p["style_evidence"][key]
                action = _action(channel, "series_"+key, p["page"], box, [reference, path, label],
                                 value, {"reference": base, "reference_page": refpage["page"], "tolerance": limit}, hint)
                actions.append(dict(path=path, **action))
    for path,p in pages:
        if p["style"]["primary_font"] is None and p["regime_features"]["embedded_images"]:
            actions.append(dict(path=path, **_action("clarity", "series_style_unverifiable", p["page"], p["bbox_pt"],
                                [path], "raster-only style evidence", "extractable labels and strokes",
                                "Export a vector PDF with live text and spines for the series comparison.", "warning")))
    return actions


def audit_figure_set(paths, *, mode="figures", **options):
    """Audit independent figures, alternative designs, or a manuscript series."""
    cfg = _Options(**options)
    if mode not in {"variants", "series", "figures"}:
        raise AuditInputError("mode must be figures, variants or series")
    paths = list(map(Path, paths))
    if not paths or (mode != "figures" and len({p.resolve() for p in paths}) < 2):
        raise AuditInputError("supply at least one figure, or two distinct variants/series members")
    reports = [_audit_figure(p, cfg, compare=mode=="variants") for p in paths]
    actions = [dict(path=r["path"], **a) for r in reports for a in r["repair_actions"]]
    report = dict(mode=mode, figures=reports)
    if mode == "variants":
        actions.extend(_variants(reports))
        report["aesthetic_winner_selection"] = "DEFERRED_TO_HUMAN"
    elif mode == "series":
        actions.extend(_series(reports, cfg))
    return _finish(report, actions, cfg.strict)
