"""Pictures (PNG) of a drawing: one per sheet, one per title-block frame in the model, the
overview of the model and, for a big model, a grid of fragments. White background, ezdxf drawing
addon on matplotlib (backend Agg). A picture over its limits (objects, seconds) is not drawn: a
row in review.md and a WARNING in stderr. Without matplotlib no pictures are made."""
from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path

DPI = 150  # picture resolution
SIDE = 20  # inches of the longer side of a picture: 3000 px at DPI
MAX_OBJECTS = 30000  # objects in one picture; over it the picture is not drawn
MAX_SECONDS = 60  # drawing time of one picture
GRID_AFTER = 4000  # objects in the main part of the model over which fragments are drawn as well
CELL_OBJECTS = 2000  # objects per fragment, about
GRID_MAX = 4  # fragments per side at most
PAD = 0.02  # margin of the overview, share of the main part's size
STAMP_MM = 185  # width of a form 3 title block, mm of paper: the scale of a block stamp
CORNER = (49, -35)  # right bottom corner of the frame from the caption «Стадия», mm of paper
PAPER = {"0": (1189, 841), "1": (841, 594), "2": (594, 420), "3": (420, 297),
         "4": (297, 210)}  # sizes of А0..А4, mm: width, height (landscape)
FORMAT = re.compile(r"^\s*[АAаa]([0-4])(?:\s*[хxХX×]\s*(\d))?\s*"
                    r"(?:\(\s*(\d+(?:[.,]\d+)?)\s*[хxХX×]\s*(\d+(?:[.,]\d+)?)\s*\))?\s*$")  # А1 (841х594), А3х3, А4


class PictureTimeout(Exception):
    pass


def paper_of(text):
    """(width, height) in mm of a format such as «А1 (841х594)», «А3х3», «А4»; None when not read.
    The size in brackets wins; А0..А3 lie flat, А4 stands; «АnхK» is the long side K times."""
    m = FORMAT.match(text or "")
    if not m:
        return None
    if m[3]:
        return float(m[3].replace(",", ".")), float(m[4].replace(",", "."))
    w, h = PAPER[m[1]]
    if m[2]:
        return w * int(m[2]), h
    return (h, w) if m[1] == "4" else (w, h)


def frame_of(stamp):
    """Area of the model inside the frame of a model title block, [x0, y0, x1, y1]; None when the
    format is not read. The corner: the caption «Стадия» + CORNER mm of paper (form 3), else the
    right bottom corner of the block; the size: the format in mm of paper times the units per mm."""
    size = paper_of(stamp["fields"].get("формат"))
    box = stamp.get("box")
    if not size or not box:
        return None
    u = stamp.get("unit")
    corner = ((stamp["at"][0] + CORNER[0] * u, stamp["at"][1] + CORNER[1] * u) if u
              else (box[2], box[1]))
    u = u or (box[2] - box[0]) / STAMP_MM
    return [corner[0] - size[0] * u, corner[1], corner[0], corner[1] + size[1] * u]


def meets(box, region):
    return bool(box) and box[0] <= region[2] and box[2] >= region[0] and box[1] <= region[3] and box[3] >= region[1]


def figsize(width, height):
    """Inches of a picture of the given proportions: the longer side is SIDE."""
    k = SIDE / max(width, height)
    return max(width * k, 1), max(height * k, 1)


def render(doc, layout, path, region, keep):
    """Draws layout to path. region: [x0, y0, x1, y1] to show, None - as the layout is (a sheet).
    keep: handles to draw, None - all. IMAGE (raster links to other disks) is never drawn."""
    from ezdxf.addons.drawing import Frontend, RenderContext
    from ezdxf.addons.drawing.config import BackgroundPolicy, ColorPolicy, Configuration
    from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    start = time.monotonic()

    def want(e):
        if time.monotonic() - start > MAX_SECONDS:
            raise PictureTimeout
        return e.dxftype() != "IMAGE" and (keep is None or e.dxf.handle in keep)

    size = (region[2] - region[0], region[3] - region[1]) if region else (
        layout.dxf_layout.dxf.paper_width, layout.dxf_layout.dxf.paper_height)
    fig = Figure(figsize=figsize(*size), dpi=DPI)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1))
    config = Configuration(background_policy=BackgroundPolicy.WHITE, color_policy=ColorPolicy.COLOR)
    Frontend(RenderContext(doc), MatplotlibBackend(ax), config).draw_layout(
        layout, finalize=region is None, filter_func=want)
    if region:
        ax.set_aspect("equal", adjustable="box")  # the figure has the region's proportions
        ax.set_xlim(region[0], region[2])
        ax.set_ylim(region[1], region[3])
    fig.savefig(path, dpi=DPI, facecolor="white")


class Pictures:
    """What was drawn: sheets {name: file}, frames {index of the model stamp: file}, model [(label,
    file)]; files relative to the output folder. problems: (page, where, reason) of pictures not drawn."""

    def __init__(self, doc, out):
        self.doc, self.out = doc, Path(out)
        self.sheets, self.frames, self.model, self.problems = {}, {}, [], []

    def draw(self, layout, name, page, where, region=None, records=()):
        """One picture; its relative path, or None when over a limit or broken (a problem row, WARNING)."""
        keep = None if region is None else {r["handle"] for r in records if meets(r["box"], region)}
        n = len(records) if region is None else len(keep)
        if n > MAX_OBJECTS:
            return self.fail(page, where, f"объектов в картинке: {n}, предел {MAX_OBJECTS}")
        path = self.out / "images" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            render(self.doc, layout, path, region, keep)
        except PictureTimeout:
            return self.fail(page, where, f"картинка рисуется дольше {MAX_SECONDS} с")
        except Exception as exc:  # one broken picture must not cost the drawing: a row in review.md
            return self.fail(page, where, f"картинка не нарисована: {type(exc).__name__}: {exc}")
        return f"images/{name}"

    def fail(self, page, where, reason):
        self.problems.append((page, where, reason))
        print(f"WARNING: {page} {where}: {reason}", file=sys.stderr, flush=True)
        return None


def padded(main):
    """The main part of the model with a margin: the region of the overview."""
    pad_x, pad_y = max((main[2] - main[0]) * PAD, 1.0), max((main[3] - main[1]) * PAD, 1.0)  # a flat model too
    return [main[0] - pad_x, main[1] - pad_y, main[2] + pad_x, main[3] + pad_y]


def grid(main, count):
    """Fragments of the main part: n x n cells, n by the count of objects (CELL_OBJECTS each, at most
    GRID_MAX per side); [] when the model is small (the overview alone)."""
    if count <= GRID_AFTER:
        return []
    n = min(GRID_MAX, math.ceil(math.sqrt(count / CELL_OBJECTS)))
    dx, dy = (main[2] - main[0]) / n, (main[3] - main[1]) / n
    return [(r + 1, c + 1, [main[0] + c * dx, main[1] + r * dy, main[0] + (c + 1) * dx, main[1] + (r + 1) * dy])
            for r in range(n) for c in range(n)]


def draw_model(pics, doc, records, main):
    """Overview and fragments of the main part of the model (objects far off it are not drawn)."""
    inside = [r for r in records if meets(r["box"], main)]
    layout = doc.modelspace()
    overview = pics.draw(layout, "model.png", "модель", "обзор модели", padded(main), inside)
    if overview:
        pics.model.append(("Обзор модели", overview))
    for row, col, cell_box in grid(main, len(inside)):
        if not any(meets(r["box"], cell_box) for r in inside):
            continue
        name = f"model-{row}-{col}.png"
        path = pics.draw(layout, name, "модель", f"фрагмент {row}-{col}", cell_box, inside)
        if path:
            pics.model.append((f"Фрагмент: строка {row}, столбец {col}", path))


def draw_sheets(pics, doc, sheets):
    """A picture of each sheet with something on it; a sheet that shows many model title blocks
    is a blank (its frames are the pictures) and is not drawn."""
    for i, s in enumerate(sheets, 1):
        if s["many"] or all(r["type"] == "VIEWPORT" and r.get("id") == 1 for r in s["records"]):
            continue
        path = pics.draw(doc.layouts.get(s["name"]), f"sheet-{i}.png", f"лист «{s['name']}»", "весь лист")
        if path:
            pics.sheets[s["name"]] = path


def draw_frames(pics, doc, records, stamps):
    """A picture of the frame of each model title block, by its format."""
    for i, m in enumerate(stamps, 1):
        region = frame_of(m)
        where = f"штамп {i}" + (f", лист {m['fields']['лист']}" if m["fields"].get("лист") else "")
        if not region:
            pics.fail("модель", where, f"формат не прочитан («{m['fields'].get('формат', '')}»): рамка без картинки")
            continue
        path = pics.draw(doc.modelspace(), f"frame-{i}.png", "модель", where, region, records)
        if path:
            pics.frames[i] = path


def make(doc, out, records, sheets, stamps, main):
    """All pictures of a drawing. main: box of the main part of the model, None when it has no boxes."""
    pics = Pictures(doc, out)
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("WARNING: matplotlib is not installed, no pictures of the drawing", file=sys.stderr, flush=True)
        return pics
    draw_sheets(pics, doc, sheets)
    draw_frames(pics, doc, records, stamps)
    if main:
        draw_model(pics, doc, records, main)
    return pics
