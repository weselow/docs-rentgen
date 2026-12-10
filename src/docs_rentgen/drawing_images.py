"""Pictures (PNG) of a drawing: one per sheet, one per title-block frame in the model, the
overview of the model and, for a big model, a grid of fragments. White background, ezdxf drawing
addon on matplotlib (backend Agg). The model is drawn once and its pictures are cut from that one
figure by the axes limits. A picture over its limits (objects, seconds, seconds for all pictures) is
not drawn: a row in review.md and a WARNING in stderr. Without matplotlib no pictures are made."""
from __future__ import annotations

import functools
import math
import re
import sys
import time
from pathlib import Path

from ezdxf import bbox, disassemble
from ezdxf.math import BoundingBox, Vec2

DPI = 150  # picture resolution
SIDE = 20  # inches of the longer side of a model picture: 3000 px at DPI
MAX_PIXELS = 8000  # longer side of a sheet picture at most: over it the dpi is lowered, the paper is not cut
MAX_OBJECTS = 30000  # objects in one picture before drawing; over it the picture is not drawn
MAX_DRAWN = 150000  # entities drawn for one picture, blocks and viewports opened; over it it is stopped
MAX_SECONDS = 60  # drawing time of one picture
TOTAL_SECONDS = 120  # time for all pictures of one drawing; after it the rest is not drawn
GRID_AFTER = 4000  # objects in the main part of the model over which fragments are drawn as well
CELL_OBJECTS = 2000  # objects per fragment, about
GRID_MAX = 4  # fragments per side at most
DEFAULT_LIMITS = (420, 297)  # the limits ezdxf puts in a layout that has none
PAD = 0.02  # margin of the overview, share of the main part's size
ROUNDING = 0.001  # boxes of the records are rounded to 3 decimals: an object this near the job's box still meets it
STAMP_MM = 186  # width of a form 3 title block, mm of paper: the scale of a block stamp with no captions
PAPER = {"1": (841, 594), "2": (594, 420), "3": (420, 297), "4": (297, 210),
         "0": (1189, 841)}  # sizes of А0..А4, mm: width, height (landscape)
FORMAT = re.compile(r"[аa]([0-4])(?!\d)(?:\s*[хx×]\s*(\d))?")  # А1, А3х3 (lower case)
SIZE = re.compile(r"\(\s*(\d+(?:[.,]\d+)?)\s*[хx×]\s*(\d+(?:[.,]\d+)?)\s*\)")  # (841х594)
CYRILLIC = "Ж"  # a letter the fallback font of the texts must have


class PictureTimeout(Exception):
    pass


class PictureTooBig(Exception):
    pass


def turned(size, landscape):
    """size with the longer side across (landscape) or up."""
    low, high = sorted(size)
    return (high, low) if landscape else (low, high)


def paper_of(text):
    """(width, height) in mm of a format such as «А1 (841х594)», «А3х3», «Формат А4 / Книжная»,
    «Формат А4 / А4х3 (297х630)»; None when not read. The size in brackets wins over the letter and
    says nothing of the orientation (ГОСТ 2.301): the longer side is the width; А0..А3 lie flat,
    А4 with no size and no word stands; «АnхK» is the short side K times and lies flat;
    «Книжная» and «Альбомная» say how it lies."""
    t = (text or "").lower()
    found, size = list(FORMAT.finditer(t)), SIZE.search(t)
    if not found and not size:
        return None
    fmt = next((m for m in found if m[2]), found[0] if found else None)
    k = int(fmt[2]) if fmt and fmt[2] else 0
    if size:
        dims = tuple(float(v.replace(",", ".")) for v in size.groups())
    elif k:
        dims = (PAPER[fmt[1]][1] * k, PAPER[fmt[1]][0])
    else:
        dims = PAPER[fmt[1]]
    word = True if "альбомн" in t else False if "книжн" in t else bool(k or size) or fmt[1] != "4"
    return turned(dims, word)


def frame_of(stamp):
    """Area of the model inside the frame of a model title block, [x0, y0, x1, y1]; None when the
    format is not read. The frame ends at the right bottom corner of the block's box (for form 3
    the one source, FORM3_BOX); the size: the format in mm of paper times the units per mm."""
    size = paper_of(stamp["fields"].get("формат"))
    box = stamp.get("box")
    if not size or not box:
        return None
    u = stamp.get("units_per_mm") or (box[2] - box[0]) / STAMP_MM
    return [box[2] - size[0] * u, box[1], box[2], box[1] + size[1] * u]


def meets(box, region):
    return bool(box) and box[0] <= region[2] and box[2] >= region[0] and box[1] <= region[3] and box[3] >= region[1]


def figsize(width, height):
    """Inches of a picture of the given proportions: the longer side is SIDE."""
    k = SIDE / max(width, height)
    return max(width * k, 1), max(height * k, 1)


def paper_size(plot):
    """(width, height) of the paper of a sheet in its paper units: the file keeps the size in mm."""
    per_mm = 1 / 25.4 if plot.get("plot_paper_units", 1) == 0 else 1  # paper units per mm
    return plot.get("paper_width", 0) * per_mm, plot.get("paper_height", 0) * per_mm


def off_paper(size, paper):
    """How far size is from the paper, either way round: the larger ratio of a side to the paper's
    side, as a log; inf when the paper has no size."""
    if min(paper) <= 0:
        return math.inf
    return min(max(abs(math.log(a / b)) for a, b in zip(size, side)) for side in (paper, paper[::-1]))


def plot_scale(plot, width, height):
    """Paper units per drawing unit of a sheet width x height drawing units: its plot scale, 1:100
    for a sheet drawn 100 units to a mm of paper; 1 when the scale is not sound or the limits by it
    are nearer the paper without it (ezdxf and some CAD keep the limits in paper units whatever the
    scale). Nearer, not equal: some sheets keep the limits of another sheet they were copied from."""
    paper, drawn = plot.get("scale_numerator", 1), plot.get("scale_denominator", 1)
    if paper <= 0 or drawn <= 0:
        return 1
    scale = paper / drawn
    paper = paper_size(plot)
    return scale if off_paper((width * scale, height * scale), paper) < off_paper((width, height), paper) else 1


def paper_limits(layout):
    """((x0, y0), (x1, y1)) of the paper in drawing units of the sheet and paper units per drawing
    unit: the limits of the layout by its plot scale; when the file has none (ezdxf would put its
    default 420 x 297) or they are empty, the paper size as in document.md, which the file keeps in
    mm whatever the units of the sheet, at 1:1."""
    plot = layout.dxf_layout.dxf
    (x0, y0), (x1, y1) = layout.get_paper_limits()
    unset = (x0, y0, x1, y1) == (0, 0, *DEFAULT_LIMITS) or not plot.hasattr("limmax")  # ezdxf writes the default back
    if not unset and x1 - x0 > 0 and y1 - y0 > 0:
        return ((x0, y0), (x1, y1)), plot_scale(plot, x1 - x0, y1 - y0)
    return ((0, 0), paper_size(plot)), 1


def sheet_view(layout):
    """Paper of a sheet: (limits [x0, y0, x1, y1] in drawing units, inches [w, h]); None when it has none."""
    ((x0, y0), (x1, y1)), scale = paper_limits(layout)
    k = 1 if layout.dxf_layout.dxf.get("plot_paper_units", 1) == 0 else 1 / 25.4  # inches per paper unit
    k *= scale  # inches per drawing unit: a sheet drawn at 1:100 is not 100 times the paper
    if x1 - x0 <= 0 or y1 - y0 <= 0:
        return None
    return [x0, y0, x1, y1], [(x1 - x0) * k, (y1 - y0) * k]


class Canvas:
    """A drawn figure; boxes: [(artist, box)] in data units, made when pictures are cut from it."""

    def __init__(self, fig, ax):
        self.fig, self.ax, self.boxes = fig, ax, None


def artist_box(a):
    """Bounding box [x0, y0, x1, y1] of an artist in data units; None when unknown (it is then always drawn).
    Lines and patches: by the vertices, the control points of curves too - a little wider than the exact
    extents of the curves, which is enough to cull and many times cheaper on a big model."""
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    try:
        if isinstance(a, Line2D):
            values = vertex_box(a.get_path())
        elif isinstance(a, Patch):
            values = vertex_box(a.get_path(), a.get_patch_transform())
        elif isinstance(a, Collection):
            box = a.get_datalim(a.axes.transData)
            values = [box.x0, box.y0, box.x1, box.y1]
        else:
            return None
    except Exception:  # an artist with no box is just always drawn
        return None
    return values if values and all(math.isfinite(v) for v in values) else None


def vertex_box(path, transform=None):
    """[x0, y0, x1, y1] of the vertices of a matplotlib path (the points of CLOSEPOLY are not points), None when it has none."""
    from matplotlib.path import Path as Curve
    v = path.vertices if path.codes is None else path.vertices[path.codes != Curve.CLOSEPOLY]
    if not len(v):
        return None
    v = v if transform is None else transform.transform(v)
    (x0, y0), (x1, y1) = v.min(axis=0), v.max(axis=0)
    return [float(x0), float(y0), float(x1), float(y1)]


def show_only(canvas, region, margin=0.02):
    """Hides what lies off the region (with a margin for the line width, share of its size): drawing the picture skips it."""
    if canvas.boxes is None:
        canvas.boxes = [(a, b) for a, b in ((a, artist_box(a)) for a in (*canvas.ax.lines, *canvas.ax.patches, *canvas.ax.collections)) if b]  # no spines, no axes frame
    mx, my = (region[2] - region[0]) * margin, (region[3] - region[1]) * margin
    wide = [region[0] - mx, region[1] - my, region[2] + mx, region[3] + my]
    for artist, box in canvas.boxes:
        artist.set_visible(meets(box, wide))


HEIGHT_RATIO = 3  # a multi-line attribute whose MTEXT is this many times higher or lower than the attribute: the MTEXT is wrong
BOX_FILL_MAX = 5  # box_fill_scale of an MTEXT mask at most: 1-5 by the DXF reference; dwg2dxf writes 2.6e9, a mask over the whole picture
MIN_LINE_PIXELS = 1.5  # a line is not thinner than this many pixels of the picture
VIEWPORT_OFF = 0x20000  # flag of a VIEWPORT switched off in CAD (VSF_VIEWPORT_OFF of the DXF reference)
MAIN_VIEWPORT = 1  # id of the viewport that shows the sheet itself, not the model
INLINE_CODE = re.compile(r"\\[HWTQSXNfF]")  # MTEXT codes that change the size of letters or lines: height, width, tracking, slant, stack, break, column, font
PARAGRAPH = re.compile(r"\\p([^;]*);")  # MTEXT paragraph code: \pxi-3,l3,t4; - its items after an optional x
SHIFTING = "ilt"  # items of a paragraph code that move the text off its box: first line indent, left indent, tabs
LETTER_WIDTH = 1.5  # width of a letter at most, share of the character height: a word wider than the MTEXT is drawn past it


def mtext_fixed(entity):
    """An ATTRIB/ATTDEF with an embedded MTEXT whose character height is not near the height of the
    attribute itself (dwg2dxf writes 68-120 for 2-4) or whose mask is over BOX_FILL_MAX: a copy with the
    MTEXT at the attribute's height and the mask at BOX_FILL_MAX; else entity."""
    height = entity.dxf.get("height", 0)
    mtext = entity.virtual_mtext_entity()
    ratio = mtext.dxf.char_height / height if height > 0 else 1
    sound = 1 / HEIGHT_RATIO < ratio < HEIGHT_RATIO
    masked = mask_fixed(mtext)
    if sound and masked is mtext:
        return entity
    mtext = masked
    if not sound:
        mtext.dxf.char_height = height
    clone = entity.copy()
    clone.set_mtext(mtext, graphic_properties=False)
    return clone


def fit_fixed(entity):
    """A TEXT/ATTRIB/ATTDEF fitted (halign 3, 5) to a second point that cannot be: (0, 0) or far off
    the length the text should have: a copy aligned left at the first point; else entity."""
    ax, ay = Vec2(entity.dxf.get("align_point", (0, 0)))
    x, y = Vec2(entity.dxf.get("insert", (0, 0)))
    length = 0.6 * entity.dxf.get("height", 1) * max(len(entity.dxf.get("text", "")), 1)
    dist = math.hypot(ax - x, ay - y)
    if (ax, ay) != (0, 0) and length / 5 < dist < length * 5:
        return entity
    clone = entity.copy()
    clone.dxf.halign, clone.dxf.valign = 0, 0
    clone.dxf.discard("align_point")
    return clone


def mask_fixed(entity):
    """An MTEXT with a background mask over BOX_FILL_MAX (or not a number): a copy with the mask at
    BOX_FILL_MAX; else entity."""
    if not entity.dxf.get("bg_fill", 0) or entity.dxf.get("box_fill_scale", 1.5) <= BOX_FILL_MAX:
        return entity
    clone = entity.copy()
    clone.dxf.box_fill_scale = BOX_FILL_MAX
    return clone


def tamed(entity):
    """What to draw instead of entity when dwg2dxf wrote a text so that ezdxf would draw huge letters or masks."""
    kind = entity.dxftype()
    if kind == "MTEXT":
        return mask_fixed(entity)
    if kind in ("ATTRIB", "ATTDEF") and entity.has_embedded_mtext_entity:
        return mtext_fixed(entity)
    if kind in ("TEXT", "ATTRIB", "ATTDEF") and entity.dxf.get("halign", 0) in (3, 5):
        return fit_fixed(entity)
    return entity


def fallback_has_cyrillic():
    """ezdxf has a fallback font, the one for texts whose own font is not found, and it has Cyrillic letters."""
    from ezdxf.fonts import fonts
    from ezdxf.fonts.font_manager import FontNotFoundError

    manager = fonts.font_manager
    name = manager.fallback_font_name()
    try:
        return manager.has_font(name) and ord(CYRILLIC) in (manager.get_ttf_font(name).getBestCmap() or {})
    except FontNotFoundError:  # the cache lists a font file that is gone
        return False


@functools.cache
def fonts_ready():
    """True: texts have a fallback font with Cyrillic. ezdxf keeps its font cache in XDG_CACHE_HOME (the models
    volume in the image): one written before fonts were installed lists none and is never rebuilt by ezdxf,
    so it is rebuilt here, once per process. Also the check of the image build (Dockerfile)."""
    from ezdxf.fonts import fonts

    if fallback_has_cyrillic():
        return True
    fonts.build_system_font_cache()
    if fallback_has_cyrillic():
        return True
    print("WARNING: no font with Cyrillic for drawing texts", file=sys.stderr)
    return False


def paper_view(views):
    """The viewport of the paper itself among the viewports of a sheet: the one with id MAIN_VIEWPORT,
    wherever it stands; when no viewport has an id (a sheet never opened in CAD may keep 0 in all) -
    the first one, as CAD writes it first; None when ids are there but MAIN_VIEWPORT is not."""
    paper = next((v for v in views if v.dxf.id == MAIN_VIEWPORT), None)
    if paper is None and all(v.dxf.id == 0 for v in views):
        return views[0]
    return paper


def opened(layout):
    """A sheet never opened in CAD keeps status 0 in all its viewports: ezdxf takes it for «off» and
    draws an empty sheet, CAD plots them. Such viewports are given a status: the paper itself (see
    paper_view; none - no viewport gets 1, so ezdxf drops none) 1, the others not switched off 2, 3...;
    returns [(viewport, old status)] to put back, [] when it is not a sheet or some viewport has a
    status above 0 already. Status -1 (DXF reference: on, but off the screen
    or over $MAXACTVP; CAD plots it) is on too and numbered like 0; on a sheet with a status above 0
    it is left to ezdxf, which drops it."""
    views = list(layout.viewports()) if layout.is_any_paperspace else []
    if not views or any(v.dxf.status > 0 for v in views):
        return []
    was = [(v, v.dxf.status) for v in views]
    paper = paper_view(views)
    if paper is not None:
        paper.dxf.status = 1
    for n, v in enumerate((v for v in views if v is not paper and not v.dxf.flags & VIEWPORT_OFF), 2):
        v.dxf.status = n
    return was


class Boxes(bbox.Cache):
    """Boxes of the model objects for the viewports of the sheets; filled: all of them are in."""
    filled = False


def unboxed(entity):
    """True when the fast box of ezdxf may be smaller than what is drawn: an MTEXT with codes of size (\\H8x;),
    a text tamed() replaces or with an embedded MTEXT."""
    kind = entity.dxftype()
    if kind == "MTEXT":
        return bool(INLINE_CODE.search(entity.text)) or shifted(entity.text) or overlong(entity)
    if kind in ("TEXT", "ATTRIB", "ATTDEF"):
        if kind != "TEXT" and entity.has_embedded_mtext_entity:
            return True
        return entity.dxf.get("halign", 0) in (3, 5) and fit_fixed(entity) is not entity  # what tamed() replaces
    return False


def shifted(text):
    """True when an MTEXT text has a paragraph code with an indent or tabs (alignment and spacing keep the box)."""
    return any(item[:1] in SHIFTING for code in PARAGRAPH.findall(text)
               for item in code.removeprefix("x").split(","))


def overlong(mtext):
    """True when a word of an MTEXT with a width may be wider than it: ezdxf draws it on one line past the width,
    its fast box ends at the width."""
    width = mtext.dxf.get("width", 0)
    words = mtext.plain_text(split=False).split()
    return width > 0 and bool(words) and max(map(len, words)) * mtext.dxf.char_height * LETTER_WIDTH > width


def box_of(entity, until):
    """The box of a model object counted by its parts (attributes and blocks opened, as ezdxf does), the time
    checked between them (PictureTimeout): one reference may hold a whole plan. Empty when a part is unboxed():
    ezdxf passes it through every viewport."""
    box = BoundingBox()
    for part in disassemble.recursive_decompose((entity,)):
        if time.monotonic() > until:
            raise PictureTimeout
        if unboxed(part):
            return BoundingBox()
        primitive = disassemble.make_primitive(part)
        if not primitive.is_empty:
            box.extend(primitive.bbox(fast=True))
    return box


def models_shown(layout, keep):
    """True when ezdxf will draw a viewport on the model on this sheet: statuses above 0 but the paper's 1
    (its rule; opened() has set them already), the viewport among the objects kept."""
    views = sorted((v for v in layout.viewports() if v.dxf.status > 0), key=lambda v: v.dxf.status)
    if views and views[0].dxf.status == 1:
        views = views[1:]
    return any(keep is None or v.dxf.handle in keep for v in views)


def model_boxes(doc, boxes, until):
    """Fills boxes with the model objects (box_of, the time checked): ezdxf would count them all at once, with
    no limit. Stopped by the time, the next sheet goes on from the object where it stopped."""
    for entity in doc.modelspace():
        if time.monotonic() > until:
            raise PictureTimeout
        if boxes.get(entity) is None:
            boxes.store(entity, box_of(entity, until))
    boxes.filled = True


def drawn(doc, layout, keep, until, dpi=DPI, fit=False, boxes=None):
    """Draws layout on a new figure and returns its Canvas. keep: handles of the top level
    objects to draw, None - all. IMAGE (raster links to other disks) is never drawn, on any level.
    dpi: of the picture to be saved; lines are drawn not thinner than MIN_LINE_PIXELS of it.
    fit: the axes limits follow what is drawn (a picture with no region); else saved() sets them.
    boxes: ezdxf bbox.Cache of the model, shared by the sheets of one drawing (None - a new one): with it
    a viewport passes only the model objects whose box meets its view, without it the whole model
    is drawn through each viewport only to be clipped (about 17 s a sheet of a big model)."""
    from ezdxf.addons.drawing import Frontend, RenderContext
    from ezdxf.addons.drawing.config import BackgroundPolicy, ColorPolicy, Configuration, ImagePolicy
    from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
    from ezdxf.fonts.font_manager import FontNotFoundError
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    class Limited(Frontend):
        """Every entity drawn, nested ones in blocks and viewports too, passes here: the limits hold."""
        count = 0
        unfonted = 0  # texts not drawn for want of any font

        def draw_entity(self, entity, properties):
            self.count += 1
            if self.count > MAX_DRAWN:
                raise PictureTooBig
            if time.monotonic() > until:
                raise PictureTimeout
            entity = tamed(entity)
            try:
                super().draw_entity(entity, properties)
            except FontNotFoundError:  # not even a fallback font: the picture goes on without this text
                self.pipeline.exit_entity(entity)  # what super() skipped: else the next exit of a block meets this one
                self.unfonted += 1
                if self.unfonted == 1:
                    print("WARNING: drawing texts not drawn: no font", file=sys.stderr)

    fonts_ready()
    fig = Figure(figsize=(SIDE, SIDE), dpi=DPI)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1))
    if not fit:  # the exact extents of every curve added to widen the limits: about half the drawing of a big model
        ax._update_patch_limits = lambda patch: None  # private API of matplotlib 3.11.2: look here first when it is updated
    config = Configuration(background_policy=BackgroundPolicy.WHITE, color_policy=ColorPolicy.COLOR,
                           image_policy=ImagePolicy.IGNORE, min_lineweight=MIN_LINE_PIXELS * 72 / dpi)  # points
    boxes = Boxes() if boxes is None else boxes
    was = opened(layout)
    try:
        if layout.is_any_paperspace and not boxes.filled and models_shown(layout, keep):
            model_boxes(doc, boxes, until)
        Limited(RenderContext(doc), MatplotlibBackend(ax, adjust_figure=False), config, boxes).draw_layout(
            layout, filter_func=None if keep is None else (lambda e: e.dxf.handle in keep))
    finally:  # the document is left as it was
        for view, status in was:
            view.dxf.status = status
    return Canvas(fig, ax)


def saved(canvas, path, region, inches, dpi=DPI, cull=False, keep=None):
    """Writes the drawn figure as it looks at region; cull: skip what lies off it (many pictures from one figure);
    keep: draw only what meets this box, the rest of region stays blank (the margin of the overview)."""
    canvas.fig.set_size_inches(*inches)
    if region:
        canvas.ax.set_aspect("equal", adjustable="box")  # the figure has the region's proportions
        canvas.ax.set_xlim(region[0], region[2])
        canvas.ax.set_ylim(region[1], region[3])
        if keep:
            show_only(canvas, [keep[0] - ROUNDING, keep[1] - ROUNDING, keep[2] + ROUNDING, keep[3] + ROUNDING], margin=0)
        elif cull:
            show_only(canvas, region)
    canvas.fig.savefig(path, dpi=dpi, facecolor="white")


def sheet_objects(sheet, records):
    """Objects a sheet draws: its own and the model's ones inside its viewports."""
    boxes = [v["model_box"] for v in sheet["viewports"] if v.get("model_box")]
    return len(sheet["records"]) + sum(any(meets(r["box"], b) for b in boxes) for r in records)


class Pictures:
    """What was drawn: sheets {name: file}, frames {index of the model stamp: file}, model [(label,
    file)]; files relative to the output folder. problems: (page, where, reason) of pictures not drawn."""

    def __init__(self, doc, out):
        self.doc, self.out = doc, Path(out)
        self.sheets, self.frames, self.model, self.problems = {}, {}, [], []
        self.deadline, self.until, self.cut = time.monotonic() + TOTAL_SECONDS, 0, False
        self.boxes = Boxes()  # boxes of the model objects for the viewports of all sheets

    def expired(self):
        """True when the time for all pictures is over; the first time it is a row in review.md."""
        if time.monotonic() < self.deadline:
            return False
        if not self.cut:
            self.cut = True
            self.fail("чертёж", "все картинки", f"общий предел {TOTAL_SECONDS} с на картинки чертежа: "
                      "остальные не нарисованы", "time limit of all pictures")
        return True

    def guarded(self, page, where, fn):
        """Result of fn(), or None when over a limit or broken (a problem row, WARNING)."""
        if self.expired():
            return None
        self.until = min(time.monotonic() + MAX_SECONDS, self.deadline)
        try:
            return fn()
        except PictureTimeout:
            return None if self.expired() else self.fail(
                page, where, f"картинка рисуется дольше {MAX_SECONDS} с", "time limit")
        except PictureTooBig:
            return self.fail(page, where, f"в картинке больше {MAX_DRAWN} нарисованных объектов "
                             "(с блоками)", "drawn objects limit")
        except Exception as exc:  # one broken picture must not cost the drawing: a row in review.md
            return self.fail(page, where, f"картинка не нарисована: {type(exc).__name__}: {exc}", "error")

    def fail(self, page, where, reason, kind):
        """A picture not made: a row in review.md; stderr has the kind only, no text of the drawing."""
        self.problems.append((page, where, reason))
        print(f"WARNING: drawing picture not made: {kind}", file=sys.stderr, flush=True)
        return None

    def path(self, name):
        path = self.out / "images" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def sheet(self, layout, number, sheet, records):
        """The picture of a whole sheet by its paper size; its relative path or None."""
        page, where, name = f"лист «{sheet['name']}»", "весь лист", f"sheet-{number}.png"
        n = sheet_objects(sheet, records)
        if n > MAX_OBJECTS:
            return self.fail(page, where, f"объектов в картинке: {n}, предел {MAX_OBJECTS}", "object limit")

        def make():
            view = sheet_view(layout)
            dpi = min(DPI, MAX_PIXELS / max(view[1])) if view else DPI
            canvas = drawn(self.doc, layout, None, self.until, dpi, fit=not view, boxes=self.boxes)
            saved(canvas, self.path(name), view and view[0], view[1] if view else (SIDE, SIDE), dpi)
            return f"images/{name}"
        return self.guarded(page, where, make)

    def model_parts(self, records, parts, whole=(), every_record=()):
        """parts: [(file, where, region, put[, keep])] of the model (keep: only the objects meeting it are drawn). One drawing of the model serves all of them;
        over the limit of objects each part is drawn by itself. put(path) gets each picture made.
        The parts in whole take their objects from every_record (the whole model), the others from records."""
        if not parts:
            return
        layout = self.doc.modelspace()
        pool = lambda p: every_record if any(p is w for w in whole) else records
        handles = [{r["handle"] for r in pool(p) if meets(r["box"], kept(p))} for p in parts]
        every = set().union(*handles)
        if len(every) <= MAX_OBJECTS:
            before = len(self.problems)
            if self.model_group(layout, every, parts) or len(parts) < 2 or self.expired():
                return
            del self.problems[before:]  # the whole model did not fit its limits: each part by itself, its own limit
        for keep, part in zip(handles, parts):
            self.model_group(layout, keep, [part])

    def model_group(self, layout, keep, group):
        """True when the figure of the group was drawn (or cannot be: too many objects)."""
        where = group[0][1] if len(group) == 1 else "модель"
        if len(keep) > MAX_OBJECTS:
            return self.fail("модель", where, f"объектов в картинке: {len(keep)}, предел {MAX_OBJECTS}", "object limit") or True
        canvas = self.guarded("модель", where, lambda: drawn(self.doc, layout, keep, self.until))
        for name, where, region, put, *keep in (group if canvas else ()):
            path = self.guarded("модель", where, lambda: self.cut_out(canvas, name, region, len(group) > 1, keep))
            if path:
                put(path)
        return bool(canvas)

    def cut_out(self, canvas, name, region, cull, keep=()):
        """One picture from the drawn model: the part at region; keep: [box] - only the objects meeting it."""
        saved(canvas, self.path(name), region, figsize(region[2] - region[0], region[3] - region[1]), cull=cull,
              keep=keep[0] if keep else None)
        return f"images/{name}"


def kept(part):
    """The box whose objects a part of the model draws: its keep, else its region."""
    return part[4] if len(part) > 4 else part[2]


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


def model_pictures(pics, records, main, box=None):
    """Parts of the overview and the fragments of the main part of the model (objects far off it are not drawn);
    box: the job's box - the margin of the overview draws only what meets it."""
    if not main:
        return []
    inside = [r for r in records if meets(r["box"], main)]
    parts = [("model.png", "обзор модели", padded(main), lambda p: pics.model.append(("Обзор модели", p)),
              *([box] if box else []))]  # objects off the box (title blocks of the next sheets) are not drawn in the margin
    for row, col, cell_box in grid(main, len(inside)):
        if any(meets(r["box"], cell_box) for r in inside):
            parts.append((f"model-{row}-{col}.png", f"фрагмент {row}-{col}", cell_box,
                          lambda p, row=row, col=col: pics.model.append((f"Фрагмент: строка {row}, столбец {col}", p))))
    return parts


def frame_pictures(pics, stamps):
    """Parts for the frame of each model title block, by its format; no format - a row, no picture."""
    parts = []
    for i, m in enumerate(stamps, 1):
        region = frame_of(m)
        where = f"штамп {i}" + (f", лист {m['fields']['лист']}" if m["fields"].get("лист") else "")
        if region:
            parts.append((f"frame-{i}.png", where, region, lambda p, i=i: pics.frames.__setitem__(i, p)))
        else:
            pics.fail("модель", where, f"формат не прочитан («{m['fields'].get('формат', '')}»): рамка без картинки",
                      "format not read")
    return parts


def make(doc, out, records, sheets, stamps, main, shown=None, box=None):
    """All pictures of a drawing. sheets: [(tab number, sheet)] to draw; main: box of the main part
    of the model (the job's box), None when it has no boxes. records: the whole model, for the sheets;
    shown: the records of the model pictures (the job's box), by default all; box: the job's box, None without it."""
    shown = records if shown is None else shown
    pics = Pictures(doc, out)
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("WARNING: matplotlib is not installed, no pictures of the drawing", file=sys.stderr, flush=True)
        return pics
    for number, s in sheets:
        path = pics.sheet(doc.layouts.get(s["name"]), number, s, records)
        if path:
            pics.sheets[s["name"]] = path
    frames = frame_pictures(pics, stamps)  # a frame of a title block is drawn whole, whatever the box of the job
    pics.model_parts(shown, frames + model_pictures(pics, shown, main, box), frames, records)
    return pics
