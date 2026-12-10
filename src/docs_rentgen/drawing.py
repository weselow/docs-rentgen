"""DXF drawing -> inventory of its sheets and model space: document.md, blocks.jsonl, review.md,
report.json.

Each sheet (paper layout) gets its section: paper, viewports (where on the sheet, what part of the
model, scale), the title block and what lies on the sheet. The title block is read from a block
with attributes, else from the captions of its columns (ГОСТ Р 21.101, form 3) on the sheet, else
from a title block drawn in the model and seen through a viewport of the sheet. Pictures (PNG, images/) are
made by drawing_images: of the sheets, of the frames of the model's title blocks and of the model. The file is read as it is: units are not converted ($INSUNITS is written as it stands, next to
the extents, since files say millimetres while holding metre coordinates), text is plain
(no MTEXT codes), every point is in WCS. What ezdxf repaired or refused, garbled text, raster
links, proxy objects, external references and objects far off the bulk of the model go to
review.md. Sources are read only.
"""
from __future__ import annotations

import collections
import io
import json
import math
import re
from pathlib import Path

import ezdxf  # registers the "dxfreplace" codec error handler used by reencode
from ezdxf import bbox, recover
from ezdxf.lldxf import const

from . import drawing_images
from .core import VERSION, cell, review_md, rows_ru
from .ocr import sha256

SPACE = "Model"  # the "space" of model records in blocks.jsonl
MODEL_MARK = "модель"  # the mark of the model in document.md (<!-- модель -->) and the "page" of its doubts
SHEET_MARK = "лист «{}»"  # the mark of a sheet (<!-- лист «1» -->) and the "page" of its doubts: never «лист 1» of MCP pages
OUTSIDE_ROWS = 20  # far objects in review.md: one row per layer, layers past this folded into the last row
STAMP_TAGS = (("шифр", "шифр"), ("названи", "название"), ("наименован", "объект"), ("раздел", "раздел"),
              ("стади", "стадия"), ("формат", "формат"), ("листов", "листов"),
              ("лист", "лист"))  # part of an attribute tag -> field; «листов» before «лист»
FIELDS_RU = {"шифр": "Шифр", "объект": "Наименование объекта", "раздел": "Раздел", "название": "Название листа",
             "стадия": "Стадия", "лист": "Лист", "листов": "Листов",
             "формат": "Формат"}  # fields of a title block, in table order
FORM3 = {"шифр": (-15, 24, 20), "объект": (-12, 11, 3), "раздел": (-37, -3.6, 3), "название": (-37, -18.6, 3),
         "стадия": (4.7, -4.4, 3), "лист": (19, -4.4, 3), "листов": (33.5, -4.4, 3),
         "формат": (18, -30, 3)}  # form 3: value's insertion point from the caption «Стадия», mm (dx, dy, ±x)
FORM3_DY = 2  # ± mm of paper around a value's row
FORM3_ROW = {"листов": 32.5, "лист": 16.6}  # captions on the row of «Стадия»: mm to the right of it
FORM3_REACH = 40  # mm of paper right of «Стадия» where the captions of its own row end
GRAPH = re.compile(r"графа_(\d+)ф(\d+)", re.I)  # СПДС attribute tag ГРАФА_<graph>Ф<form>
FORM3_GRAPHS = {1: "шифр", 2: "объект", 3: "раздел", 4: "название", 6: "стадия", 7: "лист",
                8: "листов"}  # graphs of form 3 (ГОСТ Р 21.101) -> field; 9 (organisation) is no field
FORM3_BOX = (-137, -36, 49, 28)  # the title block around «Стадия», mm: left, bottom, right, top
FORMAT_WORD = re.compile(r"^\s*формат\s*:?\s*", re.I)  # «Формат А1» -> «А1»
LABELS = {"изм", "колуч", "лист", "№док", "подп", "дата", "стадия", "листов", "разраб", "пров",
          "гип", "нконтр", "утв", "формат"}  # column captions of a title block: never a value
XDATA = range(1000, 1072)  # group codes of XDATA: LibreDWG dwg2dxf writes it so ezdxf 1.4 fails
BLOCK_DEPTH = 8  # nested blocks deeper than this are not opened for their texts
OUTSIDE = 10  # an object whose center is this many quartile spans off the bulk is a doubt
FIX_EXAMPLES = 2  # messages shown for one kind of ezdxf repair; the rest only counted
LINES_MAX = 2000  # lines and polylines listed in document.md; the rest only in blocks.jsonl
LEVEL = re.compile(r"(?:отм\.?\s*)?[+\-±]?\d{1,4}[,.]\d{1,3}|[+\-±]\d{1,4}", re.I)  # 163,51 / +3,5 / -1,7
DIAMETER = re.compile(r"(?<![A-Za-zА-Яа-яЁё])(?:Ду|ДУ|ду|DN|Dn|d|D|ф|Ф|Ø|ø|⌀)\s?\d{2,4}")  # d325, Ду300, ф63
UTF8_AS_1251 = re.compile("(?:[РС][Ё-Џё-џҐґ -¿"
                          "–-›№€™]){2}")  # «РџСЂ»: UTF-8 read as CP1251
LATIN1 = re.compile("[À-ÿ]{3}")  # «Ïðîåêò»: CP1251 read as CP1252
CYRILLIC = re.compile("[А-яЁё]")
UNITS_RU = {0: "без единиц", 1: "дюймы", 2: "футы", 4: "мм", 5: "см", 6: "м", 7: "км"}
DIM_RU = {0: "линейный", 1: "параллельный", 2: "угловой", 3: "диаметр", 4: "радиус",
          5: "угловой по 3 точкам", 6: "ординатный"}
CUT_ESCAPE = re.compile(r"\\U\+(?![0-9A-Fa-f]{4})")  # a \U+ code with no 4 hex digits: cut by LibreDWG
READ_ERRORS = (ezdxf.DXFError, ValueError, ArithmeticError, AttributeError, TypeError)


def unfinished_tail(value):
    """How many bytes at the end of value start a UTF-8 character that is not finished."""
    for k in range(1, min(4, len(value)) + 1):
        b = value[-k]
        if b < 0x80:
            return 0
        if b >= 0xC0:  # the lead byte: how long the character is by its first bits
            return k if k < (2 if b < 0xE0 else 3 if b < 0xF0 else 4) else 0
    return 0


def join_split_utf8(data):
    """LibreDWG writes a long MTEXT in chunks (group 3 ..., then group 1) cut every 250 bytes,
    which splits a two-byte letter (the chunk ends with its lead byte, the next one starts with
    the continuation byte). The unfinished bytes move to the start of the next chunk, where they
    join; the text of the MTEXT stays the same. A cut \\U+XXXX code ezdxf joins itself."""
    lines = data.split(b"\n")  # pairs of lines: group code, value
    for i in range(0, len(lines) - 3, 2):
        if lines[i].strip() != b"3" or lines[i + 2].strip() not in (b"3", b"1"):
            continue
        value, cr = lines[i + 1], b""
        if value.endswith(b"\r"):
            value, cr = value[:-1], b"\r"
        cut = unfinished_tail(value)
        if cut:
            lines[i + 1], lines[i + 3] = value[:-cut] + cr, value[-cut:] + lines[i + 3]
    return b"\n".join(lines)


def fix_pairs(data):
    """(data, count): dwg2dxf 0.14 writes memory garbage after ^J inside a text, and a line break in
    it puts a stray line after the value, which shifts every code/value pair after it. A line where
    a group code must be and no integer is: an empty one (or a lone \r) is dropped, any other is
    the rest of the value before it and joins it. count: such lines."""
    lines, out, count = data.split(b"\n"), [], 0
    end = [lines.pop()] if lines and not lines[-1].strip() else []  # what follows the last \n
    i = 0
    while i < len(lines):
        code = lines[i].strip()
        if code.lstrip(b"-").isdigit() or not out:
            out += lines[i:i + 2]
            i += 2
            continue
        count += 1
        piece = lines[i].removesuffix(b"\r")
        if piece:
            value, cr = (out[-1][:-1], b"\r") if out[-1].endswith(b"\r") else (out[-1], b"")
            out[-1] = value + piece + cr
        i += 1
    return b"\n".join(out + end), count


def header_known(data):
    """True when the header holds both $ACADVER and $DWGCODEPAGE: only then the encoding is known."""
    seen, tag = set(), None
    for code, value in recover.bytes_loader(io.BytesIO(data)):
        if code == 9:
            tag = value if value in (b"$ACADVER", b"$DWGCODEPAGE") else None
        elif tag and code in (1, 3):
            seen.add(tag)
            tag = None
    return len(seen) == 2


def decode(data):
    """(text, encoding, replaced, guessed): by $ACADVER, as ezdxf reads the file. R2007 and newer:
    UTF-8 (also after join_split_utf8); older: the $DWGCODEPAGE one. When the header lacks
    either variable the encoding is guessed: strict UTF-8, joined UTF-8, then CP1251 (guessed is
    True). Bytes that do not read become U+FFFD, replaced is their count."""
    if data.startswith(b"AutoCAD Binary DXF"):
        raise ValueError("binary DXF is not supported: save it as ASCII DXF")
    known = header_known(data)
    encoding = recover.detect_encoding(recover.bytes_loader(io.BytesIO(data)))
    if known and encoding.replace("-", "").lower() != "utf8":
        text = data.decode(encoding, errors="replace")
        return text, encoding, text.count("\ufffd"), False
    joined = join_split_utf8(data)
    for source in (data, joined):
        try:
            return source.decode("utf-8-sig"), "utf-8", 0, not known
        except UnicodeDecodeError:
            continue
    if not known:
        text = data.decode("cp1251", errors="replace")
        return text, "cp1251", text.count("\ufffd"), True
    text = joined.decode("utf-8-sig", errors="replace")
    return text, "utf-8", text.count("\ufffd"), False


def strip_xdata(text):
    """(text, pairs dropped): the code/value pairs with XDATA codes 1000-1071 removed.
    Values are kept as they are: separators like \x0c or U+2028 inside a text stay in it."""
    lines, keep, dropped = text.split("\n"), [], 0  # DXF ends lines with \n only, not U+2028 etc.
    if not lines[-1]:
        lines.pop()
    lines = [line.removesuffix("\r") for line in lines]
    for i in range(0, len(lines), 2):
        code = lines[i].strip()
        if code.isdigit() and int(code) in XDATA:
            dropped += 1
            continue
        keep += lines[i:i + 2]
    return "\n".join(keep) + "\n", dropped


def reencode(text):
    """Bytes in the encoding ezdxf will read them with: UTF-8 for R2007 and newer, else
    $DWGCODEPAGE; characters that code page lacks become \\U+XXXX, which ezdxf decodes."""
    data = text.encode("utf-8")
    target = recover.detect_encoding(recover.bytes_loader(io.BytesIO(data)))
    if target.replace("-", "").lower() == "utf8":
        return data
    return text.encode(target, errors="dxfreplace")


def fix_cut_escapes(text, utf8):
    """(text, count): LibreDWG cuts a string inside \\U+XXXX, and ezdxf fails on it. Such a
    \\U+ with no 4 hex digits after it becomes U+FFFD (R2007+) or "?" (a code page cannot hold it)."""
    lines, mark, count = text.split("\n"), "\ufffd" if utf8 else "?", 0
    for i in range(0, len(lines) - 1, 2):
        if lines[i].strip() != "3":  # code 3 is a chunk of MTEXT: ezdxf joins it with the next one
            lines[i + 1], n = CUT_ESCAPE.subn(mark, lines[i + 1])
            count += n
    return "\n".join(lines), count


def load(path):
    """(doc, auditor, notes) of a DXF file; notes: encoding, XDATA pairs dropped, cut codes, stray lines."""
    data, strays = fix_pairs(Path(path).read_bytes())
    text, encoding, replaced, guessed = decode(data)
    text, dropped = strip_xdata(text)
    text, cut = fix_cut_escapes(text, encoding.replace("-", "").lower() == "utf8")
    doc, auditor = recover.read(io.BytesIO(reencode(text)))
    return doc, auditor, {"encoding": encoding, "xdata_dropped": dropped, "replaced": replaced,
                          "cut": cut, "guessed": guessed, "strays": strays}


def pt(v):
    return [round(v[0], 3), round(v[1], 3)]


def text_record(e):
    """TEXT, ATTRIB, ATTDEF, MTEXT: text without codes and its point in WCS. TEXT and
    attributes keep the point in OCS (extrusion 0,0,-1 flips X); MTEXT keeps it in WCS."""
    mtext = e.dxftype() == "MTEXT"
    where = e.dxf.insert if mtext else e.ocs().to_wcs(e.dxf.insert)
    height = e.dxf.get("char_height" if mtext else "height", 0)
    return {"text": e.plain_text().strip(), "xy": pt(where), "height": round(height, 3)}


def inner_texts(e, path, depth=0):
    """Texts and attributes inside a block reference, nested blocks included."""
    found = [{"block": path, "tag": a.dxf.tag, "layer": a.dxf.layer, **text_record(a)}
             for a in e.attribs]
    if depth >= BLOCK_DEPTH:
        return found
    for v in e.virtual_entities():
        kind = v.dxftype()
        if kind in ("TEXT", "MTEXT"):
            found.append({"block": path, "layer": v.dxf.layer, **text_record(v)})
        elif kind == "INSERT":
            found += inner_texts(v, f"{path} / {v.dxf.name}", depth + 1)
    return found


def insert_record(e):
    """A block reference: name, point, rotation, scale; attributes and texts inside."""
    texts = inner_texts(e, e.dxf.name)
    return {"name": e.dxf.name, "xy": pt(e.ocs().to_wcs(e.dxf.insert)),
            "rotation": round(e.dxf.rotation, 3),
            "scale": [round(e.dxf.xscale, 4), round(e.dxf.yscale, 4)],
            "attribs": {a.dxf.tag: a.plain_text().strip() for a in e.attribs},
            "texts": texts}


def arc(a, b, bulge):
    """(length, signed area between the chord and the arc) of a polyline segment."""
    chord = math.dist(a, b)
    if not bulge or not chord:
        return chord, 0.0
    theta = 4 * math.atan(bulge)
    r = chord / (2 * math.sin(abs(theta) / 2))
    return abs(theta) * r, r * r / 2 * (theta - math.sin(theta))


def measure(points, closed):
    """points: [(x, y, bulge)] in the plane of a polyline -> (length, area or None).
    Coordinates are shifted to the first vertex: they can be millions (MSK)."""
    x0, y0 = points[0][0], points[0][1]
    flat = [(x - x0, y - y0, b) for x, y, b in points]
    length = area = 0.0
    for (x1, y1, b), (x2, y2, _) in zip(flat, flat[1:] + (flat[:1] if closed else [])):
        seg, extra = arc((x1, y1), (x2, y2), b)
        length += seg
        area += (x1 * y2 - x2 * y1) / 2 + extra
    region = closed and (len(points) > 2 or any(b for _, _, b in points))  # 2 bulges: a circle
    return length, (abs(area) if region else None)


def plane_points(e):
    """(vertices in WCS, [(x, y, bulge)] in the plane or None, closed); None for meshes."""
    kind = e.dxftype()
    if kind == "LINE":
        return [e.dxf.start, e.dxf.end], None, False
    if kind == "LWPOLYLINE":
        return list(e.vertices_in_wcs()), [tuple(p) for p in e.get_points("xyb")], e.closed
    if e.is_2d_polyline:
        plane = [(v.dxf.location.x, v.dxf.location.y, v.dxf.bulge) for v in e.vertices]
        return list(e.points_in_wcs()), plane, e.is_closed
    if e.is_3d_polyline:
        return list(e.points()), None, e.is_closed
    return None


def line_record(e):
    """LINE, LWPOLYLINE, POLYLINE: vertices, length, closed, area (with arcs of bulges)."""
    got = plane_points(e)
    if got is None:
        return {"unread": "сеть POLYLINE (polyface, mesh) не разбирается"}
    wcs, plane, closed = got
    if not wcs:
        return {"vertices": [], "length": 0, "closed": closed, "area": None}
    if plane is None:  # LINE and 3D polylines: straight segments in space
        ring = wcs + (wcs[:1] if closed else [])
        length, area = sum(math.dist(a, b) for a, b in zip(ring, ring[1:])), None
    else:
        length, area = measure(plane, closed)
    return {"vertices": [pt(v) for v in wcs], "length": round(length, 3), "closed": closed,
            "area": None if area is None else round(area, 3)}


def dim_record(e):
    """DIMENSION: type, measured value, the text over it ("" — the measured value), points."""
    value = e.get_measurement()
    points = [pt(e.dxf.get(k)) for k in ("defpoint", "defpoint2", "defpoint3", "defpoint4")
              if e.dxf.hasattr(k)]
    return {"dimtype": DIM_RU.get(e.dimtype & 7, str(e.dimtype)),
            "measurement": round(value, 4) if isinstance(value, (int, float)) else pt(value),
            "text": e.dxf.get("text", "").replace("<>", "").strip(), "points": points}


def image_record(e):
    """IMAGE: the raster lives in another file; its path, listed as not read."""
    d = e.image_def
    where = d.dxf.filename if d is not None else ""
    return {"file": where, "unread": f"растр по ссылке, в DXF его нет: {where or 'путь не указан'}"}


def viewport_record(e):
    """VIEWPORT: its center and size on the sheet, the model view it shows, the scale (model units
    per sheet unit) and the box of the model it shows (no twist: plan views)."""
    w, h, vh = e.dxf.width, e.dxf.height, e.dxf.view_height
    view = e.dxf.view_center_point + e.dxf.view_target_point
    cx, cy = view.x, view.y
    hw = vh * w / h / 2 if h else 0
    return {"id": e.dxf.id, "center": pt(e.dxf.center), "size": [round(w, 3), round(h, 3)],
            "view_center": [round(cx, 3), round(cy, 3)], "view_height": round(vh, 3),
            "scale": round(vh / h, 4) if h else None,
            "model_box": [round(v, 3) for v in (cx - hw, cy - vh / 2, cx + hw, cy + vh / 2)] if h and vh else None}


READERS = {"TEXT": text_record, "VIEWPORT": viewport_record, "MTEXT": text_record, "ATTDEF": text_record,
           "INSERT": insert_record, "LINE": line_record, "LWPOLYLINE": line_record,
           "POLYLINE": line_record, "DIMENSION": dim_record, "IMAGE": image_record,
           "ACAD_PROXY_ENTITY": lambda e: {"unread": "прокси-объект: данных программы-автора нет"}}


def describe(e, space):
    """One record of blocks.jsonl for an object of the model or of a sheet."""
    rec = {"space": space, "handle": e.dxf.handle, "type": e.dxftype(), "layer": e.dxf.layer}
    reader = READERS.get(rec["type"])
    try:
        rec.update(reader(e) if reader else {})
    except READ_ERRORS as err:  # one broken object must not cost the whole drawing: review.md
        rec["unread"] = f"объект не прочитан: {type(err).__name__}: {err}"
    return rec


def place(layout, space):
    """Records of a layout, each with the box of its object ([] when it has none)."""
    cache, records = bbox.Cache(), []
    for e in layout:
        rec = describe(e, space)
        try:
            box = bbox.extents([e], fast=True, cache=cache)
        except READ_ERRORS:  # no box: the object still is in the inventory, only not in extents
            box = None
        rec["box"] = pt(box.extmin) + pt(box.extmax) if box is not None and box.has_data else []
        records.append(rec)
    return records


def quartiles(values):
    values = sorted(values)
    return values[len(values) // 4], values[3 * len(values) // 4]


def outside(records):
    """Records whose center is more than OUTSIDE quartile spans away from the bulk."""
    boxed = [r for r in records if r["box"]]
    if len(boxed) < 4:
        return []
    far = set()
    for axis in (0, 1):
        centers = [(r["box"][axis] + r["box"][axis + 2]) / 2 for r in boxed]
        lo, hi = quartiles(centers)
        span = max(hi - lo, 1.0)
        far |= {i for i, c in enumerate(centers) if c < lo - OUTSIDE * span or c > hi + OUTSIDE * span}
    return [boxed[i] for i in sorted(far)]


def extents(records):
    """[xmin, ymin, xmax, ymax] of the records' boxes, or None."""
    boxes = [r["box"] for r in records if r["box"]]
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def texts(records):
    """Every text of a space: its own, attributes and texts inside block references, each with
    its insertion point in WCS and the handle of the record it comes from (owner)."""
    found = []
    for r in records:
        if "text" in r and r["type"] != "DIMENSION":
            found.append({"block": "", "layer": r["layer"], "text": r["text"], "xy": r["xy"],
                          "height": r["height"], "owner": r["handle"]})
        found += [{**t, "owner": r["handle"]} for t in r.get("texts", [])]
    return found


def center(box):
    return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]


def within(p, box):
    return box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]


def label(text):
    """A text as a column caption: lower case, no spaces or dots («Кол. уч.» -> «колуч»)."""
    return re.sub(r"[\s.]", "", text.lower())


def field_of(tag):
    """The field of an attribute tag: ГРАФА_<n>Ф3 by its graph number (other forms: none), else by
    a part of the tag."""
    graph = GRAPH.fullmatch(tag.strip())
    if graph:
        return FORM3_GRAPHS.get(int(graph[1])) if graph[2] == "3" else None
    low = tag.lower()
    return next((field for part, field in STAMP_TAGS if part in low), None)


def block_stamps(records):
    """Title blocks drawn as blocks with attributes: references with two known fields or more."""
    found = []
    for r in records:
        fields = collections.defaultdict(list)
        for tag, value in r.get("attribs", {}).items():
            if field_of(tag) and value:
                fields[field_of(tag)].append(value)
        if len(fields) >= 2:
            found.append({"source": f"блок {r['name']} с атрибутами", "box": r["box"] or None,
                          "at": center(r["box"]) if r["box"] else r["xy"], "handle": r["handle"],
                          "fields": {k: " / ".join(fields[k]) for k in FIELDS_RU if k in fields}})
    return found


def unit_of(head, found):
    """Drawing units per paper millimetre by the captions «Лист» and «Листов» right of «Стадия» on
    its very row (|dy| under 1 mm): the nearest gives a first scale, the farthest within FORM3_REACH
    mm of it the scale; «Листов» of a neighbour frame is never taken. None when there is neither."""
    sx, sy = head["xy"]
    row = sorted((t["xy"][0] - sx, FORM3_ROW[label(t["text"])]) for t in found
                 if label(t["text"]) in FORM3_ROW and t["xy"][0] > sx
                 and abs(t["xy"][1] - sy) * FORM3_ROW[label(t["text"])] < t["xy"][0] - sx)
    if not row:
        return None
    first = row[0][0] / row[0][1]
    return [dx / mm for dx, mm in row if dx <= FORM3_REACH * first][-1]


def value_at(inside, name, sx, sy, u):
    """The text of one field: the one nearest to where form 3 has it (FORM3), the tallest for
    the code; "" when the cell is empty — a neighbour cell is never taken."""
    dx, dy, wx = FORM3[name]
    x, y = sx + dx * u, sy + dy * u
    near = [t for t in inside if abs(t["xy"][0] - x) <= wx * u and abs(t["xy"][1] - y) <= FORM3_DY * u]
    if not near:
        return ""
    best = min(near, key=lambda t: (-t["height"] if name == "шифр" else 0, math.dist(t["xy"], (x, y))))
    return FORMAT_WORD.sub("", best["text"]) if name == "формат" else best["text"]


def stamp_at(head, found):
    """Fields of a form 3 title block (ГОСТ Р 21.101) by its caption «Стадия»; None when the
    scale is not found or no field is filled."""
    u = unit_of(head, found)
    if not u:
        return None
    sx, sy = head["xy"]
    box = [sx + FORM3_BOX[0] * u, sy + FORM3_BOX[1] * u, sx + FORM3_BOX[2] * u, sy + FORM3_BOX[3] * u]
    inside = [t for t in found if within(t["xy"], box) and label(t["text"]) not in LABELS]
    fields = {name: value_at(inside, name, sx, sy, u) for name in FIELDS_RU}
    if not any(fields.values()):
        return None
    return {"source": "подписи граф (ГОСТ Р 21.101, форма 3)", "box": [round(v, 3) for v in box],
            "at": [sx, sy], "units_per_mm": round(u, 6), "fields": {k: v for k, v in fields.items() if v}}


def merged(block, by_labels):
    """A block with attributes that also has the captions of form 3 inside: one title block,
    the attributes first, the cells fill only what they lack; «Стадия» is its point."""
    fields = {**by_labels["fields"], **block["fields"]}
    block["fields"] = {k: fields[k] for k in FIELDS_RU if k in fields}
    block["at"] = by_labels["at"]
    block["units_per_mm"] = by_labels["units_per_mm"]


def find_stamps(records, found):
    """Title blocks of one space: blocks with attributes, then ones found by «Стадия» captions;
    captions inside a block already found by its attributes add to it, not a second one."""
    blocks = block_stamps(records)
    owners = {b["handle"]: b for b in blocks}
    stamps = list(blocks)
    for head in (t for t in found if label(t["text"]) == "стадия"):
        stamp = stamp_at(head, found)
        if stamp and head["owner"] in owners:
            merged(owners[head["owner"]], stamp)
        elif stamp:
            stamps.append(stamp)
    return stamps


def seen(sheet, model_stamps):
    """The model title block a sheet shows: the only one whose point («Стадия») is inside the model
    box of one of the sheet's viewports; marks it with the sheet's name. A viewport that shows more
    than one is a blank sheet looking at the whole model (its sheets were printed from the model):
    it gives none and sets the sheet's "many". None when no viewport shows exactly one."""
    views = [[m for m in model_stamps if vp["model_box"] and within(m["at"], vp["model_box"])]
             for vp in sheet["viewports"]]
    one = next((hits[0] for hits in views if len(hits) == 1), None)
    sheet["many"] = not one and any(len(hits) > 1 for hits in views)
    if not one:
        return None
    one["sheet"] = ", ".join(filter(None, (one.get("sheet"), sheet["name"])))
    return {"source": f"в модели, через видовой экран ({one['source']})", "box": one["box"],
            "fields": one["fields"]}


def by_number(stamps):
    """Model title blocks by their sheet number; ones with no number after them, in drawing order."""
    def key(m):
        number = re.match(r"\d+", m["fields"].get("лист", ""))
        return (0, int(number[0])) if number else (1, 0)
    return sorted(stamps, key=key)


def sheet_of(layout):
    """A sheet: name, paper, records, texts, the handle of the sheet's own viewport (own_view, told as
    drawing_images.paper_view tells it), working viewports (the others)."""
    records = place(layout, layout.name)
    plot = layout.dxf_layout.dxf
    views = list(layout.viewports())
    paper = drawing_images.paper_view(views) if views else None
    own = paper.dxf.handle if paper is not None else None
    return {"name": layout.name, "paper": [round(plot.paper_width, 1), round(plot.paper_height, 1)],
            "records": records, "texts": texts(records), "own_view": own,
            "viewports": [r for r in records if "size" in r and r["handle"] != own]}


def empty(sheet):
    """True when nothing but the sheet's own viewport lies on it."""
    return all(r["type"] == "VIEWPORT" and r["handle"] == sheet["own_view"] for r in sheet["records"])


def drawn(sheet):
    """True when a picture of the sheet is made: it has something on it and does not show many title
    blocks of the model (those are pictures of their frames)."""
    return not sheet["many"] and not empty(sheet)


def attach_images(sheets, stamps, pictures):
    """The path of each picture next to what it shows: a sheet, a title block of the model."""
    for s in sheets:
        if s["name"] in pictures.sheets:
            s["image"] = pictures.sheets[s["name"]]
    for i, m in enumerate(stamps, 1):
        if i in pictures.frames:
            m["image"] = pictures.frames[i]


def sheets_of(doc, model_stamps):
    """Sheets in tab order, each with its title block: its own, else one seen in the model."""
    sheets = [sheet_of(l) for l in (doc.layouts.get(n) for n in doc.layouts.names_in_taborder())
              if not l.is_modelspace]
    for s in sheets:
        own = find_stamps(s["records"], s["texts"])
        s["many"] = False
        s["stamp"] = own[0] if own else seen(s, model_stamps)
    return sheets


def garbled(text):
    """Text that looks read with a wrong code page."""
    return ("�" in text or "\\U+" in text or bool(UTF8_AS_1251.search(text))
            or bool(LATIN1.search(text) and not CYRILLIC.search(text)))


def is_level(text):
    return bool(LEVEL.fullmatch(text.strip()))


def doubt(kind, where, reason, readings=None, page=MODEL_MARK):
    return {"page": page, "bbox": None, "where": where, "kind": kind,
            "readings": readings or {}, "reason": reason}


def xy(p):
    return f"{p[0]:.3f}, {p[1]:.3f}"


def audit_doubts(auditor):
    """What ezdxf refused, one row per distinct message, and what it repaired, one row per
    kind of repair (its error code) with the count and up to FIX_EXAMPLES messages."""
    rows = [doubt("audit", "весь файл", f"ezdxf, не принято: {message}" + (f" (×{n})" if n > 1 else ""))
            for message, n in collections.Counter(e.message for e in auditor.errors).items()]
    kinds = collections.defaultdict(list)
    for e in auditor.fixes:
        kinds[e.code].append(e.message)
    for code, messages in kinds.items():
        examples = "; ".join(list(dict.fromkeys(messages))[:FIX_EXAMPLES])
        rows.append(doubt("audit", "весь файл", f"ezdxf, исправлено (код {code}), случаев: "
                          f"{len(messages)}, например: {examples}"))
    return rows


def object_doubts(records, found, page):
    """Unread objects and garbled texts of one space."""
    rows = [doubt("unread", f"объект {r['handle']}", f"{r['type']}, слой {r['layer']}: {r['unread']}",
                  page=page) for r in records if "unread" in r]
    return rows + [doubt("garbled", xy(t["xy"]), "текст похож на прочитанный не в той кодировке",
                         {"текст": t["text"]}, page) for t in found if garbled(t["text"])]


def far_row(what, rows):
    kinds = ", ".join(f"{k} {v}" for k, v in sorted(collections.Counter(r["type"] for r in rows).items()))
    return doubt("outside", box_md(extents(rows)),
                 f"{what}: объектов: {len(rows)} ({kinds}), далеко от основной части модели")


def outside_doubts(records):
    """Far objects: one row per layer with the count and the common extent, most first; layers
    past OUTSIDE_ROWS fold into the last row. Models with many frames had thousands of rows."""
    by_layer = collections.defaultdict(list)
    for r in outside(records):
        by_layer[r["layer"]].append(r)
    groups = sorted(by_layer.items(), key=lambda g: -len(g[1]))
    rows = [far_row(f"слой {name}", rs) for name, rs in groups[:OUTSIDE_ROWS]]
    if len(groups) > OUTSIDE_ROWS:
        rest = groups[OUTSIDE_ROWS - 1:]
        rows[-1] = far_row(f"ещё слоёв: {len(rest)}", [r for _, rs in rest for r in rs])
    return rows


def doubts_of(doc, auditor, records, found):
    """Doubts of the model: audit, unread objects and external references, garbled text, far objects."""
    rows = audit_doubts(auditor) + object_doubts(records, found, MODEL_MARK)
    rows += [doubt("unread", "весь файл", f"внешняя ссылка (XREF) {b.name}: "
                   f"{b.block.dxf.get('xref_path', '') or 'путь не указан'}")
             for b in doc.blocks if b.block_record.is_xref]
    return rows + outside_doubts(records)


def sheet_doubts(sheets, model_stamps):
    """Doubts of the sheets: their objects, a sheet with no title block; one row for all sheets
    whose viewport shows several model title blocks and one for the model title blocks no sheet
    shows (only when the file has sheets)."""
    rows = [d for s in sheets for d in object_doubts(s["records"], s["texts"], SHEET_MARK.format(s["name"]))]
    rows += [doubt("stamp", "весь лист", "штамп не найден: ни блока с атрибутами, ни подписей граф "
                   "на листе или в модели через его видовой экран", page=SHEET_MARK.format(s["name"]))
             for s in sheets if not s["stamp"] and not s["many"] and not empty(s)]
    many = [s["name"] for s in sheets if s["many"]]
    if many:
        rows.append(doubt("stamp", "весь файл", f"листы {', '.join(many)}: видовой экран показывает "
                          "несколько штампов модели — штамп не сопоставлен"))
    loose = [m for m in model_stamps if "sheet" not in m]
    if sheets and loose:
        codes = ", ".join(dict.fromkeys(m["fields"].get("шифр", "") for m in loose if m["fields"].get("шифр")))
        rows.append(doubt("stamp", "весь файл", f"штампов в модели: {len(loose)}, к листам не привязаны",
                          {"шифр": codes} if codes else None))
    return rows


def note_doubts(notes):
    """Doubts of reading the bytes: replaced bytes, a guessed encoding, cut \\U+ codes, stray lines."""
    rows = []
    if notes["replaced"]:  # bytes that do not read in the encoding of the file
        rows.append(doubt("garbled", "весь файл", f"байт, не читаемых в кодировке файла, заменено на «\ufffd»: "
                          f"{notes['replaced']}"))
    if notes["guessed"]:  # no $ACADVER or $DWGCODEPAGE in the header
        rows.append(doubt("garbled", "весь файл", f"кодировка не указана в заголовке, прочитано как {notes['encoding']}"))
    if notes["cut"]:  # \U+ codes cut in the middle by the DWG converter
        rows.append(doubt("garbled", "весь файл", f"обрезанных кодов \\U+ в тексте заменено на «\ufffd» или «?»: "
                          f"{notes['cut']}"))
    if notes["strays"]:  # lines inside values from the DWG converter, glued back or dropped
        rows.append(doubt("garbled", "весь файл", "лишних строк внутри значений (мусор конвертера DWG) "
                          f"склеено со значением или выброшено: {notes['strays']}"))
    return rows


def layers(doc, records):
    """[{name, color, on, frozen, counts}]: the layer table and layers used without it."""
    used = collections.defaultdict(collections.Counter)
    for r in records:
        used[r["layer"]][r["type"]] += 1
    rows = [{"name": l.dxf.name, "color": l.color, "on": l.is_on(), "frozen": l.is_frozen(),
             "counts": dict(used.pop(l.dxf.name, {}))} for l in doc.layers]
    rows += [{"name": n, "color": None, "on": None, "frozen": None, "counts": dict(c)}
             for n, c in used.items()]
    return rows


def header(doc, notes, records, box=None):
    """The drawing's header: version, units as written, code page, extents, object count; box:
    the job's box of the model, when it has one."""
    units = doc.header.get("$INSUNITS", 0)
    far = {r["handle"] for r in outside(records)}
    return {"acadver": doc.dxfversion, "release": const.acad_release.get(doc.dxfversion, "?"),
            "insunits": units, "units": UNITS_RU.get(units, ezdxf.units.unit_name(units)),
            "codepage": doc.header.get("$DWGCODEPAGE", ""), "read_as": notes["encoding"],
            "xdata_dropped": notes["xdata_dropped"], "extents": extents(records),
            "main_extents": extents([r for r in records if r["handle"] not in far]),
            "objects": len(records), "ezdxf": ezdxf.__version__, **({"box": box} if box else {}),
            "sheets": [n for n in doc.layouts.names_in_taborder() if not doc.layouts.get(n).is_modelspace]}


def box_md(box):
    return "—" if box is None else f"X {box[0]:.3f} … {box[2]:.3f}, Y {box[1]:.3f} … {box[3]:.3f}"


def box_num(v):
    """A box coordinate as plain digits: up to 3 decimals, no zeros at the end, no exponent."""
    text = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def box_text(box):
    return f"{box_num(box[0])}, {box_num(box[1])} — {box_num(box[2])}, {box_num(box[3])}"


def box_line(h):
    """The line of the box of the job in the head of document.md; none without a box."""
    b = h.get("box")
    return [f"Рамка: {box_text(b)}", ""] if b else []


def head_md(name, path, h, doubts):
    """Head of document.md: source, reader, version, units as written, extents."""
    return [f"# {name}", "",
            f"Источник: `{name}`, sha256 `{sha256(Path(path))[:16]}…`. Разбор: ezdxf {h['ezdxf']}. "
            "Каждый лист — раздел `<!-- лист «<имя>» -->` (видовые экраны, штамп, тексты и блоки листа), "
            f"пространство модели — раздел `<!-- {MODEL_MARK} -->`. Картинки — в папке images/.", "",
            f"Сомнения разбора — [review.md](review.md): {rows_ru(len(doubts))}.", "",
            "## Заголовок", "", "| Что | Значение |", "|---|---|",
            f"| Версия DXF | {h['acadver']} ({h['release']}) |",
            f"| Листы | {len(h['sheets'])}: {cell(', '.join(h['sheets']))} |" if h["sheets"] else "| Листы | нет |",
            f"| $INSUNITS | {h['insunits']} ({h['units']}) — как записано в файле, координаты не пересчитаны |",
            f"| Кодовая страница | {h['codepage'] or '—'}, файл прочитан как {h['read_as']} |",
            f"| Габарит | {box_md(h['extents'])} |",
            f"| Габарит основной части | {box_md(h['main_extents'])} |",
            f"| Объектов в модели | {h['objects']} |", ""] + box_line(h)


def yes(flag):
    return "—" if flag is None else ("да" if flag else "нет")


def layers_md(rows):
    out = ["## Слои", "", "| Слой | Цвет | Вкл | Заморожен | Объекты |", "|---|---|---|---|---|"]
    for l in rows:
        counts = ", ".join(f"{k} {v}" for k, v in sorted(l["counts"].items())) or "—"
        color = "нет в таблице слоёв" if l["color"] is None else l["color"]
        out.append(f"| {cell(l['name'])} | {color} | {yes(l['on'])} | {yes(l['frozen'])} | {counts} |")
    return out + [""]


def texts_md(title, found, level="##"):
    out = [f"{level} {title}", "", f"Всего: {len(found)}.", ""]
    if not found:
        return out
    out += ["| X, Y | Слой | Блок | Высота | Текст |", "|---|---|---|---|---|"]
    out += [f"| {xy(t['xy'])} | {cell(t['layer'])} | {cell(t['block'] or '—')}"
            f"{' / ' + cell(t['tag']) if t.get('tag') else ''} | {t['height']} | {cell(t['text'])} |"
            for t in found]
    return out + [""]


def inserts_md(records, level="##"):
    rows = [r for r in records if r["type"] == "INSERT" and "name" in r]
    out = [f"{level} Блоки", "", f"Вставок: {len(rows)}. Тексты внутри блоков — в разделе «Тексты».", ""]
    if not rows:
        return out
    out += ["| Блок | Слой | X, Y | Поворот | Масштаб | Атрибуты |", "|---|---|---|---|---|---|"]
    for r in rows:
        attribs = "; ".join(f"{k}={v}" for k, v in r["attribs"].items()) or "—"
        out.append(f"| {cell(r['name'])} | {cell(r['layer'])} | {xy(r['xy'])} | {r['rotation']} "
                   f"| {r['scale'][0]} × {r['scale'][1]} | {cell(attribs)} |")
    return out + [""]


def dims_md(records):
    rows = [r for r in records if r["type"] == "DIMENSION" and "dimtype" in r]
    out = ["## Размеры", "", f"Всего: {len(rows)}.", ""]
    if not rows:
        return out
    out += ["| Тип | Измерено | Текст поверх | Слой | Точки |", "|---|---|---|---|---|"]
    out += [f"| {r['dimtype']} | {r['measurement']} | {cell(r['text']) or '—'} | {cell(r['layer'])} "
            f"| {'; '.join(xy(p) for p in r['points'])} |" for r in rows]
    return out + [""]


def lines_md(records):
    rows = [r for r in records if "vertices" in r]
    out = ["## Линии и полилинии", "", f"Всего: {len(rows)}"
           + (f", здесь первые {LINES_MAX}" if len(rows) > LINES_MAX else "")
           + ". Все вершины — в blocks.jsonl.", ""]
    if not rows:
        return out
    out += ["| Тип | Слой | Вершин | Длина | Замкнута | Площадь | Первая | Последняя |",
            "|---|---|---|---|---|---|---|---|"]
    for r in rows[:LINES_MAX]:
        v = r["vertices"]
        ends = f"{xy(v[0])} | {xy(v[-1])}" if v else "— | —"
        out.append(f"| {r['type']} | {cell(r['layer'])} | {len(v)} | {r['length']} | {yes(r['closed'])} "
                   f"| {'—' if r['area'] is None else r['area']} | {ends} |")
    return out + [""]


def unread_md(doubts):
    rows = [d for d in doubts if d["kind"] == "unread"]
    out = ["## Не прочитано", ""]
    if not rows:
        return out + ["Всё прочитано.", ""]
    return out + ["| Где | Что |", "|---|---|"] + [f"| {cell(d['where'])} | {cell(d['reason'])} |"
                                                    for d in rows] + [""]


def body_md(layer_rows, records, found, doubts):
    """Everything after the head: layers, texts, levels, diameters, blocks, dimensions, lines."""
    levels = [t for t in found if is_level(t["text"])]
    diameters = [t for t in found if DIAMETER.search(t["text"])]
    return (layers_md(layer_rows) + texts_md("Тексты", found)
            + texts_md("Отметки", levels) + texts_md("Диаметры", diameters) + inserts_md(records)
            + dims_md(records) + lines_md(records) + unread_md(doubts))


def num(v):
    return str(int(v)) if float(v).is_integer() else str(round(v, 3))


def stamp_md(stamp, many=False):
    out = ["### Штамп", ""]
    if many:
        return out + ["Видовой экран показывает несколько штампов модели — штамп не сопоставлен, "
                      "все они в разделе «Штампы в модели» (при рамке задания — те, что в рамке).", ""]
    if not stamp:
        return out + ["Штамп не найден.", ""]
    return out + [f"Откуда: {stamp['source']}.", "", "| Поле | Значение |", "|---|---|"] + [
        f"| {FIELDS_RU[k]} | {cell(v)} |" for k, v in stamp["fields"].items()] + [""]


def viewports_md(viewports):
    out = ["### Видовые экраны", "", f"Рабочих: {len(viewports)} (экран самого листа не считается).", ""]
    if not viewports:
        return out
    out += ["| Центр на листе | Размер | Центр в модели | Высота вида | Масштаб | Область модели |",
            "|---|---|---|---|---|---|"]
    out += [f"| {xy(v['center'])} | {num(v['size'][0])} × {num(v['size'][1])} | {xy(v['view_center'])} "
            f"| {num(v['view_height'])} | {'—' if v['scale'] is None else '1 : ' + num(v['scale'])} "
            f"| {box_md(v['model_box'])} |" for v in viewports]
    return out + [""]


def image_md(title, path):
    return [f"![{title}]({path})", ""]


def sheet_md(s, picture=None):
    """The section of one sheet: paper, picture, title block, viewports, texts and blocks on it."""
    counts = collections.Counter(r["type"] for r in s["records"])
    kinds = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
    out = [f"<!-- {SHEET_MARK.format(s['name'])} -->", "", f"## Лист «{s['name']}»", "",
           f"Бумага: {num(s['paper'][0])} × {num(s['paper'][1])} мм. Объектов на листе: "
           f"{len(s['records'])}" + (f" ({kinds})" if kinds else "") + ".", ""]
    if empty(s):
        return out + ["Лист пуст.", ""]
    if s["many"]:
        out += ["Картинки листа нет: он показывает всю модель, рамки листов — картинки в разделе «Штампы в модели».", ""]
    out += image_md(f"Лист {s['name']}", picture) if picture else []
    return (out + stamp_md(s["stamp"], s["many"]) + viewports_md(s["viewports"])
            + texts_md("Тексты", s["texts"], "###") + inserts_md(s["records"], "###"))


def frames_md(stamps, frames):
    """Pictures of the frames of the model title blocks: one line each."""
    out = []
    for i, m in enumerate(stamps, 1):
        if i in frames:
            what = ", ".join(filter(None, (m["fields"].get("шифр"), "лист " + m["fields"]["лист"]
                                           if m["fields"].get("лист") else "", m["fields"].get("формат"))))
            out += [f"Рамка {i} ({what}):", ""] + image_md(f"Рамка {i}", frames[i])
    return out


def model_images_md(pictures):
    return [x for label, path in pictures for x in [f"{label}:", ""] + image_md(label, path)]


def model_stamps_md(stamps, frames=None):
    out = ["## Штампы в модели", "", f"Найдено: {len(stamps)}.", ""]
    if not stamps:
        return out
    bound = any("sheet" in m for m in stamps)  # the column «Лист» only when some stamp has a sheet
    head = (["Лист"] if bound else []) + list(FIELDS_RU.values()) + ["Откуда", "Где"]
    out += ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for m in stamps:
        row = ([m.get("sheet", "—")] if bound else []) + [m["fields"].get(k, "—") for k in FIELDS_RU]
        out.append("| " + " | ".join(cell(v) for v in row + [m["source"]]) + f" | {box_md(m['box'])} |")
    return out + [""] + frames_md(stamps, frames or {})


def main_box(records):
    """Box of the main part of the model: its objects but the far ones; None when none has a box."""
    far = {id(r) for r in outside(records)}
    return extents([r for r in records if id(r) not in far])


def image_doubts(pictures):
    return [doubt("image", where, reason, page=page) for page, where, reason in pictures.problems]


def sheet_report(s):
    return {"name": s["name"], "paper": s["paper"], "objects": len(s["records"]),
            "counts": dict(collections.Counter(r["type"] for r in s["records"])),
            "viewports": s["viewports"], "stamp": s["stamp"], "many_stamps": s["many"],
            **({"image": s["image"]} if s.get("image") else {})}


def write_out(out, name, md, doubts, records, report):
    out.mkdir(parents=True, exist_ok=True)
    (out / "document.md").write_text("\n".join(md), encoding="utf-8")
    (out / "review.md").write_text(review_md(name, doubts, "чертёж"), encoding="utf-8")
    with (out / "blocks.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def failed(path, out, name, reason):
    """The files of a drawing that could not be read: one doubt, no objects. Returns the report."""
    doubts = [doubt("unread", "весь файл", reason)]
    md = [f"# {name}", "", f"Источник: `{name}`, sha256 `{sha256(Path(path))[:16]}…`. {reason}.", ""]
    report = {"schema_version": VERSION, "source": name, "sha256": sha256(Path(path)),
              "kind": "drawing", "pages": 0, "layers": [], "counts": {}, "texts": 0, "levels": 0,
              "review": doubts}
    write_out(Path(out), name, md, doubts, [], report)
    return report


def hit(r, box):
    """True when the object's box meets box; an object with no box, by its insertion point."""
    if r["box"]:
        return drawing_images.meets(r["box"], box)
    point = r.get("xy") or r.get("at")  # a record has «xy», a title block «at»
    return point is not None and within(point, box)


def model_part(records, box):
    """(records, texts, title blocks) of the model inside box; without a box, all of them. The
    title blocks are found among all the records: a block whose rectangle meets the box is kept,
    the sheets still match them all. Returns (shown records, shown texts, all stamps, shown stamps)."""
    found = texts(records)
    stamps = by_number(find_stamps(records, found))
    if not box:
        return records, found, stamps, stamps
    shown = [r for r in records if hit(r, box)]
    return shown, texts(shown), stamps, [m for m in stamps if hit(m, box)]


def box_doubts(records, box):
    if not box or records:
        return []
    return [doubt("box", "рамка", f"в рамке {box_text(box)} нет ни одного "
                  "объекта модели: вероятно, перепутаны координаты")]


def convert(path, out, name=None, source=None, box=None):
    """Writes document.md, review.md, blocks.jsonl and report.json of a DXF file to out.
    name: the file's real name when it is not the name of its path. source: the file the
    sha256 is taken of when the DXF is made from another one (DWG). Returns the report;
    its pages: sheets with something on them and the model (the empty Layout1 is no page).
    box: [x0, y0, x1, y1] in model coordinates; the model's inventory and pictures keep the objects
    whose box meets it (sheets are not filtered); None: everything."""
    name = Path(path).name if name is None else name
    doc, auditor, notes = load(path)
    every = place(doc.modelspace(), SPACE)
    records, found, all_stamps, model_stamps = model_part(every, box)
    sheets = sheets_of(doc, all_stamps)
    pictures = drawing_images.make(doc, out, every, [(i, s) for i, s in enumerate(sheets, 1) if drawn(s)],
                                   model_stamps, box or main_box(records), records, box)
    attach_images(sheets, model_stamps, pictures)
    doubts = (doubts_of(doc, auditor, records, found) + box_doubts(records, box) + note_doubts(notes)
              + sheet_doubts(sheets, model_stamps) + image_doubts(pictures))
    h, layer_rows = header(doc, notes, records, box), layers(doc, records)
    md = (head_md(name, source or path, h, doubts) + [line for s in sheets for line in sheet_md(s, pictures.sheets.get(s["name"]))]
          + [f"<!-- {MODEL_MARK} -->", ""] + model_images_md(pictures.model)
          + model_stamps_md(model_stamps, pictures.frames)
          + body_md(layer_rows, records, found, doubts))
    report = {"schema_version": VERSION, "source": name, "sha256": sha256(Path(source or path)),
              "kind": "drawing", "pages": sum(not empty(s) for s in sheets) + 1, "dxf": h, "layers": layer_rows,
              "counts": dict(collections.Counter(r["type"] for r in records)),
              "texts": len(found), "levels": sum(is_level(t["text"]) for t in found),
              "sheets": [sheet_report(s) for s in sheets], "model_stamps": model_stamps,
              "model_images": [p for _, p in pictures.model], "review": doubts, **({"box": box} if box else {})}
    write_out(Path(out), name, md, doubts, records + [r for s in sheets for r in s["records"]], report)
    return report
