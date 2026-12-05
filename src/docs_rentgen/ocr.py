"""Local page tools: file hash, page kind, page render and RapidOCR with the Cyrillic model."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import pymupdf as fitz

MODELS_ENV = "RENTGEN_MODELS"  # where RapidOCR keeps its models; default ~/.cache/docs-rentgen


def model_dir():
    """RapidOCR models: $RENTGEN_MODELS or the user's cache, downloaded there on first use."""
    if os.environ.get(MODELS_ENV):
        return Path(os.environ[MODELS_ENV])
    cache = os.environ.get("XDG_CACHE_HOME")
    return (Path(cache) if cache else Path.home() / ".cache") / "docs-rentgen" / "rapidocr"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def page_info(page):
    text = page.get_text("text", sort=True)
    chars = sum(not c.isspace() for c in text)
    bad = sum(c == "\ufffd" or (ord(c) < 32 and not c.isspace()) for c in text)
    words = page.get_text("words")
    images = []
    for image in page.get_image_info():
        box = fitz.Rect(image["bbox"]) & page.rect
        if box.is_empty:
            continue
        area = box.get_area() / max(1, page.rect.get_area())
        native_words = sum(box.contains(fitz.Rect(w[:4])) for w in words)
        images.append({"bbox": list(box), "area_ratio": round(area, 4),
                       "native_words_inside": native_words})
    suspect_image = any(i["area_ratio"] > .12 and i["native_words_inside"] < 8 for i in images)
    flags = []
    if bad:
        flags.append("broken_characters")
    if chars < 80:
        kind = "scan_candidate" if images else "sparse_or_vector"
        flags.append("little_native_text")
    elif suspect_image:
        kind = "mixed_candidate"
        flags.append("image_region_without_text")
    else:
        kind = "text_layer"
    if max(page.rect.width, page.rect.height) > 1000:
        flags.append("large_sheet")
    return {"page": page.number + 1, "width_pt": page.rect.width,
            "height_pt": page.rect.height, "rotation": page.rotation,
            "native_chars": chars, "replacement_chars": bad,
            "kind": kind, "flags": flags, "images": images}


def rapid_params():
    """RapidOCR settings of docs-rentgen: Cyrillic PP-OCRv5 mobile recognition."""
    from rapidocr.utils.typings import LangRec, OCRVersion, ModelType
    root = model_dir()
    root.mkdir(parents=True, exist_ok=True)
    return {
        "Rec.lang_type": LangRec.CYRILLIC, "Rec.ocr_version": OCRVersion.PPOCRV5,
        "Rec.model_type": ModelType.MOBILE, "Det.ocr_version": OCRVersion.PPOCRV4,
        "Det.model_type": ModelType.MOBILE, "Global.text_score": 0.0,
        "Det.mean": [0.485, 0.456, 0.406], "Det.std": [0.229, 0.224, 0.225],
        "Det.limit_side_len": 1600, "Det.limit_type": "max",
        "Rec.rec_batch_num": 1, "Global.use_cls": False,
        "Global.log_level": "warning", "Global.max_side_len": 4000,
        "EngineConfig.onnxruntime.intra_op_num_threads": 4,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "Global.model_root_dir": str(root),
    }


class OCR:
    def __init__(self):
        self.engine = None

    def run(self, pix):
        import numpy as np
        from rapidocr import RapidOCR
        if self.engine is None:
            self.engine = RapidOCR(params=rapid_params())
        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        result = self.engine(rgb[:, :, ::-1].copy())
        if result.txts is None:
            return []
        return [{"text": text, "confidence": float(score),
                 "polygon_px": box.tolist()}
                for text, score, box in zip(result.txts, result.scores, result.boxes)]


def render(page, dpi, max_pixels=20_000_000):
    scale = min(dpi / 72, math.sqrt(max_pixels / max(1, page.rect.get_area())))
    return page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False)
