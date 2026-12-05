"""Scores of the OCR comparison: normalisation, CER, numbers, words not in the reference.
Pure functions; the method is docs/OCR-COMPARISON.md, section «Как мерили»."""
from __future__ import annotations

import re

from docs_rentgen.core import LOOKALIKE, VL_BELOW, clean_vl, numbers, vl_suspect

UNIFY = str.maketrans({"«": '"', "»": '"', "„": '"', "“": '"', "”": '"', "‘": '"', "’": '"',
                       "'": '"', "–": "-", "—": "-", "−": "-", "‐": "-", "‑": "-",
                       "ё": "е", "Ё": "Е"})  # one form of quotes, dashes and «ё»
WORD = re.compile(r"[^\W\d_]{3,}")  # words of 3+ letters
WORD_SLACK = 4  # a word is «known» when it differs from a reference word in 1/4 of letters


def normalize(text):
    """Quotes, dashes, «ё» and Latin lookalikes to one form; whitespace to single spaces."""
    return " ".join((text or "").translate(UNIFY).translate(LOOKALIKE).split())


def distance(a, b):
    """Levenshtein distance of two strings."""
    if len(a) < len(b):
        a, b = b, a
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def cer(pairs):
    """Character error rate of [(reference, answer)]: all edits over all reference characters."""
    refs = [(normalize(r), normalize(h)) for r, h in pairs]
    total = sum(len(r) for r, _ in refs)
    return sum(distance(r, h) for r, h in refs) / total if total else 0


def number_hits(ref, hyp):
    """(numbers of the reference read right, numbers in the reference); 3,50 == 3.50."""
    want, got = numbers(normalize(ref)), numbers(normalize(hyp))
    return sum((want & got).values()), sum(want.values())


def unknown_words(ref, hyp):
    """Words of the answer (3+ letters) with no reference word within a quarter of its letters:
    a rough count of inventions, misreadings included."""
    known = set(WORD.findall(normalize(ref).lower()))
    count = 0
    for word in WORD.findall(normalize(hyp).lower()):
        slack = len(word) // WORD_SLACK
        if word not in known and not any(abs(len(k) - len(word)) <= slack
                                          and distance(k, word) <= slack for k in known):
            count += 1
    return count


def combo(rapid, confidence, vl, below=VL_BELOW):
    """What docs-rentgen keeps: RapidOCR unless its weakest line is below the threshold
    (VL_BELOW by default; above 1 sends every block), then PaddleOCR-VL after clean_vl,
    unless vl_suspect rejects it."""
    if confidence >= below or vl is None:
        return rapid
    clean = clean_vl(vl)
    return rapid if vl_suspect(clean, rapid) else clean


def summary(refs, hyps):
    """Scores of one engine: refs and hyps are {block id: text}; a missing answer is empty."""
    pairs = [(refs[k], hyps.get(k) or "") for k in refs]
    hits = [number_hits(r, h) for r, h in pairs]
    with_numbers = [(right, total) for right, total in hits if total]
    return {"blocks": len(pairs), "cer": cer(pairs),
            "num_right": sum(r for r, _ in with_numbers),
            "num_total": sum(t for _, t in with_numbers),
            "num_blocks_ok": sum(r == t for r, t in with_numbers),
            "num_blocks": len(with_numbers),
            "unknown": sum(unknown_words(r, h) for r, h in pairs)}
