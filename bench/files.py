"""Where the bench keeps its data and how it reads and writes it. The data are customer
documents: they live outside git, in BENCH_DATA (default .bench/ of the repository)."""
from __future__ import annotations

import json
import os
from pathlib import Path

DATA_ENV = "BENCH_DATA"  # folder of sources.json, the sets and the results


def data_dir():
    """BENCH_DATA, else .bench/ next to bench/ (a worktree should point to the main copy's)."""
    root = os.environ.get(DATA_ENV)
    return Path(root) if root else Path(__file__).resolve().parents[1] / ".bench"


def read_jsonl(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path, rows):
    """Whole file at once through a temporary one: a broken run leaves the old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                   encoding="utf-8")
    tmp.replace(path)


def references(set_name):
    """{block id: reference text}; set A only blocks checked by eye."""
    rows = read_jsonl(data_dir() / set_name / "reference.jsonl")
    return {r["id"]: r["text"] for r in rows if r.get("checked") and not r.get("excluded")}
