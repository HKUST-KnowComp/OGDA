"""Scan every Lake File once, without an LLM, and bucket the Files of one directory with the same suffix and the same
header signature (the header-like row of delimited text, or each worksheet's name and header-like row).

Buckets are evidence, not families: the grouping visit reads them as hints when it decides the File families, and
they become the families only when that visit does not finish.
"""

from __future__ import annotations

import codecs
import csv
import json
from pathlib import Path

import openpyxl

from .lake import list_files

DELIMITED = {".csv", ".tsv", ".tab", ".psv", ".txt", ".dat"}
WORKBOOKS = {".xlsx", ".xlsm"}
SAMPLE_BYTES = 65536
ROWS = 20  # Rows searched for the header-like row.
LINES = 5  # First lines or rows kept per File or worksheet.
CHARS = 200  # Characters kept per line.
CELLS = 50  # Header and row cells kept.


def numeric(cell: str) -> bool:
    try:
        float(cell.replace(",", ""))
    except ValueError:
        return False
    return True


def header_index(rows: list[list[str]]) -> int | None:
    """The first wide row without numbers among `rows`, or else the first wide row: likely the header."""
    widths = [sum(bool(cell.strip()) for cell in row) for row in rows]
    wide = [i for i, width in enumerate(widths) if width and width >= 0.8 * max(widths)]
    return next((i for i in wide if not any(numeric(c) for c in rows[i] if c.strip())), wide[0] if wide else None)


def header(rows: list[list[str]], index: int | None) -> list[str]:
    cells = [cell.strip() for cell in rows[index]] if index is not None else []
    while cells and not cells[-1]:
        cells.pop()
    return cells


def scan_text(path: Path) -> dict:
    with path.open("rb") as stream:
        raw = stream.read(SAMPLE_BYTES)
    try:
        encoding = "utf-8-sig" if raw.startswith(codecs.BOM_UTF8) else "utf-8"
        text = codecs.getincrementaldecoder(encoding)().decode(raw, final=len(raw) < SAMPLE_BYTES)
    except UnicodeDecodeError:
        encoding, text = "latin-1", raw.decode("latin-1")
    lines = text.splitlines()[:ROWS]
    best, score = "\t" if path.suffix.lower() == ".tsv" else ",", (0, 0)
    for candidate in ",\t;|":
        widths = [len(row) for row in csv.reader(lines, delimiter=candidate) if any(cell.strip() for cell in row)]
        common = max(set(widths), key=widths.count) if widths else 1
        if common > 1 and (widths.count(common), common) > score:
            best, score = candidate, (widths.count(common), common)
    rows = list(csv.reader(lines, delimiter=best))
    index = header_index(rows)
    return {"encoding": encoding, "delimiter": best, "header_row": index, "header": header(rows, index),
            "first_lines": [line[:CHARS] for line in lines[:LINES]]}


def scan_workbook(path: Path) -> list[dict]:
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheets = []
        for sheet in workbook.worksheets:
            rows = [["" if cell is None else str(cell) for cell in row]
                    for row in sheet.iter_rows(max_row=ROWS, values_only=True)]
            index = header_index(rows)
            sheets.append({"name": sheet.title, "rows": sheet.max_row, "header_row": index, "header": header(rows, index),
                           "first_rows": [[cell[:CHARS] for cell in row[:CELLS]] for row in rows[:LINES]]})
        return sheets
    finally:
        workbook.close()


def scan(path: Path) -> dict:
    entry = {"suffix": path.suffix.lower(), "size": path.stat().st_size}
    try:
        if entry["suffix"] in DELIMITED:
            entry.update(scan_text(path))
        elif entry["suffix"] in WORKBOOKS:
            entry["sheets"] = scan_workbook(path)
    except Exception as error:  # A File that cannot be scanned is still assigned; the Proposer inspects it.
        entry["error"] = f"{type(error).__name__}: {error}"[:CHARS]
    return entry


def short(headers: list[str]) -> dict:
    """A full header, kept as its column count and first CELLS names."""
    return {"columns": len(headers), "header": headers[:CELLS]}


def scan_lake(lake_root: Path) -> dict:
    """{"files": {path: scan}, "buckets": [[paths]]}, buckets in path order."""
    root, files, buckets = Path(lake_root), {}, {}
    for path in list_files(root):
        entry = scan(root / path)
        if "header" in entry:
            signature = [entry["header_row"], entry["header"]]
            entry.update(short(entry["header"]))
        else:
            signature = [[s["name"], s["header_row"], s["header"]] for s in entry.get("sheets", [])]
            for sheet in entry.get("sheets", []):
                sheet.update(short(sheet["header"]))
        buckets.setdefault((str(Path(path).parent), entry["suffix"], json.dumps(signature)), []).append(path)
        files[path] = entry
    return {"files": files, "buckets": sorted(buckets.values())}


def grouping_task(scanned: dict) -> dict:
    """The grouping visit's task: the File count and, per bucket, its File count, its paths (the first and last of a
    larger bucket) and its first File's scan without size, encoding or first lines, so a big Lake stays a small task."""
    buckets = []
    for members in scanned["buckets"]:
        entry = scanned["files"][members[0]]
        hint = {"files": len(members), "paths": members if len(members) <= 2 else [members[0], members[-1]],
                **{key: entry[key] for key in ("suffix", "delimiter", "header_row", "columns", "header", "error")
                   if key in entry}}
        if "sheets" in entry:
            hint["sheets"] = [{key: sheet[key] for key in ("name", "header_row", "columns", "header")}
                              for sheet in entry["sheets"]]
        buckets.append(hint)
    return {"files": len(scanned["files"]), "buckets": buckets}
