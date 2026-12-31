"""Read local molecule tables without guessing a locale or changing cell contents."""

from __future__ import annotations

import codecs
import csv
import io
import re
from typing import Any

from .advisor import infer_csv_target_profiles

# Upload bytes alone do not bound the number of dictionaries or repeated JSON keys.
MAX_ROWS = 250_000
MAX_COLUMNS = 1024
MAX_CELLS = 2_000_000
MAX_KEY_BYTES = 64 * 1024 * 1024
PROFILE_ROWS = 5000

_SMILES = ("smiles", "canonical_smiles", "isomeric_smiles", "smi", "mol")
_NAMES = ("name", "compound_name", "molecule_name", "mol_name", "名称", "分子名称",
          "compound", "id", "compound_id", "molecule_id", "mol_id", "编号", "sample_id", "cid")
_METADATA = {"index", "row", "row_id", "inchi", "inchikey", "inchi_key", "cas", "cas_number",
             "split", "fold", "group", "batch", "source", "set", "subset", "序号", "分组", "批次"}


def _key(column: str) -> str:
    return re.sub(r"[\s-]+", "_", column.casefold())


def _decode(payload: bytes) -> tuple[str, str]:
    utf16 = payload.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    try:
        text = payload.decode("utf-16" if utf16 else "utf-8-sig")
    except UnicodeError as exc:
        raise ValueError("无法解码分子表，请另存为 UTF-8 或带 BOM 的 UTF-16。") from exc
    if "\x00" in text:
        raise ValueError("分子表含空字符，请使用 UTF-8 或带 BOM 的 UTF-16 文本。")
    if not text.strip():
        raise ValueError("上传文件为空")
    return text.lstrip("\r\n"), "UTF-16" if utf16 else "UTF-8"


def _dialect(text: str, filename: str) -> tuple[str, str | None]:
    if filename.endswith(".smi"):
        return "smi", None
    if filename.endswith(".tsv"):
        return "tsv", "\t"
    if filename.endswith(".txt"):
        # Plain lists often contain tab-separated names, e.g. "CCO\tEtOH".
        # Only treat .txt as a table with an explicit molecular column header.
        header = next(io.StringIO(text, newline="")).strip()
        if not any(_key(cell.strip().strip('"')) in _SMILES for cell in re.split(r"[,;\t]", header)):
            return "smi", None
    # Inspect the first logical record only. A quoted separator in a heading,
    # or a comma inside a later molecule name, must not decide the dialect.
    in_quotes = False
    field_start = True
    for ch in text:
        if ch == '"' and (field_start or in_quotes):
            in_quotes = not in_quotes
        elif not in_quotes:
            if ch in "\n\r":
                break
            if ch in ",;\t":
                return {"\t": "tsv", ";": "semicolon", ",": "csv"}[ch], ch
        field_start = ch == '"'
    return "csv", ","


def _read_records(text: str, delimiter: str) -> tuple[list[str], list[dict[str, str]]]:
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    try:
        columns = [name.strip() for name in next(reader, [])]
        if not columns or not all(columns) or len(set(columns)) != len(columns):
            raise ValueError("表头必须使用非空且互不重复的列名")
        if len(columns) > MAX_COLUMNS:
            raise ValueError(f"列数超过 {MAX_COLUMNS}，请只保留需要的列。")
        key_bytes = sum(len(name.encode("utf-8")) for name in columns)
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(columns):
                raise ValueError(f"第 {reader.line_num} 行有 {len(row)} 个字段，表头有 {len(columns)} 列。"
                                 "缺失值请保留空单元格。")
            count = len(rows) + 1
            if count > MAX_ROWS or count * len(columns) > MAX_CELLS or count * key_bytes > MAX_KEY_BYTES:
                raise ValueError("表格展开后过大，请缩短列名、减少列数或分批导入。")
            rows.append(dict(zip(columns, row)))
    except csv.Error as exc:
        raise ValueError(f"第 {reader.line_num} 行解析失败：{exc}") from exc
    return columns, rows


def _smi_rows(text: str) -> list[dict[str, str]]:
    rows = []
    for i, raw in enumerate(io.StringIO(text, newline=""), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if len(rows) >= MAX_ROWS:
            raise ValueError(f"SMI 超过 {MAX_ROWS} 行，请分批导入。")
        parts = line.split(maxsplit=1)
        rows.append({"name": parts[1] if len(parts) > 1 else f"Mol_{i}", "smiles": parts[0]})
    return rows


def parse_molecule_table(payload: bytes, filename: str) -> dict[str, Any]:
    """Return lossless records and non-binding column suggestions for all importers."""
    text, encoding = _decode(payload)
    kind, delimiter = _dialect(text, filename.lower())
    if delimiter is None:
        columns, rows = ["name", "smiles"], _smi_rows(text)
    else:
        columns, rows = _read_records(text, delimiter)
    if not rows:
        raise ValueError("没有数据行，请检查表头与文件内容。")

    lookup = {_key(c): c for c in reversed(columns)}
    recognized = next((lookup[k] for k in _SMILES if k in lookup), None)
    smiles = recognized or columns[0]
    name = next((lookup[k] for k in _NAMES if k in lookup and lookup[k] != smiles), None)
    candidates = [c for c in columns if c != smiles] if delimiter is not None else []
    profiles = infer_csv_target_profiles(rows, candidates, max_rows=PROFILE_ROWS)
    # Keep all candidates in source order for callers. Do not silently train on
    # molecule identifiers, a split column, or a second structure column.
    ignored = _METADATA.union(_SMILES, _NAMES)
    target = next((c for c in candidates if _key(c) not in ignored and profiles[c]["non_empty_count"]), None)
    return {
        "columns": columns, "row_count": len(rows), "rows": rows,
        "smiles_col": smiles, "name_col": name, "suggested_target": target,
        "target_candidates": candidates, "target_profiles": profiles,
        "source": {"format": kind, "encoding": encoding, "smiles_header": bool(recognized),
                   "profile_rows": min(PROFILE_ROWS, len(rows)) if candidates else 0},
    }
