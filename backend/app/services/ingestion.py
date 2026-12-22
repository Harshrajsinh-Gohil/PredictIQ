"""Safe dataset ingestion for CSV, TSV and XLSX (blueprint section 6.2).

Uploaded files are treated as untrusted input. Parsing is bounded by size,
row, column, archive and time limits. Parsed data is held as strings and
inferred types are stored in a schema; originals are never modified.
"""
from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..config import get_settings
from ..core.errors import AppError

ALLOWED_EXTENSIONS = {"csv", "tsv", "xlsx"}
MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "?"}
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
ALLOWED_DELIMITERS = {",", ";", "\t", "|"}
_HEADER_CLEAN_RE = re.compile(r"[^0-9A-Za-z_]+")


@dataclass
class ParsedUpload:
    df: pd.DataFrame
    encoding: Optional[str] = None
    delimiter: Optional[str] = None
    sheet_name: Optional[str] = None
    sheet_names: list[str] = field(default_factory=list)
    hidden_sheets: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    formula_flags: dict[str, Any] = field(default_factory=dict)
    original_filename: str = ""
    display_names: dict[str, str] = field(default_factory=dict)


def _cell_to_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if np.isnan(value):
            return ""
        if value.is_integer():
            return str(int(value))
        return repr(value)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if hasattr(value, "isoformat"):
        try:
            if hasattr(value, "hour"):
                return value.isoformat(sep=" ")
            return value.isoformat()
        except Exception:
            return str(value)
    return str(value)


def clean_headers(raw_headers: list[str], ncols: int) -> tuple[list[str], list[str]]:
    """Return canonical unique column names and display names.

    The original (trimmed) header is preserved as display name.
    """
    names: list[str] = []
    display: list[str] = []
    used: set[str] = set()
    headers = list(raw_headers) + [""] * max(0, ncols - len(raw_headers))
    for i in range(ncols):
        original = (headers[i] or "").strip()
        base = _HEADER_CLEAN_RE.sub("_", original).strip("_")
        if not base:
            base = f"column_{i + 1}"
        if base[0].isdigit():
            base = f"c_{base}"
        canonical = base
        suffix = 2
        while canonical in used:
            canonical = f"{base}_{suffix}"
            suffix += 1
        used.add(canonical)
        names.append(canonical)
        display.append(original or canonical)
    return names, display


def normalize_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Replace common missing tokens with an empty string. Values stay strings."""
    out = df.copy()
    for col in out.columns:
        series = out[col].astype(object)
        out[col] = series.map(lambda v: "" if v is None or (isinstance(v, str) and v.strip().lower() in MISSING_TOKENS) else v)
    return out.astype(object)


def scan_formula_cells(df: pd.DataFrame) -> dict[str, Any]:
    count = 0
    columns: dict[str, int] = {}
    for col in df.columns:
        col_count = 0
        for value in df[col].tolist():
            if value is None:
                continue
            if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
                continue
            text = str(value)
            if not text:
                continue
            if text[0] in FORMULA_PREFIXES:
                if text[0] in "+-" and _is_number(text):
                    continue
                col_count += 1
        if col_count:
            columns[str(col)] = col_count
            count += col_count
    return {"count": count, "columns": columns}


def _is_number(text: str) -> bool:
    try:
        float(text)
        return True
    except (TypeError, ValueError):
        return False


def _check_extension(filename: str) -> str:
    lower = (filename or "").lower().strip()
    ext = lower.rsplit(".", 1)[-1] if "." in lower else ""
    if ext in {"xls", "xlsm", "xlsb"}:
        raise AppError(
            "UNSUPPORTED_FILE",
            "Legacy or macro-enabled Excel files are not accepted. Resave the file as .xlsx and upload again.",
            415,
        )
    if ext not in ALLOWED_EXTENSIONS:
        raise AppError(
            "UNSUPPORTED_FILE",
            "Unsupported file type. Upload a CSV, TSV or XLSX file.",
            415,
            details={"allowed": sorted(ALLOWED_EXTENSIONS)},
        )
    return ext


def _sniff_encoding(content: bytes, override: Optional[str]) -> tuple[str, str]:
    candidates = [override] if override else []
    if not override:
        candidates = ["utf-8-sig", "utf-8"]
        if content[:2] in (b"\xff\xfe", b"\xfe\xff"):
            candidates.append("utf-16")
        candidates += ["cp1252", "latin-1"]
    for enc in candidates:
        try:
            text = content.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
        if "\x00" in text:
            continue
        return enc, text
    raise AppError("PARSE_FAILED", "Could not decode the file with a supported text encoding.", 400)


def _sniff_delimiter(text: str, ext: str, override: Optional[str]) -> str:
    if override and override != "auto":
        if override not in ALLOWED_DELIMITERS:
            raise AppError("VALIDATION_ERROR", "Delimiter must be one of comma, semicolon, tab or pipe.", 400)
        return override
    if ext == "tsv":
        return "\t"
    sample = text[:65536]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        if dialect.delimiter in ALLOWED_DELIMITERS:
            return dialect.delimiter
    except csv.Error:
        pass
    return ","


def _parse_delimited(
    content: bytes,
    filename: str,
    ext: str,
    *,
    encoding: Optional[str],
    delimiter: Optional[str],
) -> ParsedUpload:
    settings = get_settings()
    enc, text = _sniff_encoding(content, encoding)
    if "\x00" in text:
        raise AppError("UNSUPPORTED_FILE", "The file is not a text file.", 415)
    delim = _sniff_delimiter(text, ext, delimiter)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delim)
    raw_rows: list[list[str]] = []
    empty_rows = 0
    ragged_rows = 0
    data_rows = 0
    header: Optional[list[str]] = None
    try:
        for row in reader:
            if not row or all((cell is None or str(cell).strip() == "") for cell in row):
                empty_rows += 1
                continue
            if header is None:
                header = [str(c) for c in row]
                if len(header) > settings.max_cols:
                    raise AppError(
                        "VALIDATION_ERROR",
                        f"Dataset has more than {settings.max_cols} columns.",
                        400,
                    )
                continue
            if len(row) != len(header):
                ragged_rows += 1
                if len(row) > len(header):
                    if len(row) > settings.max_cols:
                        raise AppError("VALIDATION_ERROR", f"Dataset has more than {settings.max_cols} columns.", 400)
                    header.extend([f"column_{i + 1}" for i in range(len(header), len(row))])
                row = row + [""] * (len(header) - len(row))
            data_rows += 1
            if data_rows > settings.max_rows:
                raise AppError(
                    "VALIDATION_ERROR",
                    f"Dataset has more than {settings.max_rows:,} rows. Split it into smaller files.",
                    400,
                )
            raw_rows.append(row)
    except csv.Error as exc:
        raise AppError("PARSE_FAILED", f"Could not parse the file as delimited text: {exc}", 400)
    if header is None:
        raise AppError("PARSE_FAILED", "The file is empty.", 400)
    if not raw_rows:
        raise AppError("PARSE_FAILED", "The file has a header row but no data rows.", 400)
    width = len(header)
    raw_rows = [r[:width] + [""] * (width - len(r)) for r in raw_rows]
    warnings: list[str] = []
    if ragged_rows:
        warnings.append(f"{ragged_rows} row(s) had a different number of cells and were padded or trimmed.")
    if empty_rows:
        warnings.append(f"{empty_rows} empty row(s) were skipped.")
    if enc != "utf-8":
        warnings.append(f"File encoding was detected as {enc}.")
    names, display = clean_headers(header, width)
    df = pd.DataFrame(raw_rows, columns=names, dtype=object)
    df = normalize_missing(df)
    return ParsedUpload(
        df=df,
        encoding=enc,
        delimiter=delim,
        warnings=warnings,
        formula_flags=scan_formula_cells(df),
        original_filename=filename,
        display_names=dict(zip(names, display)),
    )


def _check_xlsx_archive(content: bytes) -> None:
    settings = get_settings()
    try:
        zf = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile:
        raise AppError("PARSE_FAILED", "The XLSX file is corrupt (not a valid archive).", 400)
    with zf:
        infos = zf.infolist()
        if len(infos) > 5000:
            raise AppError("UNSUPPORTED_FILE", "The XLSX archive has too many entries.", 415)
        total = 0
        for info in infos:
            name = info.filename
            if name.startswith("/") or ".." in name.replace("\\", "/").split("/"):
                raise AppError("UNSUPPORTED_FILE", "The XLSX archive contains unsafe paths.", 415)
            total += info.file_size
        max_bytes = settings.max_xlsx_uncompressed_mb * 1024 * 1024
        if total > max_bytes:
            raise AppError("UNSUPPORTED_FILE", "The XLSX file expands beyond the allowed size limit.", 413)
        ratio = total / max(len(content), 1)
        if ratio > settings.xlsx_max_ratio and total > 5 * 1024 * 1024:
            raise AppError("UNSUPPORTED_FILE", "The XLSX file looks like a zip bomb (compression ratio too high).", 413)


def _parse_xlsx(
    content: bytes,
    filename: str,
    *,
    sheet_name: Optional[str],
    header_row: int,
) -> ParsedUpload:
    settings = get_settings()
    if not content.startswith(b"PK\x03\x04"):
        raise AppError("UNSUPPORTED_FILE", "The file content is not a valid XLSX workbook.", 415)
    _check_xlsx_archive(content)
    try:
        from openpyxl import load_workbook
    except Exception as exc:  # pragma: no cover
        raise AppError("PARSE_FAILED", f"Excel reader is unavailable: {exc}", 500)

    warnings: list[str] = []
    try:
        wb = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    except Exception:
        raise AppError("PARSE_FAILED", "The XLSX workbook could not be opened. It may be corrupt.", 400)

    try:
        all_sheets = list(wb.sheetnames)
        hidden = [ws.title for ws in wb.worksheets if getattr(ws, "sheet_state", "visible") != "visible"]
        visible = [name for name in all_sheets if name not in hidden]
        if sheet_name:
            if sheet_name not in all_sheets:
                raise AppError("VALIDATION_ERROR", f"Worksheet '{sheet_name}' does not exist.", 400)
            chosen = sheet_name
        else:
            chosen = visible[0] if visible else all_sheets[0]
        if len(all_sheets) > 1:
            warnings.append(
                f"The workbook has {len(all_sheets)} sheets. Reading '{chosen}'. Re-upload with a sheet selection to read another sheet."
            )
        if hidden and chosen in hidden:
            warnings.append(f"Sheet '{chosen}' is hidden in the workbook.")
        if header_row < 1 or header_row > 1000:
            raise AppError("VALIDATION_ERROR", "Header row must be between 1 and 1000.", 400)

        ws = wb[chosen]
        header: Optional[list[str]] = None
        rows: list[list[str]] = []
        ragged = 0
        data_rows = 0
        for index, row in enumerate(ws.iter_rows(values_only=True), start=1):
            if index < header_row:
                continue
            values = [_cell_to_str(v) for v in row]
            if not any(v.strip() for v in values):
                continue
            if header is None:
                header = values
                while header and header[-1] == "":
                    header.pop()
                if not header:
                    raise AppError("PARSE_FAILED", "The header row is empty.", 400)
                if len(header) > settings.max_cols:
                    raise AppError("VALIDATION_ERROR", f"Dataset has more than {settings.max_cols} columns.", 400)
                continue
            trimmed = values[: len(header)]
            if any(v != "" for v in values[len(header):]):
                ragged += 1
                if len(values) > settings.max_cols:
                    raise AppError("VALIDATION_ERROR", f"Dataset has more than {settings.max_cols} columns.", 400)
                header.extend([f"column_{i + 1}" for i in range(len(header), len(values))])
                trimmed = values
            if len(trimmed) < len(header):
                trimmed = trimmed + [""] * (len(header) - len(trimmed))
            data_rows += 1
            if data_rows > settings.max_rows:
                raise AppError("VALIDATION_ERROR", f"Dataset has more than {settings.max_rows:,} rows.", 400)
            rows.append(trimmed)
    finally:
        try:
            wb.close()
        except Exception:
            pass

    if header is None or not rows:
        raise AppError("PARSE_FAILED", "The worksheet has no data rows after the header.", 400)

    # Detect merged cells and formulas with a bounded second pass.
    merged = 0
    formula_cells = 0
    try:
        wb2 = load_workbook(io.BytesIO(content), read_only=False, data_only=False, keep_links=False)
        try:
            ws2 = wb2[chosen]
            try:
                merged = len(list(ws2.merged_cells.ranges))
            except Exception:
                merged = 0
            if merged:
                warnings.append(f"{merged} merged cell range(s) detected. Only the top-left value is read.")
            limit_rows = min(ws2.max_row or 0, header_row + 500)
            limit_cols = min(ws2.max_column or 0, 100)
            for row in ws2.iter_rows(min_row=header_row, max_row=limit_rows, max_col=limit_cols):
                for cell in row:
                    val = cell.value
                    if isinstance(val, str) and val.startswith("="):
                        formula_cells += 1
        finally:
            wb2.close()
    except Exception:
        pass
    if formula_cells:
        warnings.append(
            f"{formula_cells} formula cell(s) were found in the first rows. Formulas are never evaluated; only cached values are read."
        )
    if ragged:
        warnings.append(f"{ragged} row(s) had more cells than the header and were padded.")

    width = len(header)
    names, display = clean_headers(header, width)
    df = pd.DataFrame(rows, columns=names, dtype=object)
    df = normalize_missing(df)
    return ParsedUpload(
        df=df,
        encoding=None,
        delimiter=None,
        sheet_name=chosen,
        sheet_names=all_sheets,
        hidden_sheets=hidden,
        warnings=warnings,
        formula_flags=scan_formula_cells(df),
        original_filename=filename,
        display_names=dict(zip(names, display)),
    )


def parse_upload(
    content: bytes,
    filename: str,
    *,
    sheet_name: Optional[str] = None,
    header_row: int = 1,
    encoding: Optional[str] = None,
    delimiter: Optional[str] = None,
) -> ParsedUpload:
    """Validate and parse an uploaded file according to the blueprint pipeline."""
    settings = get_settings()
    if len(content) == 0:
        raise AppError("PARSE_FAILED", "The uploaded file is empty.", 400)
    if len(content) > settings.max_upload_bytes:
        raise AppError(
            "VALIDATION_ERROR",
            f"The file exceeds the {settings.max_upload_mb} MB upload limit.",
            413,
            details={"limit_mb": settings.max_upload_mb},
        )
    ext = _check_extension(filename)
    if ext == "xlsx":
        return _parse_xlsx(content, filename, sheet_name=sheet_name, header_row=header_row)
    return _parse_delimited(content, filename, ext, encoding=encoding, delimiter=delimiter)


def inspect_workbook_sheets(content: bytes, filename: str) -> list[str]:
    """Return worksheet names for an XLSX upload (used by the sheet picker)."""
    settings = get_settings()
    ext = _check_extension(filename)
    if ext != "xlsx":
        return []
    if len(content) > settings.max_upload_bytes:
        raise AppError("VALIDATION_ERROR", f"The file exceeds the {settings.max_upload_mb} MB upload limit.", 413)
    if not content.startswith(b"PK\x03\x04"):
        raise AppError("UNSUPPORTED_FILE", "The file content is not a valid XLSX workbook.", 415)
    _check_xlsx_archive(content)
    from openpyxl import load_workbook

    try:
        wb = load_workbook(io.BytesIO(content), read_only=True, read_only_workbook=True) if False else load_workbook(
            io.BytesIO(content), read_only=True
        )
        try:
            return list(wb.sheetnames)
        finally:
            wb.close()
    except AppError:
        raise
    except Exception:
        raise AppError("PARSE_FAILED", "The XLSX workbook could not be opened.", 400)


# --------------------------------------------------------------------------- #
# Canonical storage and typed loading
# --------------------------------------------------------------------------- #
def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8")


def read_csv_strings(content: bytes) -> pd.DataFrame:
    """Read a canonical CSV as string cells (missing values become NaN)."""
    text = content.decode("utf-8")
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, na_filter=False)
    df = df.astype(object)
    for col in df.columns:
        df[col] = df[col].map(lambda v: np.nan if v == "" else v)
    return df


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def typed_dataframe(raw_df: pd.DataFrame, schema: dict[str, Any]) -> pd.DataFrame:
    """Convert string cells to ML-ready typed columns using the stored schema."""
    df = pd.DataFrame(index=raw_df.index)
    for col_schema in schema.get("columns", []):
        name = col_schema["name"]
        if name not in raw_df.columns:
            continue
        series = raw_df[name]
        dtype = col_schema.get("dtype", "text")
        if dtype in ("integer", "number"):
            numeric = pd.to_numeric(series, errors="coerce")
            if dtype == "integer" and not numeric.isna().any():
                try:
                    if np.all(np.abs(numeric.to_numpy(dtype=float) - np.round(numeric.to_numpy(dtype=float))) < 1e-9):
                        numeric = numeric.round().astype("int64")
                except Exception:
                    pass
            df[name] = numeric
        elif dtype == "boolean":
            mapping = {
                "true": True,
                "false": False,
                "yes": True,
                "no": False,
                "1": True,
                "0": False,
            }
            df[name] = series.map(lambda v: np.nan if pd.isna(v) else mapping.get(str(v).strip().lower(), np.nan))
        elif dtype == "datetime":
            try:
                df[name] = pd.to_datetime(
                    series, errors="coerce", format="mixed", dayfirst=bool(col_schema.get("dayfirst", False))
                )
            except Exception:
                df[name] = pd.to_datetime(series, errors="coerce")
        else:
            df[name] = series.astype(object).where(series.notna(), np.nan)
    # Keep any extra columns as strings.
    for col in raw_df.columns:
        if col not in df.columns:
            df[col] = raw_df[col].astype(object).where(raw_df[col].notna(), np.nan)
    return df


def escape_spreadsheet_cell(value: Any) -> Any:
    """Neutralize formula injection in exported text cells (blueprint 14.1)."""
    if isinstance(value, str) and value and value[0] in FORMULA_PREFIXES:
        return "'" + value
    return value


def escape_row(values: list[Any]) -> list[Any]:
    return [escape_spreadsheet_cell(v) for v in values]
