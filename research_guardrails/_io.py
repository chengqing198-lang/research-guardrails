"""Shared input errors, document extraction, and atomic JSON output."""

import json
import os
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile


class AuditInputError(ValueError):
    """The audit could not run with the supplied inputs."""


def calendar_years(values, name):
    """Convert numeric years or UTC ISO dates to fractional calendar years."""
    import numpy as np
    import pandas as pd

    # String conversion also prevents datetime64 columns being read as epoch ticks.
    strings = values.astype("string")
    years = pd.to_numeric(strings, errors="coerce").astype(float)
    dates = years.isna() & strings.notna()
    if dates.any():
        parsed = pd.to_datetime(strings[dates], format="ISO8601", errors="coerce", utc=True)
        if parsed.isna().any():
            raise AuditInputError(f"invalid year or ISO timestamp in {name}")
        start = pd.to_datetime(parsed.dt.year.astype(str) + "-01-01", utc=True)
        days = np.where(parsed.dt.is_leap_year, 366, 365)
        years.loc[dates] = parsed.dt.year + (parsed - start) / pd.Timedelta(days=1) / days
    if np.isinf(years).any():
        raise AuditInputError(f"non-finite year in {name}")
    return years


def read_document(path):
    path = Path(path)
    if path.suffix.lower() in {".txt", ".md", ".tex", ".bib", ".json"}:
        return path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() != ".docx":
        raise AuditInputError(f"unsupported document format: {path.suffix}")

    try:
        with ZipFile(path) as archive:
            root = ET.fromstring(archive.read("word/document.xml"))
    except (BadZipFile, ET.ParseError, KeyError) as exc:
        raise AuditInputError(f"invalid .docx document: {path}") from exc

    if root.tag.startswith("{http://purl.oclc.org/ooxml/"):
        word = "{http://purl.oclc.org/ooxml/wordprocessingml/main}"
        math = "{http://purl.oclc.org/ooxml/officeDocument/math}"
    else:
        word = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        math = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"

    def render(element):
        if element.tag in {word + "t", math + "t"}:
            return element.text or ""
        if element.tag in {word + "tab", word + "br", word + "cr"}:
            return " "
        if element.tag in {math + "sSup", math + "f"}:
            properties = ("e", "sup") if element.tag == math + "sSup" else ("num", "den")
            left, right = (element.find(math + name) for name in properties)
            if left is not None and right is not None:
                base, modifier = render(left), render(right)
                return f"{base}^{{{modifier}}}" if element.tag == math + "sSup" else f"{base}/{modifier}"
        text = "".join(render(child) for child in element if child.tag != word + "p")
        style = element.find(f"{word}rPr/{word}vertAlign") if element.tag == word + "r" else None
        if style is not None and style.get(word + "val") == "superscript":
            return f"^{{{text}}}"
        return text

    return "\n".join(render(paragraph) for paragraph in root.iter(word + "p"))


def distinct_output(path, inputs):
    """Reject output paths that alias input files, including hard links."""
    output = Path(path)
    for item in inputs:
        if item is None:
            continue
        source = Path(item)
        if output.resolve() == source.resolve() or (
            output.exists() and source.exists() and output.samefile(source)
        ):
            raise AuditInputError(f"output aliases an input: {output}")


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)


def write_json(path, value):
    path = Path(path)
    payload = json_text(value) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
