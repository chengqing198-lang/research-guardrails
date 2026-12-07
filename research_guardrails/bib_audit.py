"""DOI resolution, BibTeX parsing, and manuscript citation parity."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from ._io import AuditInputError, distinct_output, read_document, write_json
from .gate0 import author_year_citations

_DOI_PREFIX = r"10\.[0-9]{4,}(?:\.[0-9]+)*/"
_RESOLVER = r"https?://(?:dx\.)?doi\.org/"
_DOI = re.compile(_DOI_PREFIX + r"[^\s\x00-\x1f\x7f]+", re.IGNORECASE)
_TEXT_DOI = re.compile(rf"(?<![\w.])(?:{_RESOLVER}|doi:\s*)?{_DOI_PREFIX}[^\s\[\]{{}}\"`]*", re.IGNORECASE)
_DATACITE = re.compile(r"^10\.(?:5281/zenodo\.|5061/dryad\.|6084/m9\.figshare\.|48550/arxiv\.|7910/dvn/)")
_ENTRY = re.compile(r"@([A-Za-z][A-Za-z0-9_-]*)")
_FIELD = re.compile(r"[\w-]+\s*=\s*")
_ATOM = re.compile(r"[^\s,=#{}()\"]+")
_YEAR = re.compile(r"^\s*([0-9]{4})(?![0-9])")
_CITE_ARGUMENT = r"\s*(?:\[[^\]]*\]\s*)*\{([^{}]*)\}"
_LATEX_CITE = re.compile(r"\\(?P<command>cite[tp]s?|cite(?:alt|alp|author|yearpar|year|url|num|field|title|s)?|"
                         r"(?:paren|text|foot|smart|auto|super|full)cites?|nocite)\*?" + _CITE_ARGUMENT, re.IGNORECASE)
_MORE_CITATIONS = re.compile(_CITE_ARGUMENT)
_PANDOC_CITE = re.compile(r"(?<![\w@])@([\w][\w:.#$%&+?<>~/\-]*[\w/]|[\w])")
_AGENCIES = {"crossref": "https://api.crossref.org/works/", "datacite": "https://api.datacite.org/dois/",
             "handle": "https://doi.org/api/handles/"}


def normalize_doi(value):
    """Remove resolver URLs and citation punctuation while preserving balanced suffixes."""
    value = value.strip().strip('`"\'').strip()
    if value.startswith("<"):
        value = value[1:]
    if value.startswith("(") or value.startswith("["):
        value = value[1:]
    value = re.sub(r"^doi:\s*", "", value, flags=re.IGNORECASE)
    if re.match(_RESOLVER, value, flags=re.IGNORECASE):
        value = unquote(urlsplit(value).path[1:])
    while value:
        cleaned = value.rstrip(".,;:!?\"'`")
        for left, right in ("()", "[]", "{}", "<>"):
            if cleaned.endswith(right) and cleaned.count(right) > cleaned.count(left):
                cleaned = cleaned[:-1]
        if value == cleaned:
            break
        value = cleaned
    return value.lower()


@dataclass(frozen=True)
class _Entry:
    key: str
    fields: dict


def _skip(text, position):
    while position < len(text):
        if text[position].isspace():
            position += 1
        elif text[position] == "%":
            newline = text.find("\n", position)
            position = len(text) if newline < 0 else newline + 1
        else:
            break
    return position


def _delimited(text, start, *, entry=False):
    opener = text[start]
    closer = {"{": "}", "(": ")", '"': '"'}[opener]
    braces = 0
    quoted = False
    pos = start + 1
    while pos < len(text):
        char = text[pos]
        if char == "\\":
            pos += 2
            continue
        if braces == 0 and quoted is False and char == closer:
            return text[start + 1:pos], pos + 1
        if char == "{" or (char == "}" and braces):
            braces += 1 if char == "{" else -1
        elif entry and braces == 0 and char == '"':
            quoted = not quoted
        elif entry and braces == 0 and not quoted and char == "%":
            pos = _skip(text, pos)
            continue
        pos += 1
    raise AuditInputError(f"unterminated BibTeX value or entry near character {start + 1}")


def _field_value(text, start, macros):
    parts = []
    while True:
        start = _skip(text, start)
        if start >= len(text):
            raise AuditInputError("missing BibTeX field value")
        if text[start] in '{"':
            value, start = _delimited(text, start)
            parts.append(value)
        else:
            match = _ATOM.match(text, start)
            if match is None:
                raise AuditInputError(f"invalid BibTeX value near {text[start:start + 25]!r}")
            parts.append(macros.get(match[0].casefold(), match[0]))
            start = match.end()
        end = _skip(text, start)
        if end == len(text) or text[end] != "#":
            return "".join(parts), end
        start = end + 1


def _fields(body, macros, key):
    position = _skip(body, 0)
    fields = {}
    while position < len(body):
        match = _FIELD.match(body, position)
        if match is None:
            raise AuditInputError(f"invalid BibTeX field in {key}: {body[position:position + 32]!r}")
        field = match[0].split("=", 1)[0].strip().casefold()
        if field in fields:
            raise AuditInputError(f"duplicate BibTeX field {field!r} in {key}")
        fields[field], position = _field_value(body, match.end(), macros)
        if position == len(body):
            break
        if body[position] != ",":
            raise AuditInputError(f"missing BibTeX field separator in {key}")
        position = _skip(body, position + 1)
    return fields


def parse_bibtex(text):
    """Read BibTeX entries, nested braced/quoted fields, and string concatenation."""
    entries = []
    macros = {}
    position = 0
    while (match := _ENTRY.search(text, position)) is not None:
        line_start = text.rfind("\n", position, match.start()) + 1
        if text[max(position, line_start):match.start()].lstrip().startswith("%"):
            position = _skip(text, max(position, line_start))
            continue
        kind = match[1].casefold()
        position = _skip(text, match.end())
        if position == len(text) or text[position] not in "{(":
            raise AuditInputError(f"expected a BibTeX entry delimiter after {match[0]}")
        body, position = _delimited(text, position, entry=True)
        if kind in {"comment", "preamble"}:
            continue
        if kind == "string":
            macros.update(_fields(body, macros, "@string"))
            continue
        key, _, contents = body.partition(",")
        key = key.strip()
        if not key or re.search(r"\s|[{}()=\"]", key):
            raise AuditInputError(f"invalid BibTeX citation key: {key!r}")
        entries.append(_Entry(key, _fields(contents, macros, key)))
    if not entries:
        raise AuditInputError("no BibTeX entries found")
    return entries


def _text_dois(text):
    previous = None
    for match in _TEXT_DOI.finditer(text):
        if (previous is None or text[previous.end():match.start()] != "](" or
                normalize_doi(previous[0]) != normalize_doi(match[0])):
            yield match[0]
        previous = match


def _json_dois(value, explicit=False):
    if isinstance(value, dict):
        identifiers = {normalize_doi(item) for key, item in value.items()
                       if key.casefold() == "doi" and isinstance(item, str)}
        for key, item in value.items():
            field = key.casefold()
            if field in {"url", "link"} and isinstance(item, str) and normalize_doi(item) in identifiers:
                continue
            yield from _json_dois(item, field in {"doi", "dois"})
    elif isinstance(value, list):
        for item in value:
            yield from _json_dois(item, explicit)
    elif isinstance(value, str):
        if explicit:
            yield value
        else:
            yield from _text_dois(value)
    elif explicit and value is not None:
        raise AuditInputError("DOI fields in JSON must contain strings")


def _surname(author):
    # Scan past protected braces before splitting the BibTeX author list.
    depth = 0
    for match in re.finditer(r"[{}]|\s+and\s+", author, re.IGNORECASE):
        if match[0] in "{}":
            depth += 1 if match[0] == "{" else -1
        elif depth == 0:
            author = author[:match.start()]
            break
    author = re.sub(r"\\(?:[\"'`^~=.]|[vHcku]\s*)", "", author)
    author = re.sub(r"\\(ss|ae|oe|o|l)\b", r"\1", author)
    protected_name = author.strip().startswith("{") and author.strip().endswith("}")
    author = author.replace("{", "").replace("}", "").strip()
    if "," in author:
        return author.split(",", 1)[0].strip()
    if protected_name:
        return author
    words = author.split()
    start = len(words) - 1
    while start > 0 and words[start - 1] in {"de", "del", "da", "di", "la", "le", "van", "von", "den", "der", "ten", "bin"}:
        start -= 1
    return " ".join(words[max(0, start):])


def _clean_name(name):
    normalized = unicodedata.normalize("NFKD", name.casefold())
    return "".join(char for char in normalized if char.isalpha())


def _entry_year(entry):
    value = entry.fields.get("year") or entry.fields.get("date", "")
    match = _YEAR.match(value.replace("{", "").replace("}", ""))
    return int(match[1]) if match else None


def _citation_identity(authors, year):
    first = re.split(r"\s+(?:et\s+al\.|&)|等$", authors, maxsplit=1)[0]
    return _clean_name(first), int(year[:4])


def _citation_parity(text, entries, suffix):
    if suffix == ".tex":
        text = re.sub(r"(?<!\\)%[^\r\n]*", "", text)
    known = {entry.key for entry in entries}
    requested = set()
    include_all = False
    for match in _LATEX_CITE.finditer(text):
        command = match["command"].lower()
        keys = {item.strip() for item in match[2].split(",") if item.strip()}
        if command.endswith("s"):
            position = match.end()
            while (extra := _MORE_CITATIONS.match(text, position)) is not None:
                keys.update(item.strip() for item in extra[1].split(",") if item.strip())
                position = extra.end()
        include_all |= "*" in keys and command == "nocite"
        requested.update(keys - {"*"})
    if suffix != ".tex":
        requested.update(match[1] for match in _PANDOC_CITE.finditer(text))
    used = known if include_all else known & requested
    author_index = defaultdict(set)
    for entry in entries:
        surname, year = _clean_name(_surname(entry.fields.get("author", ""))), _entry_year(entry)
        if surname and year:
            author_index[(surname, year)].add(entry.key)
    missing_author_year = set()
    ambiguous_author_year = set()
    for authors, year in author_year_citations(text):
        identity = _citation_identity(authors, year)
        matches = author_index.get(identity, set())
        if not matches:
            missing_author_year.add(f"{authors}, {year}")
        elif len(matches) == 1:
            used.update(matches)
        elif len(used & matches) != 1:
            ambiguous_author_year.add(f"{authors}, {year}")
    return {"missing_keys": sorted(requested - known), "uncited_keys": sorted(known - used),
            "missing_author_year": sorted(missing_author_year), "ambiguous_author_year": sorted(ambiguous_author_year)}


def _request_json(url, timeout):
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "research-guardrails/1.0.0"})
    errors = []
    for label, opener in (("direct", build_opener(ProxyHandler({}))), ("system", build_opener())):
        try:
            with opener.open(request, timeout=timeout) as response:
                payload = json.load(response)
            if not isinstance(payload, dict):
                raise ValueError("expected a JSON object")
            return payload, errors
        except HTTPError as error:
            if error.code in {404, 410}:
                return None, errors
            errors.append(f"{label}: HTTP {error.code}")
            if error.code in {429, 503}:
                # Respect registry throttling and move on to the next resolver.
                break
        except (URLError, OSError, ValueError) as error:
            errors.append(f"{label}: {error}")
    return None, errors


def _registry_metadata(agency, payload, doi):
    if agency == "crossref":
        work = payload["message"]
        identity = work["DOI"]
        years = []
        for field in ("published", "published-online", "published-print", "issued"):
            parts = work.get(field, {}).get("date-parts", [])
            if parts and parts[0]:
                years.append(parts[0][0])
        authors = work.get("author") or [{}]
        surname = authors[0].get("family") or authors[0].get("name", "")
    elif agency == "datacite":
        data = payload["data"]
        work = data["attributes"]
        identity = work.get("doi") or data["id"]
        years = [work.get("publicationYear")]
        creators = work.get("creators") or [{}]
        surname = creators[0].get("familyName") or _surname(creators[0].get("name") or "")
    else:
        if payload["responseCode"] != 1:
            return None
        identity = payload["handle"]
        years, surname = [], ""
    if normalize_doi(identity) != doi:
        raise ValueError("registry returned a different DOI")
    return {"status": "verified", "registry": agency,
            "years": sorted({int(y) for y in years if y is not None}), "first_author_surname": surname}


def resolve_doi(doi, *, timeout=15):
    """Resolve a DOI with bibliographic registries before the Handle fallback."""
    doi = normalize_doi(doi)
    if not _DOI.fullmatch(doi) or not doi.isprintable():
        raise AuditInputError(f"invalid DOI: {doi!r}")
    if not 0 < timeout <= 60:
        raise AuditInputError("DOI timeout must be greater than zero and at most 60 seconds")
    agencies = ("datacite", "crossref", "handle") if _DATACITE.match(doi) else ("crossref", "datacite", "handle")
    errors = {}
    handle_not_found = False
    for agency in agencies:
        payload, failures = _request_json(_AGENCIES[agency] + quote(doi, safe="/"), timeout)
        if failures:
            errors[agency] = failures
        if payload is None:
            if agency == "handle" and not failures:
                handle_not_found = True
            continue
        try:
            record = _registry_metadata(agency, payload, doi)
        except (KeyError, TypeError, AttributeError, ValueError, IndexError) as exc:
            errors.setdefault(agency, []).append(f"invalid metadata: {exc}")
            continue
        if record is not None:
            return record
        if agency == "handle":
            handle_not_found = payload["responseCode"] in {100, 200}
    return {"status": "unresolved" if handle_not_found else "lookup_error", "errors": errors}


def _metadata_issues(doi, entry, metadata):
    issues = []
    year = _entry_year(entry)
    raw_author = _surname(entry.fields.get("author", ""))
    author = _clean_name(raw_author)
    registry_years = metadata["years"]
    raw_registry_author = metadata["first_author_surname"]
    registry_author = _clean_name(raw_registry_author)
    if year is not None:
        if not registry_years:
            issues.append({"kind": "year_unavailable", "bib_year": year})
        elif all(abs(year - registered) > 1 for registered in registry_years):
            issues.append({"kind": "year_mismatch", "bib_year": year, "registry_years": registry_years})
    if author:
        if not registry_author:
            issues.append({"kind": "author_unavailable", "bib_surname": raw_author})
        elif author != registry_author:
            similarity = SequenceMatcher(None, author, registry_author, autojunk=False).ratio()
            if min(len(author), len(registry_author)) < 5 or similarity < 0.80:
                issues.append({"kind": "author_mismatch", "bib_surname": raw_author,
                               "registry_surname": raw_registry_author, "similarity": similarity})
    return [{"doi": doi, "key": entry.key, **issue} for issue in issues]


def _read_cache(path):
    if path is None or not Path(path).exists():
        return {}
    cache = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(cache, dict) or cache.get("schema_version") != 1 or not isinstance(cache.get("dois"), dict):
        raise AuditInputError("expected a research-guardrails DOI cache with schema_version 1")
    for doi, record in cache["dois"].items():
        if (not isinstance(record, dict) or record.get("status") != "verified"
                or record.get("registry") not in _AGENCIES or not isinstance(record.get("years"), list)
                or not all(type(year) is int for year in record["years"])
                or not isinstance(record.get("first_author_surname"), str)):
            raise AuditInputError(f"invalid cached DOI metadata: {doi}")
    return cache["dois"]


def audit_bibliography(input_path=None, *, dois=(), manuscript=None, offline=False, cache=None):
    """Audit DOI syntax, duplicates, optional parity, and live bibliographic metadata."""
    entries = []
    raw_dois = [(doi, None) for doi in dois]
    suffix = Path(input_path).suffix.lower() if input_path is not None else ""
    if manuscript is not None and suffix != ".bib":
        raise AuditInputError("a manuscript citation cross-check requires .bib input")
    if manuscript is not None and Path(manuscript).suffix.lower() not in {".txt", ".md", ".tex", ".docx"}:
        raise AuditInputError("manuscript must be a text, Markdown, LaTeX, or DOCX document")
    if cache is not None and not offline:
        distinct_output(cache, (input_path, manuscript))
    if input_path is not None:
        if suffix not in {".bib", ".md", ".tex", ".json", ".docx"}:
            raise AuditInputError(f"unsupported bibliography format: {suffix}")
        text = read_document(input_path)
        if suffix == ".bib":
            entries = parse_bibtex(text)
            raw_dois.extend((entry.fields["doi"], entry) for entry in entries if "doi" in entry.fields)
            for entry in entries:
                url = entry.fields.get("url", "").strip()
                if "doi" not in entry.fields and re.match(_RESOLVER, url, re.IGNORECASE):
                    raw_dois.append((url, entry))
        elif suffix == ".json":
            payload = json.loads(text)
            values = _json_dois(payload, isinstance(payload, str) or (
                isinstance(payload, list) and all(isinstance(item, str) for item in payload)
            ))
            raw_dois.extend((value, None) for value in values)
        else:
            raw_dois.extend((value, None) for value in _text_dois(text))
    if not raw_dois and not entries:
        raise AuditInputError("no DOIs or BibTeX entries found")

    by_doi = defaultdict(list)
    invalid = []
    for raw, entry in raw_dois:
        doi = normalize_doi(raw)
        if _DOI.fullmatch(doi) and doi.isprintable():
            by_doi[doi].append(entry)
        else:
            invalid.append({"value": raw, "key": entry.key if entry else None})
    key_counts = Counter(entry.key for entry in entries)
    duplicate_keys = {key: count for key, count in sorted(key_counts.items()) if count > 1}
    duplicates = {doi: len(by_doi[doi]) for doi in sorted(by_doi) if len(by_doi[doi]) > 1}
    parity = (_citation_parity(read_document(manuscript), entries, Path(manuscript).suffix.lower())
              if manuscript is not None else None)

    metadata_issues, resolution = [], {}
    if not offline:
        saved = _read_cache(cache)
        updated = False
        for doi in sorted(by_doi):
            cached = doi in saved
            record = saved[doi] if cached else resolve_doi(doi)
            resolution[doi] = {**record, "cached": cached}
            if record["status"] == "verified":
                if not cached:
                    saved[doi] = record
                    updated = True
                for entry in by_doi[doi]:
                    if entry is not None:
                        metadata_issues.extend(_metadata_issues(doi, entry, record))
        if cache is not None and updated:
            write_json(cache, {"schema_version": 1, "dois": dict(sorted(saved.items()))})
    failed_lookups = [doi for doi, result in resolution.items() if result["status"] != "verified"]
    return {
        "passed": not (invalid or duplicates or duplicate_keys or metadata_issues or failed_lookups
                       or (parity is not None and any(parity.values()))),
        "offline": offline, "dois": sorted(by_doi), "n_entries": len(entries), "invalid_dois": invalid,
        "duplicate_dois": duplicates, "duplicate_keys": duplicate_keys, "citation_parity": parity,
        "resolution": resolution, "failed_lookups": failed_lookups, "metadata_issues": metadata_issues,
    }
