"""Bilingual multiset checks for scientific facts and citations."""

from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re

from ._io import AuditInputError, read_document

_UNSIGNED = r"(?:[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
_NUMBER = rf"[+-]?{_UNSIGNED}(?:[eE][+-]?[0-9]+)?"
_STANDALONE = re.compile(rf"(?<![A-Za-z0-9_.])(?P<number>{_NUMBER})(?![0-9_]|\.[0-9])")
_SCIENCE = re.compile(rf"(?<![A-Za-z0-9_.])(?:(?P<mantissa>[+-]?{_UNSIGNED})\s*[×*]\s*)?"
                      r"10\s*\^\s*(?P<exponent>[+-]?[0-9]+)(?![0-9_]|\.[0-9])")
_SUPERSCRIPT_EXPONENT = re.compile(r"(?<=10)[⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+")
_SUPERSCRIPTS = str.maketrans("⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "+-0123456789")
_WIDE = str.maketrans("０１２３４５６７８９−＋－，．＜＞＝％（）［］；：～", "0123456789-+-,.<>=%()[];:~")
_COMPARISON = r"(?:<=|>=|[<=>≤≥])"
_STATISTIC = re.compile(rf"(?<![A-Za-z0-9_])(?P<stat>auc|r\s*(?:²|\^\s*2)|[pqrρβ])\s*"
                        rf"(?P<op>{_COMPARISON})\s*(?P<value>{_NUMBER})(?![0-9_]|\.[0-9])", re.IGNORECASE)
_PLUS_MINUS = re.compile(rf"(?<![A-Za-z0-9_.])({_NUMBER})\s*±\s*({_NUMBER})(?![0-9_]|\.[0-9])")
_INTERVAL = re.compile(
    rf"(?:(?P<level>{_UNSIGNED})\s*%\s*)?(?:(?i:confidence\s+interval|C\.?I\.?)|置信区间)"
    rf"\s*[:=]?\s*[\[(]?\s*(?P<lo>{_NUMBER})\s*(?:,|;|\bto\b|[–—~-]|至|到)\s*"
    rf"(?P<hi>{_NUMBER})(?![0-9_]|\.[0-9])", re.IGNORECASE,
)
_UNIT_RULES = (
    ("Mg ha⁻¹ yr⁻¹", r"Mg\s+ha\s*(?:⁻¹|\^?\s*-1)\s+(?:yr|year)\s*(?:⁻¹|\^?\s*-1)"),
    ("ms/word", r"ms\s*/\s*word"),
    ("percentage point", r"percentage[ -]+points?|pp|个?百分点"),
    ("km²", r"km\s*(?:²|\^\s*2|2)|平方公里|平方千米"),
    ("m²", r"m\s*(?:²|\^\s*2|2)|平方米"),
    ("ha", r"ha|公顷"), ("km", r"km|公里|千米"), ("m", r"m|米"),
    ("°C", r"°\s*C|℃|摄氏度"), ("%", r"%|percent"), ("‰", r"‰"),
    ("亿元", r"亿元"), ("万元", r"万元"), ("亿公顷", r"亿公顷"), ("万公顷", r"万公顷"),
    ("亿", r"亿"), ("万", r"万"), ("元", r"元"),
    ("Mg", r"Mg"), ("kg", r"kg|千克|公斤"), ("g", r"g|克"),
    ("ms", r"ms|毫秒"), ("s", r"s|秒"), ("h", r"hours?|hrs?|h|小时"),
)
_UNITS = re.compile(r"\s*(?:" + "|".join(f"(?P<u{i}>{pattern})" for i, (_, pattern) in enumerate(_UNIT_RULES))
                    + r")(?![A-Za-z0-9_^²⁻])")
_PREFIX_UNIT = re.compile(rf"(百分之|千分之)\s*({_NUMBER})(?![0-9_]|\.[0-9])")
_BRACKET_CITATION = re.compile(r"\[\s*[0-9]+(?:\s*(?:[-–—,;])\s*[0-9]+)*\s*\]")
_CITATION_YEAR = re.compile(r"(?P<year>(?:1[5-9]|20|21)[0-9]{2}[a-z]?)(?![A-Za-z0-9])", re.IGNORECASE)
_CITATION_AUTHORS = r"(?:[A-ZÀ-ÖØ-Þ\u3400-\u9fff][^\W\d_]*(?:[-’'][^\W\d_]+)*)(?:\s+(?:[^\W\d_]+(?:[-’'][^\W\d_]+)*|&|and|al\.))*"
_PAREN_CITATION = re.compile(rf"^\s*(?P<authors>{_CITATION_AUTHORS})(?:\s*,\s*|\s+){_CITATION_YEAR.pattern}")
_NARRATIVE_CITATION = re.compile(rf"(?<![\w])(?P<authors>(?:[A-ZÀ-ÖØ-Þ][^\W\d_]*(?:[-’'][^\W\d_]+)*"
                                 r"(?:\s+et\s+al\.|\s+(?:&|and)\s+[A-ZÀ-ÖØ-Þ][^\W\d_]*)?|[\u3400-\u9fff]{2,6}等))"
                                 rf"\s*\(\s*{_CITATION_YEAR.pattern}\s*\)")


def normalize_text(text):
    """Unify typographic and common TeX spellings of scientific operators."""
    text = text.translate(_WIDE).replace("\u00a0", " ").replace("\u202f", " ")
    text = text.replace("`", "").replace("**", "").replace("__", "")
    text = re.sub(r"\\(?:leqslant|leq|le)\b", "≤", text)
    text = re.sub(r"\\(?:geqslant|geq|ge)\b", "≥", text)
    for command, value in {"lt": "<", "gt": ">", "pm": "±", "rho": "ρ", "beta": "β",
                           "times": "×", "cdot": "×", "degree": "°"}.items():
        text = re.sub(rf"\\{command}\b", value, text)
    text = re.sub(r"\^\{([+-]?[0-9]+)\}", r"^\1", text)
    text = re.sub(r"\\(?:num|mathrm|text|textbf|emph|textit)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\SI\{([^{}]*)\}\{([^{}]*)\}", r"\1 \2", text)
    text = re.sub(r"\\(?:dfrac|tfrac|frac)\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", text)
    text = re.sub(r"\\(?:left|right)\b", "", text)
    text = re.sub(r"\\([%(),;!\[\] ])", lambda match: "%" if match[1] == "%" else " ", text)
    text = re.sub(r"(?<![A-Za-z0-9])[rR]\s*\^\s*2\b", "R²", text)
    text = re.sub(r"(?<![A-Za-z])(km|m)\s*\^\s*2(?![0-9])", r"\1²", text)
    text = re.sub(r"(?<![A-Za-z])(ha|yr|year)\s*\^?\s*-1(?![0-9.])", r"\1⁻¹", text)
    text = re.sub(r"\[[0-9,;\s–—-]+\]", lambda match: match[0].replace("--", "–"), text)
    text = text.replace("$", "")
    text = _SUPERSCRIPT_EXPONENT.sub(lambda match: "^" + match[0].translate(_SUPERSCRIPTS), text)
    return _SCIENCE.sub(lambda match: f"{match['mantissa'] or '1'}e{match['exponent']}", text)


def author_year_citations(text):
    """Return normalized author text and year from parenthetical and narrative citations."""
    text = text.translate(_WIDE)
    citations = []
    for group in re.finditer(r"\(([^()\r\n]+)\)", text):
        for part in group[1].split(";"):
            match = _PAREN_CITATION.match(part)
            if match:
                citations.append((match["authors"], match["year"].lower()))
    citations.extend((match["authors"], match["year"].lower()) for match in _NARRATIVE_CITATION.finditer(text))
    return [(" ".join(re.sub(r"\band\b", "&", author.casefold()).split()), year) for author, year in citations]


def _decimal(token):
    try:
        return Decimal(token.replace(",", ""))
    except InvalidOperation as exc:
        raise AuditInputError(f"unsupported decimal literal: {token}") from exc


def extract_facts(text):
    """Return a Counter of exact typed tokens for each conservation check."""
    text = normalize_text(text)
    facts = {name: Counter() for name in (
        "numbers", "negative_numbers", "statistical_relations", "confidence_intervals", "plus_minus",
        "bound_units", "bracket_citations", "author_year_citations",
    )}
    intervals = list(_INTERVAL.finditer(text))
    # The comma between identified CI endpoints separates values, even without spaces.
    for interval in reversed(intervals):
        lo_end, hi_start = interval.end("lo"), interval.start("hi")
        text = text[:lo_end] + " " * (hi_start - lo_end) + text[hi_start:]
    for match in _STANDALONE.finditer(text):
        value = _decimal(match["number"])
        facts["numbers"][value] += 1
        if value.is_signed():
            facts["negative_numbers"][value] += 1
        unit = _UNITS.match(text, match.end())
        if unit:
            facts["bound_units"][(value, _UNIT_RULES[int(unit.lastgroup[1:])][0])] += 1
    for match in _PREFIX_UNIT.finditer(text):
        facts["bound_units"][(_decimal(match[2]), "%" if match[1] == "百分之" else "‰")] += 1
    for match in _STATISTIC.finditer(text):
        stat = re.sub(r"\s+", "", match["stat"].casefold())
        op = match["op"].replace("≤", "<=").replace("≥", ">=")
        facts["statistical_relations"][(stat, op, _decimal(match["value"]))] += 1
    for match in intervals:
        level = _decimal(match["level"]) if match["level"] else None
        facts["confidence_intervals"][(level, _decimal(match["lo"]), _decimal(match["hi"]))] += 1
    for match in _PLUS_MINUS.finditer(text):
        facts["plus_minus"][(_decimal(match[1]), _decimal(match[2]))] += 1
    for match in _BRACKET_CITATION.finditer(text):
        token = re.sub(r"\s+", "", match[0]).translate(str.maketrans("–—;", "--,"))
        facts["bracket_citations"][token] += 1
    facts["author_year_citations"].update(author_year_citations(text))
    return facts


def _show_counter(counter):
    def display(value):
        return str(value) if isinstance(value, Decimal) else value

    return [{"value": [display(item) for item in value] if isinstance(value, tuple) else display(value),
             "count": count} for value, count in sorted(counter.items(), key=lambda item: str(item[0]))]


def compare_texts(source, candidate, *, subset_mode=False):
    """Compare facts in strings, requiring equality or candidate multiset containment."""
    original, edited = extract_facts(source), extract_facts(candidate)
    checks = {}
    for category, source_items in original.items():
        candidate_items = edited[category]
        added = candidate_items - source_items
        missing = source_items - candidate_items
        name = "negative_sign_integrity" if category == "negative_numbers" else category
        checks[name] = {
            "passed": not added and (subset_mode or not missing),
            "source_count": sum(source_items.values()), "candidate_count": sum(candidate_items.values()),
            "added": _show_counter(added), "missing": _show_counter(missing),
        }
    # Signed removals matter in subset mode when the candidate requests positives
    # that exist in the source only as signed zeros (Decimal equality merges them).
    source_positive = original["numbers"] - original["negative_numbers"]
    candidate_positive = edited["numbers"] - edited["negative_numbers"]
    added_nonnegative = candidate_positive - source_positive
    sign_check = checks["negative_sign_integrity"]
    sign_check["added_nonnegative"] = _show_counter(added_nonnegative)
    sign_check["passed"] = sign_check["passed"] and not added_nonnegative
    return {"passed": all(check["passed"] for check in checks.values()),
            "mode": "subset" if subset_mode else "strict", "checks": checks}


def audit_gate0(source, candidate, *, subset_mode=False):
    """Audit two UTF-8 text, Markdown, LaTeX, or DOCX files."""
    for path in (source, candidate):
        if Path(path).suffix.lower() not in {".txt", ".md", ".tex", ".docx"}:
            raise AuditInputError(f"unsupported Gate-0 format: {Path(path).suffix}")
    return compare_texts(read_document(source), read_document(candidate), subset_mode=subset_mode)
