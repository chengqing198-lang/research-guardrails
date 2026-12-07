import io
import json
from urllib.error import URLError
from urllib.request import ProxyHandler

import pytest

from research_guardrails import bib_audit
from research_guardrails._io import AuditInputError


def _bib(tmp_path, text):
    path = tmp_path / "refs.bib"
    path.write_text(text, encoding="utf-8")
    return path


def _metadata(doi, year=2025, surname="García"):
    return {"message": {"DOI": doi, "issued": {"date-parts": [[year]]}, "author": [{"family": surname}]}}


@pytest.mark.parametrize("raw,expected", [
    ("https://doi.org/10.1234/AbC.,", "10.1234/abc"),
    ("(https://dx.doi.org/10.1234/A%28B%29).", "10.1234/a(b)"),
    ("doi:10.1002/(SICI)123<456::AID>7;", "10.1002/(sici)123<456::aid>7"),
])
def test_normalize_doi_preserves_balanced_suffixes(raw, expected):
    assert bib_audit.normalize_doi(raw) == expected


def test_offline_duplicate_bib_dois_and_invalid_doi(tmp_path, monkeypatch):
    path = _bib(tmp_path, """@article{a, doi={https://doi.org/10.1234/Thing.}}
        @article{b, doi="10.1234/THING"}
        @misc{b, doi={invalid}}""")

    def no_network(*args, **kwargs):
        pytest.fail("offline audit used the network")

    monkeypatch.setattr(bib_audit, "resolve_doi", no_network)
    result = bib_audit.audit_bibliography(path, offline=True, cache=path)
    assert not result["passed"]
    assert result["duplicate_dois"] == {"10.1234/thing": 2}
    assert result["duplicate_keys"] == {"b": 2}
    assert result["invalid_dois"] == [{"value": "invalid", "key": "b"}]


def test_balanced_bibtex_parsing_and_key_parity(tmp_path):
    bibliography = _bib(tmp_path, r'''% @article{ignored, doi={bad}}
      @string{ prefix = "10.1234/" }
      @article(a, author={Garc{\'i}a, Paula and Wang, Min}, year=2025,
      title="Nested {title with {braces} and \\"}", doi=prefix # "abc")
      @misc{b, author={Wang, Min}, year={2024}, url={https://doi.org/10.9876/de}}''')
    manuscript = tmp_path / "paper.tex"
    manuscript.write_text(r"\parencite[see][p. 3]{a} and \citep{b}. % \cite{ignored}", encoding="utf-8")
    result = bib_audit.audit_bibliography(bibliography, manuscript=manuscript, offline=True)
    assert result["passed"]
    assert result["dois"] == ["10.1234/abc", "10.9876/de"]


def test_reports_uncited_missing_keys_and_author_year(tmp_path):
    bibliography = _bib(tmp_path, """@article{used,author={Wang, Min},year=2025}
        @article{unused,author={García, Paula},year=2024}""")
    manuscript = tmp_path / "paper.md"
    manuscript.write_text("(Wang et al., 2025; Smith, 2000) [@missing].", encoding="utf-8")
    result = bib_audit.audit_bibliography(bibliography, manuscript=manuscript, offline=True)
    assert not result["passed"]
    assert result["citation_parity"] == {"missing_keys": ["missing"], "uncited_keys": ["unused"],
                                         "missing_author_year": ["smith, 2000"], "ambiguous_author_year": []}


def test_live_metadata_detects_chimeric_year_and_first_author(tmp_path, monkeypatch):
    bibliography = _bib(tmp_path, "@article{chimera,doi={10.1234/work},author={Smith, Chris},year=2017}")
    monkeypatch.setattr(bib_audit, "_request_json", lambda url, timeout: (_metadata("10.1234/work"), []))
    result = bib_audit.audit_bibliography(bibliography)
    assert not result["passed"]
    assert {issue["kind"] for issue in result["metadata_issues"]} == {"year_mismatch", "author_mismatch"}
    assert result["resolution"]["10.1234/work"]["status"] == "verified"


def test_year_tolerance_accented_surname_and_reused_cache(tmp_path, monkeypatch):
    bibliography = _bib(tmp_path, r"@article{correct,doi={10.1234/work},author={Garc{\'i}a, Pat},year=2026}")
    cache = tmp_path / "cache.json"
    calls = []

    def request(url, timeout):
        calls.append((url, timeout))
        return _metadata("10.1234/work"), []

    monkeypatch.setattr(bib_audit, "_request_json", request)
    assert bib_audit.audit_bibliography(bibliography, cache=cache)["passed"]
    report = bib_audit.audit_bibliography(bibliography, cache=cache)
    assert report["passed"] and report["resolution"]["10.1234/work"]["cached"]
    assert len(calls) == 1 and calls[0][1] == 15


@pytest.mark.parametrize("doi", ["10.5281/zenodo.4", "10.5061/dryad.xyz", "10.6084/m9.figshare.9",
                                 "10.48550/arXiv.123", "10.7910/DVN/ABC"])
def test_known_datacite_prefix_routes_to_datacite_first(doi, monkeypatch):
    calls = []

    def request(url, timeout):
        calls.append(url)
        return {"data": {"id": doi, "attributes": {"publicationYear": 2025, "creators": [{"familyName": "Lee"}]}}}, []

    monkeypatch.setattr(bib_audit, "_request_json", request)
    result = bib_audit.resolve_doi(doi)
    assert result == {"status": "verified", "registry": "datacite", "years": [2025], "first_author_surname": "Lee"}
    assert calls == [f"https://api.datacite.org/dois/{doi.lower()}"]


def test_handle_fallback_does_not_validate_absent_bibliographic_metadata(tmp_path, monkeypatch):
    bibliography = _bib(tmp_path, "@article{x,doi={10.1234/registered},year=2025}")

    def request(url, timeout):
        if "api/handles" in url:
            return {"responseCode": 1, "handle": "10.1234/REGISTERED"}, []
        return None, []

    monkeypatch.setattr(bib_audit, "_request_json", request)
    assert bib_audit.audit_bibliography(dois=["10.1234/registered"])["passed"]
    result = bib_audit.audit_bibliography(bibliography)
    assert not result["passed"] and result["metadata_issues"][0]["kind"] == "year_unavailable"


def test_system_opener_is_used_after_direct_failure(monkeypatch):
    calls = []

    class Opener:
        def __init__(self, direct):
            self.direct = direct

        def open(self, request, *, timeout):
            calls.append((self.direct, timeout))
            if self.direct:
                raise URLError("direct transport blocked")
            return io.BytesIO(json.dumps(_metadata("10.1234/work")).encode())

    def opener(*handlers):
        if handlers:
            assert isinstance(handlers[0], ProxyHandler) and handlers[0].proxies == {}
        return Opener(bool(handlers))

    monkeypatch.setattr(bib_audit, "build_opener", opener)
    assert bib_audit.resolve_doi("10.1234/work")["registry"] == "crossref"
    assert calls == [(True, 15), (False, 15)]


def test_unresolved_and_transport_errors_are_distinct(monkeypatch):
    monkeypatch.setattr(bib_audit, "_request_json", lambda url, timeout: (None, []))
    assert bib_audit.resolve_doi("10.1234/unknown")["status"] == "unresolved"
    monkeypatch.setattr(bib_audit, "_request_json", lambda url, timeout: (None, ["timeout"]))
    assert bib_audit.resolve_doi("10.1234/unknown")["status"] == "lookup_error"


def test_json_input_and_malformed_bibtex(tmp_path):
    records = tmp_path / "records.json"
    records.write_text('{"references": [{"DOI": "10.1234/work"}, {"doi": "bad"}]}', encoding="utf-8")
    assert bib_audit.audit_bibliography(records, offline=True)["invalid_dois"] == [{"value": "bad", "key": None}]
    bibliography = _bib(tmp_path, "@article{oops, doi={10.1234/abc}")
    with pytest.raises(AuditInputError, match="unterminated"):
        bib_audit.audit_bibliography(bibliography, offline=True)


def test_doi_links_in_single_entries_do_not_double_count(tmp_path):
    md = tmp_path / "references.md"
    md.write_text("[10.1234/work](https://doi.org/10.1234/work)", encoding="utf-8")
    assert bib_audit.audit_bibliography(md, offline=True)["passed"]
    records = tmp_path / "records.json"
    records.write_text('[{"DOI": "10.1234/work", "URL": "https://doi.org/10.1234/work"}]', encoding="utf-8")
    assert bib_audit.audit_bibliography(records, offline=True)["passed"]


def test_multicite_and_citation_style_commands(tmp_path):
    bibliography = _bib(tmp_path, "@misc{alpha, year=2025}\n@misc{beta, year=2025}")
    manuscript = tmp_path / "paper.tex"
    manuscript.write_text(r"\citestyle{authoryear}\parencites[1]{alpha}[2]{beta}", encoding="utf-8")
    assert bib_audit.audit_bibliography(bibliography, manuscript=manuscript, offline=True)["passed"]
