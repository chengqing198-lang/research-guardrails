from decimal import Decimal
from zipfile import ZipFile

import pytest

from research_guardrails._io import AuditInputError, read_document
from research_guardrails.gate0 import audit_gate0, compare_texts, extract_facts


def test_exact_decimal_equivalence_and_latex_math():
    source = r"$\beta = -3.37 \times 10^{-1}$, $p \leq 10^{-3}$, $R^{2} = 0.9$, 1,234 ha."
    edited = "β = −0.337, p ≤ 0.001, R² = .90, 1234 公顷."
    assert compare_texts(source, edited)["passed"]


@pytest.mark.parametrize("subset", [False, True])
def test_sign_flip_fails_in_both_modes(subset):
    report = compare_texts("β = -0.337", "β = +0.337", subset_mode=subset)
    assert not report["passed"]
    assert not report["checks"]["negative_sign_integrity"]["passed"]
    assert report["checks"]["numbers"]["added"] == [{"value": "0.337", "count": 1}]


def test_subset_rejects_signed_zero_flip():
    report = compare_texts("bias −0.0", "bias +0.00", subset_mode=True)
    assert report["checks"]["numbers"]["passed"]
    assert not report["checks"]["negative_sign_integrity"]["passed"]


def test_statistical_relation_flip_fails_with_identical_numeric_multisets():
    report = compare_texts("p < 0.001", "p > 0.001", subset_mode=True)
    assert report["checks"]["numbers"]["passed"]
    assert not report["checks"]["statistical_relations"]["passed"]
    assert report["checks"]["statistical_relations"]["added"][0]["value"] == ["p", ">", "0.001"]


def test_chinese_quantities_and_fullwidth_notation():
    source = "碳汇−0.337公顷、面积2万、储量1.2亿、升温3℃、差值−4个百分点；p＜０．００１，比例百分之８。"
    candidate = "差值-4 pp；面积２万；比率8%；碳汇-0.337 ha；p < 0.001。"
    assert compare_texts(source, candidate, subset_mode=True)["passed"]
    swapped = candidate.replace("２万", "２亿")
    result = compare_texts(source, swapped, subset_mode=True)
    assert result["checks"]["numbers"]["passed"]
    assert not result["checks"]["bound_units"]["passed"]


def test_scientific_and_chinese_units_remain_bound_to_each_value():
    source = "2 km², 3 Mg ha⁻¹ yr⁻¹, 5 ms/word, 6‰, 7 ha"
    edited = "2 公顷，3 Mg ha^-1 yr^-1，5ms/word，6‰，7 平方公里"
    result = compare_texts(source, edited)
    assert len(result["checks"]["bound_units"]["added"]) == 2


def test_roman_latex_unit_exponents_are_part_of_the_unit():
    assert compare_texts(r"7 \mathrm{Mg\,ha^{-1}\,yr^{-1}}, 3 km^{2}, [1--3]",
                         "7 Mg ha⁻¹ yr⁻¹, 3 km², [1–3]")["passed"]


def test_confidence_intervals_and_plus_minus_bind_their_members():
    source = "95% CI [-1.5, 2.6]. X = 3 ± 0.4. Y = 4 ± 0.5."
    edited = "95% CI [2.6, -1.5]. X = 3 ± 0.5. Y = 4 ± 0.4."
    result = compare_texts(source, edited)
    assert result["checks"]["numbers"]["passed"]
    assert not result["checks"]["confidence_intervals"]["passed"]
    assert not result["checks"]["plus_minus"]["passed"]
    assert compare_texts("95% CI [1,234]", "95% 置信区间 1至234")["passed"]


def test_citations_conserve_author_and_range_membership():
    source = "Reported [1–3] (Wang et al., 2025; García, 2024)."
    assert compare_texts(source, "(García, 2024) Wang et al. (2025) [1-3].")["passed"]
    result = compare_texts(source, "(Liu et al., 2025; García, 2024) [1,3].")
    assert not result["checks"]["bracket_citations"]["passed"]
    assert not result["checks"]["author_year_citations"]["passed"]


def test_subset_counts_duplicates_and_strict_requires_omitted_facts():
    assert compare_texts("7 ha, 7 ha, and 8 ha", "7 ha", subset_mode=True)["passed"]
    assert not compare_texts("7 ha, 7 ha, and 8 ha", "7 ha")["passed"]
    assert not compare_texts("7 ha", "7 ha and 7 ha", subset_mode=True)["passed"]


def test_exact_decimal_tokens_remain_distinct_beyond_float_precision():
    values = extract_facts("0.123456789012345678901234567890, 0.123456789012345678901234567891")
    assert values["numbers"][Decimal("0.123456789012345678901234567890")] == 1
    assert len(values["numbers"]) == 2


def test_docx_extracts_mixed_word_and_omml_runs_in_document_order(tmp_path):
    source = tmp_path / "source.docx"
    candidate = tmp_path / "candidate.md"
    xml = '''<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"><w:body>
        <w:p><w:r><w:t>估计 </w:t></w:r><m:oMath><m:r><m:t>β = −</m:t></m:r>
        <m:r><m:t>0.337</m:t></m:r></m:oMath><w:r><w:t> 公顷</w:t></w:r></w:p>
        <w:tbl><w:tr><w:tc><w:p><w:r><w:t>p &lt; 0.001</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
        </w:body></w:document>'''
    with ZipFile(source, "w") as archive:
        archive.writestr("word/document.xml", xml)
    candidate.write_text("p < 0.001. Estimate β = -0.337 ha.", encoding="utf-8")
    assert read_document(source) == "估计 β = −0.337 公顷\np < 0.001"
    assert audit_gate0(source, candidate)["passed"]
    candidate.write_text("p > 0.001. Estimate β = 0.337 ha.", encoding="utf-8")
    assert not audit_gate0(source, candidate)["passed"]


def test_corrupt_docx_is_an_input_error(tmp_path):
    source = tmp_path / "corrupt.docx"
    source.write_text("broken archive", encoding="utf-8")
    with pytest.raises(AuditInputError, match="invalid .docx"):
        audit_gate0(source, source)


def test_docx_preserves_structured_omml_exponents(tmp_path):
    document = tmp_path / "math.docx"
    text = tmp_path / "comparison.txt"
    xml = '''<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"><w:body><w:p>
        <m:oMath><m:r><m:t>p &lt; </m:t></m:r><m:sSup><m:e><m:r><m:t>10</m:t></m:r></m:e>
        <m:sup><m:r><m:t>−3</m:t></m:r></m:sup></m:sSup></m:oMath>
        </w:p></w:body></w:document>'''
    with ZipFile(document, "w") as archive:
        archive.writestr("word/document.xml", xml)
    text.write_text("p < 0.001", encoding="utf-8")
    assert audit_gate0(document, text)["passed"]
