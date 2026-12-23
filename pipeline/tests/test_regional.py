"""Регрессии формата, вычисления и независимости региональных выборок."""

import pytest

from pipeline.data.regional import format_quantity, validate_split
from pipeline.dataset.regional import _absent_candidates, _complete, _pair_candidates


def fact(region, period, value):
    return {
        "id": f"{region}-{period}", "region": region, "region_name": region,
        "indicator": "hh_index", "name": "hh.индекс", "period": period,
        "period_kind": "observation", "dimension": None, "unit": "резюме/вакансия",
        "source_id": "labor.hh_stats", "aggregation": None, "value": value,
        "document_id": f"doc-{region}-{period}", "split": "test",
        "reference": {"path": "hh.csv", "key": {"period": period}, "field": "value"},
    }


def test_format_preserves_decimal_precision_and_units():
    assert format_quantity("71243.269660", "₽/мес.") == "71 243,26966 ₽ в месяц"
    assert format_quantity("23.0", "объявлений") == "23 объявления"


def test_repeated_region_is_rejected():
    with pytest.raises(ValueError, match="несколько раз"):
        validate_split({"splits": {"train": ["a"], "validation": ["a"], "test": ["b"]}}, {"a", "b"})


def test_comparison_respects_period_and_calculates_exact_difference():
    rows = [fact("a", "2026-11", "9.2"), fact("b", "2026-11", "8.4"),
            fact("c", "2026-10", "9.9")]
    results = list(_pair_candidates(rows, "calculation"))
    assert len(results) == 1
    assert results[0]["calculation"]["expected"] == "0.8"
    assert len(results[0]["sources"]) == 2


def test_absent_questions_check_the_complete_corpus():
    rows = [fact("a", "2026-11", "9.2")]
    extra = fact("a", "2026-12", "8.4")
    candidates = list(_absent_candidates(rows, rows + [extra]))
    assert "2026-12" not in {row["absent_key"]["period"] for row in candidates}
    assert all(not row["sources"] and not row["answerable"] for row in candidates)


def test_evaluation_context_is_oracle_and_never_uses_another_split():
    row = fact("a", "2026-11", "9.2")
    source = row["document_id"]
    candidate = {
        "question": "Каков индекс?", "answer": "9,2",
        "kind": "fact", "answerable": True, "generation_method": "template",
        "fact_ids": [row["id"]], "sources": [source], "context_sources": [source],
        "group": ["a", "hh_index"],
    }
    doc = {"id": source, "split": "test", "text": "Индекс — 9,2"}
    result = _complete(candidate, "test", {row["id"]: row}, {source: doc}, set())
    assert "context" not in result and f"[{source}]" in result["oracle_context"]
    doc["split"] = "train"
    with pytest.raises(ValueError, match="Пересечение документов"):
        _complete(candidate, "test", {row["id"]: row}, {source: doc}, set())

