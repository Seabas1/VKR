"""Проверки токенных интервалов, RRF и метрик поиска."""

from itertools import pairwise

from pipeline.chunking.token_windows import windows
from pipeline.eval.retrieval import measure
from pipeline.retrieval.search import fusion, metadata_slots, query_constraints


def test_windows_cover_entire_document_with_overlap():
    intervals = list(windows(1000, 384, 128))
    assert intervals[0] == (0, 384)
    assert intervals[-1][1] == 1000
    assert all(b - a <= 384 for a, b in intervals)
    assert all(next_a <= end for (_, end), (next_a, _) in pairwise(intervals))
    assert intervals[1][0] == 256
    assert intervals[-1][1] - intervals[-1][0] > 128


def test_rrf_combines_rankings():
    order, scores = fusion([0, 1, 2], [1, 2, 0], 3, 60)
    assert order[0] == 1
    assert scores[1] > scores[0]


def test_natural_region_and_period_constraints():
    regions = {"sar": "Саратовская область", "mos": "Московская область"}
    query = "Каков hh.индекс в Саратовской области за ноябрь 2026 года?"
    assert query_constraints(query, regions) == (["sar"], ["2026-11"], False)


def test_comparison_has_two_distinct_metadata_slots():
    regions = {"sar": "Саратовская область", "mos": "Московская область"}
    chunks = [
        {"region": "sar", "kind": "observations", "periods": ["2026-11"]},
        {"region": "mos", "kind": "observations", "periods": ["2026-11"]},
        {"region": "sar", "kind": "observations", "periods": ["2026-10"]},
    ]
    assert metadata_slots("Сравни Саратовскую и Московскую области за 2026-11",
                          chunks, regions) == [{0}, {1}]
    assert metadata_slots("«Саратовская область» и «Московская область» 2026-11",
                          chunks, regions) == [{0}, {1}]


def test_document_and_fact_metrics_distinguish_partial_evidence():
    row = {"sources": ["a", "b"], "fact_ids": ["f1", "f2"]}
    hits = [{"doc_id": "a", "fact_ids": ["f1"], "text": "a"},
            {"doc_id": "a", "fact_ids": [], "text": "a"},
            {"doc_id": "b", "fact_ids": [], "text": "b"}]
    result = measure(row, hits, 3)
    assert result["recall"] == 1.0 and result["all_sources"] == 1.0
    assert result["ndcg"] < 1.0
    assert result["fact_recall"] == 0.5 and result["all_evidence"] == 0.0



def test_missing_hh_month_does_not_match_vacancy_snapshot():
    regions = {"sar": "Саратовская область"}
    chunks = [
        {"region": "sar", "kind": "observations", "periods": ["2026-11"],
         "indicators": ["hh_index"]},
        {"region": "sar", "kind": "observations", "periods": ["2026-12-16"],
         "indicators": ["vacancy_count"]},
        {"region": "sar", "kind": "coverage", "periods": []},
    ]
    assert metadata_slots("hh.индекс в Саратовской области за декабрь 2026 года",
                          chunks, regions) == [{2}]
