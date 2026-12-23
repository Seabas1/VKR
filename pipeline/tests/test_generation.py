"""Проверки подготовки промптов и автоматической оценки ответов."""

from decimal import Decimal

import pytest

from pipeline.eval.answers import numbers, numeric_present, refusal_status, score
from pipeline.serve.prompts import alias_answer, messages_for, prompt_ids, resolve_answer

PLAN = {"grounded_prompt": "Используй документы.", "base_prompt": "Ответь."}


def test_source_aliases_roundtrip():
    messages, aliases = messages_for("Вопрос", [("doc-abcd", "Факт"), ("doc-abcd", "Другой")], PLAN)
    assert aliases == {"S1": "doc-abcd"}
    assert messages[-1]["content"].count("[S1]") == 2
    assert alias_answer("Ответ [doc-abcd]", aliases) == "Ответ [S1]"
    resolved, citations, unknown = resolve_answer("Ответ [S1] [S9]", aliases)
    assert resolved == "Ответ [doc-abcd] [S9]"
    assert citations == ["doc-abcd"] and unknown == ["S9"]


def test_base_mode_rejects_context():
    with pytest.raises(ValueError):
        messages_for("Вопрос", [("doc-abcd", "Факт")], PLAN, "base")


def test_prompt_tokens_are_encoded_from_rendered_chat():
    class Tokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
            assert not tokenize and add_generation_prompt and not enable_thinking
            return "text"

        def encode(self, text, *, add_special_tokens):
            assert text == "text" and not add_special_tokens
            return [1, 2, 3]

    assert prompt_ids(Tokenizer(), []) == [1, 2, 3]


def test_numbers_ignore_source_ids_and_iso_dates():
    assert numbers("2026-11: 71 243,27 ₽ [S1]") == [Decimal("71243.27")]
    assert numeric_present("71243.26966", [Decimal("71243.27")])
    assert not numeric_present("71243.26966", [Decimal(71240)])


def test_refusal_status_and_numeric_proxy():
    assert refusal_status("В документах ответа нет.") == (True, True)
    row = {"answerable": True, "kind": "fact", "sources": ["doc-abcd"],
           "expected_facts": [{"value": "9.2", "unit": "резюме/вакансия"}]}
    result = {"raw_answer": "9,2 резюме на вакансию [S1]",
              "citations": ["doc-abcd"], "unknown_citations": []}
    assert score(row, result, "rag", {})["auto_pass"]
    result["citations"] = []
    assert not score(row, result, "rag", {})["auto_pass"]



def test_context_pruning_uses_exact_month():
    from pipeline.serve.experiment import select_context_hits

    hits = [
        {"region": "sar", "kind": "observations", "periods": ["2026-11"],
         "indicators": ["hh_index"], "doc_id": "right"},
        {"region": "sar", "kind": "observations", "periods": ["2026-09"],
         "indicators": ["hh_index"], "doc_id": "other"},
    ]
    selected = select_context_hits("Каков hh.индекс в Саратовской области за ноябрь 2026 года?",
                                   hits, {"sar": "Саратовская область"})
    assert [r["doc_id"] for r in selected] == ["right"]

 
def test_coverage_guard_uses_observations_and_not_expected_labels():
    from pipeline.serve.experiment import coverage_guard

    chunks = [
        {"region": "sar", "kind": "observations", "periods": ["2026-11"],
         "indicators": ["hh_index"], "doc_id": "doc-abcd"},
        {"region": "sar", "kind": "coverage", "periods": [], "indicators": [],
         "doc_id": "coverage-sar-hh"},
    ]
    regions = {"sar": "Саратовская область"}
    assert coverage_guard("Каков hh.индекс в Саратовской области за ноябрь 2026 года?",
                          chunks, regions) is None
    gate = coverage_guard("Каков hh.индекс в Саратовской области за декабрь 2026 года?",
                          chunks, regions)
    assert gate["period"] == "2026-12"
    assert gate["coverage_document"] == "coverage-sar-hh"


def test_cyrillic_source_alias_and_semantic_refusal():
    result, cited, unknown = resolve_answer("Результат [С1]", {"S1": "doc-abcd"})
    assert result == "Результат [doc-abcd]" and cited == ["doc-abcd"] and not unknown
    assert refusal_status("В документе [С1] значение за 2026-12 не указано.") == (False, True)
