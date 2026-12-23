"""Детерминированная генерация вопросов и проверяемых эталонов по фактам."""

from __future__ import annotations

import random
import tempfile
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import combinations, pairwise
from pathlib import Path

from pipeline.data.regional import (
    date_label,
    digest,
    format_quantity,
    read_json,
    read_jsonl,
    read_yaml,
    stable_id,
    write_json,
    write_jsonl,
)

REFUSAL = "В документах ответа нет"
INTERPRETATIONS = {
    "hh_index": "hh.индекс показывает отношение числа активных резюме к активным вакансиям.",
    "hh_expected_salary_median": "Медианная ожидаемая зарплата характеризует ожидания соискателей.",
    "hh_offered_salary_median": "Медианная предлагаемая зарплата характеризует объявления на hh.",
    "wage_rub": "Среднемесячная номинальная начисленная заработная плата характеризует работников организаций.",
    "vacancy_salary_median": "Для зарплатных характеристик используется положительная нижняя граница вилки salary_min.",
    "vacancy_count": "Число записей относится к этой выборке.",
}


def _scope(fact):
    return f"в регионе «{fact['region_name']}» ({date_label(fact['period'], fact['period_kind'])})"


def _measure(fact):
    dimension = f" ({fact['dimension_name']}: {fact['dimension']})" if fact["dimension"] else ""
    return f"«{fact['name']}»{dimension}"


def _value(fact):
    return format_quantity(fact["value"], fact["unit"])


def _source_phrase(fact):
    return {"labor.hh_stats": "по статистике hh", "labor.vacancies": "по выборке «Работа в России»",
            "rosstat.tables": "по данным Росстата"}[fact["source_id"]]


def _candidate(kind, question, answer, facts, *, extra_sources=(), context_sources=(), **details):
    ids = list(dict.fromkeys([fact["document_id"] for fact in facts] + list(extra_sources)))
    return {
        "kind": kind, "question": question, "answer": answer,
        "fact_ids": [fact["id"] for fact in facts], "sources": ids,
        "context_sources": list(dict.fromkeys(ids + list(context_sources))),
        "answerable": kind != "absent", "generation_method": "template",
        **details,
    }


def _fact_candidates(facts):
    for fact in facts:
        question = (f"Каково значение показателя {_measure(fact)} {_scope(fact)} "
                    f"{_source_phrase(fact)}?")
        answer = f"{fact['region_name']}, {date_label(fact['period'], fact['period_kind'])}: {_value(fact)}."
        if (fact["snapshot_status"] or fact["source_status"]) == "partial":
            answer += " Значение относится к неполной сохранённой выборке."
        yield _candidate("fact", question, answer, [fact],
                         group=[fact["region"], fact["indicator"]])


def _comparable_pairs(facts):
    # Сопоставление межрегиональных и соседних месячных значений на одинаковой основе.
    cross_region = defaultdict(list)
    by_region = defaultdict(list)
    for fact in facts:
        if fact["dimension"] is not None or not fact["period"]:
            continue
        if fact["source_id"] not in ("labor.hh_stats", "rosstat.tables"):
            continue
        basis = (fact["indicator"], fact["unit"], fact["source_id"], fact["aggregation"],
                 fact["period_kind"])
        cross_region[(*basis, fact["period"])].append(fact)
        if fact["source_id"] == "labor.hh_stats":
            by_region[(fact["region"], *basis)].append(fact)
    for group in cross_region.values():
        for left, right in combinations(sorted(group, key=lambda row: row["region"]), 2):
            yield left, right
    for group in by_region.values():
        ordered = sorted(group, key=lambda row: row["period"])
        for left, right in pairwise(ordered):
            if _shift_month(left["period"], 1) == right["period"]:
                yield left, right


def _pair_candidates(facts, kind):
    for left, right in _comparable_pairs(facts):
        measure = _measure(left)
        if left["region"] == right["region"]:
            a, b = left["period"], right["period"]
            scope = f"в регионе «{left['region_name']}» за месяцы {a} и {b}"
        else:
            a, b = left["region_name"], right["region_name"]
            scope = f"в регионах «{a}» и «{b}» ({date_label(left['period'], left['period_kind'])})"
        first, second = Decimal(left["value"]), Decimal(right["value"])
        prefix = f"{a} — {_value(left)}, {b} — {_value(right)}."
        if kind == "comparison":
            question = f"Где выше значение показателя {measure} {scope}? Укажите, если значения равны."
            result = "equal" if first == second else "left" if first > second else "right"
            answer = prefix + (" Значения одинаковы." if result == "equal"
                               else f" Больше значение «{a if result == 'left' else b}».")
            details = {"operation": "compare", "expected": result}
        else:
            question = f"На сколько отличаются значения показателя {measure} {scope}?"
            difference = str(abs(first - second))
            answer = f"{prefix} Разница составляет {format_quantity(difference, left['unit'])}."
            details = {"operation": "absolute_difference", "expected": difference,
                       "unit": left["unit"]}
        yield _candidate(kind, question, answer, [left, right], calculation=details,
                         group=[*sorted({left["region"], right["region"]}), left["indicator"]])


def _interpretation_candidates(facts, documents):
    method = documents.get("method-02")
    if not method:
        raise ValueError("Для вопросов интерпретации нужен документ методики рынка труда")
    for fact in facts:
        quote = INTERPRETATIONS.get(fact["indicator"])
        if not quote:
            continue
        if quote not in method["text"]:
            raise ValueError(f"Определение изменилось: {fact['indicator']}")
        question = (f"Каково значение показателя {_measure(fact)} {_scope(fact)} "
                    f"{_source_phrase(fact)} и что это означает?")
        answer = f"{_value(fact)}. {quote}"
        if (fact["snapshot_status"] or fact["source_status"]) == "partial":
            answer += " Значение относится к неполной сохранённой выборке."
        yield _candidate("interpretation", question, answer, [fact],
                         extra_sources=[method["id"]], definition=quote,
                         group=[fact["region"], fact["indicator"]])


def _shift_month(period, offset):
    year, month = map(int, period.split("-"))
    index = year * 12 + month - 1 + offset
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def _absent_candidates(facts, all_facts):
    groups = defaultdict(list)
    observed = {(row["region"], row["indicator"], row["period"]) for row in all_facts}
    for fact in facts:
        if fact["source_id"] == "labor.hh_stats":
            groups[(fact["region"], fact["indicator"])].append(fact)
    for (region, indicator), values in sorted(groups.items()):
        periods = sorted(fact["period"] for fact in values)
        fact = values[0]
        for period in (_shift_month(periods[0], -2), _shift_month(periods[0], -1),
                       _shift_month(periods[-1], 1), _shift_month(periods[-1], 2)):
            if (region, indicator, period) in observed:
                continue
            question = (f"Каково значение показателя «{fact['name']}» в регионе "
                        f"«{fact['region_name']}» за месяц {period} по статистике hh?")
            yield _candidate(
                "absent", question, REFUSAL, [],
                context_sources=[f"coverage-{region}-hh"],
                absent_key={"region": region, "indicator": indicator, "period": period},
                group=[region, indicator],
            )


def _balanced(candidates, count, rng, used_pairs=None):
    if count < 0:
        raise ValueError("Квота вопросов должна быть неотрицательной")
    groups = defaultdict(list)
    for row in candidates:
        pair = tuple(sorted(row["fact_ids"]))
        if used_pairs is not None and pair in used_pairs:
            continue
        groups[tuple(row["group"])].append(row)
    for group in groups.values():
        rng.shuffle(group)
    keys = sorted(groups)
    rng.shuffle(keys)
    result = []
    # Перебор групп даёт шанс редким показателям и регионам.
    while len(result) < count and keys:
        next_keys = []
        for key in keys:
            if len(result) == count:
                break
            result.append(groups[key].pop())
            if groups[key]:
                next_keys.append(key)
        keys = next_keys
    if len(result) != count:
        raise ValueError(f"Не хватает уникальных вопросов: запрошено {count}, доступно {len(result)}")
    if used_pairs is not None:
        used_pairs.update(tuple(sorted(row["fact_ids"])) for row in result)
    return result


def _complete(row, split, facts_by_id, documents, used_questions):
    row = dict(row)
    row.pop("group")
    normalized_question = " ".join(row["question"].casefold().split())
    if normalized_question in used_questions:
        raise ValueError(f"Повторный вопрос: {row['question']}")
    used_questions.add(normalized_question)
    row["id"] = stable_id("qa", normalized_question)
    row["split"] = split
    row["review_status"] = "automatic"
    for fact_id in row["fact_ids"]:
        if facts_by_id[fact_id]["split"] != split:
            raise ValueError("Пересечение фактов между частями")
    for source in row["context_sources"]:
        if documents[source]["split"] not in (split, "shared"):
            raise ValueError("Пересечение документов между частями")
    row["evidence"] = [dict(facts_by_id[fact_id]["reference"], fact_id=fact_id)
                       for fact_id in row["fact_ids"]]
    row["expected_facts"] = [
        {key: facts_by_id[fact_id][key] for key in
         ("id", "region", "indicator", "period", "period_kind", "value", "unit", "dimension")}
        for fact_id in row["fact_ids"]
    ]
    context_field = "context" if split == "train" else "oracle_context"
    row[context_field] = "\n\n".join(f"[{source}]\n{documents[source]['text']}"
                                   for source in row["context_sources"])
    if row["sources"]:
        row["answer"] += " " + " ".join(f"[{source}]" for source in row["sources"])
    return row


def generate(corpus: Path, plan_path: Path, output: Path):
    corpus_manifest = read_json(corpus / "manifest.json")
    for name, expected in corpus_manifest["output_sha256"].items():
        if digest(corpus / name) != expected:
            raise ValueError(f"Изменён корпус: {name}")
    plan = read_yaml(plan_path)
    if read_json(corpus / "splits.json") != plan["splits"]:
        raise ValueError("Разбиение плана отличается от подготовленного корпуса")
    if plan["categories"] != corpus_manifest["categories"]:
        raise ValueError("Категории плана отличаются от подготовленного корпуса")
    all_facts = read_jsonl(corpus / "facts.jsonl")
    facts_by_id = {row["id"]: row for row in all_facts}
    documents = {row["id"]: row for row in read_jsonl(corpus / "documents.jsonl")}
    rng = random.Random(plan["seed"])
    used_questions = set()
    datasets = {}
    for split in ("train", "validation", "test"):
        facts = [fact for fact in all_facts if fact["split"] == split]
        quota = plan["quotas"][split]
        used_pairs = set()
        selected = [
            *_balanced(_fact_candidates(facts), quota["fact"], rng),
            *_balanced(_pair_candidates(facts, "comparison"), quota["comparison"], rng, used_pairs),
            *_balanced(_pair_candidates(facts, "calculation"), quota["calculation"], rng, used_pairs),
            *_balanced(_interpretation_candidates(facts, documents), quota["interpretation"], rng),
            *_balanced(_absent_candidates(facts, all_facts), quota["absent"], rng),
        ]
        rows = [_complete(row, split, facts_by_id, documents, used_questions) for row in selected]
        rng.shuffle(rows)
        datasets[split] = rows

    if output.exists():
        raise FileExistsError(f"Укажите свободный каталог: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dataset-", dir=output.parent) as temp:
        target = Path(temp) / "qa"
        target.mkdir()
        for split, rows in datasets.items():
            write_jsonl(target / f"{split}.jsonl", rows)
        manifest = {
            "corpus_manifest_sha256": digest(corpus / "manifest.json"),
            "plan_sha256": digest(plan_path), "seed": plan["seed"],
            "counts": {split: len(rows) for split, rows in datasets.items()},
            "by_kind": {split: dict(Counter(row["kind"] for row in rows))
                        for split, rows in datasets.items()},
            "answerable": {split: sum(row["answerable"] for row in rows)
                           for split, rows in datasets.items()},
            "review_status": "automatic", "human_review_required_for_final_test": True,
            "output_sha256": {f"{split}.jsonl": digest(target / f"{split}.jsonl")
                              for split in datasets},
        }
        write_json(target / "manifest.json", manifest)
        target.rename(output)
    return manifest

