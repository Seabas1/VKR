"""Fresh evaluation questions for the precision comparison on held-out regions."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from itertools import pairwise
from pathlib import Path

from pipeline.data.regional import digest, read_json, read_jsonl, write_json, write_jsonl
from pipeline.dataset.regional import (
    _absent_candidates, _balanced, _candidate, _complete, _fact_candidates,
    _interpretation_candidates, _measure, _pair_candidates, _shift_month, _value,
)


def _rounded(value):
    return str(value.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _history(facts):
    groups = defaultdict(list)
    for fact in facts:
        if (fact["source_id"] == "labor.hh_stats" and not fact["dimension"]
                and len(fact["period"] or "") == 7):
            groups[(fact["region"], fact["indicator"])].append(fact)
    for group in groups.values():
        yield sorted(group, key=lambda row: row["period"])


def _calculation(facts, operation):
    for series in _history(facts):
        size = 3 if operation == "three_month_mean" else 2
        for start in range(len(series) - size + 1):
            selected = series[start:start + size]
            if any(_shift_month(left["period"], 1) != right["period"]
                   for left, right in pairwise(selected)):
                continue
            first = selected[0]
            values = [Decimal(row["value"]) for row in selected]
            periods = ", ".join(row["period"] for row in selected)
            scope = f'в регионе «{first["region_name"]}» по статистике hh за месяцы {periods}'
            listed = "; ".join(f'{row["period"]} — {_value(row)}' for row in selected)
            if operation == "three_month_mean":
                result = _rounded(sum(values) / len(values))
                question = (f"Рассчитайте простое арифметическое среднее показателя {_measure(first)} "
                            f"{scope}. Назовите три исходных значения и результат с округлением до 0,1.")
                unit = first["unit"]
                answer = f"{listed}. Среднее — {result} {unit}."
            else:
                if values[0] == 0:
                    continue
                result = _rounded(abs(values[1] - values[0]) / abs(values[0]) * 100)
                question = (f"На сколько процентов по модулю изменился показатель {_measure(first)} "
                            f"{scope} относительно первого месяца? Приведите оба значения "
                            "и процент с округлением до 0,1.")
                unit = "%"
                answer = f"{listed}. Изменение по модулю — {result} %."
            yield _candidate("calculation", question, answer, selected,
                             calculation={"operation": operation, "expected": result, "unit": unit},
                             group=[first["region"], first["indicator"]])


def _salary_gap(facts):
    groups = defaultdict(dict)
    for fact in facts:
        if fact["indicator"] in ("hh_expected_salary_median", "hh_offered_salary_median"):
            groups[(fact["region"], fact["period"])][fact["indicator"]] = fact
    for group in groups.values():
        if len(group) != 2:
            continue
        expected = group["hh_expected_salary_median"]
        offered = group["hh_offered_salary_median"]
        result = _rounded(abs(Decimal(expected["value"]) - Decimal(offered["value"])))
        question = (f'В регионе «{expected["region_name"]}» за месяц {expected["period"]} '
                    "по статистике hh насколько различались медианная ожидаемая и медианная "
                    "предлагаемая зарплаты? Укажите обе медианы и абсолютную разницу до 0,1 рубля.")
        answer = (f"Ожидаемая — {_value(expected)}, предлагаемая — {_value(offered)}. "
                  f"Разница — {result} ₽ в месяц.")
        yield _candidate("calculation", question, answer, [expected, offered],
                         calculation={"operation": "salary_gap", "expected": result, "unit": "₽/мес."},
                         group=[expected["region"], expected["indicator"]])


def generate(corpus: Path, previous: Path, output: Path, seed=2026):
    manifest = read_json(corpus / "manifest.json")
    for name, checksum in manifest["output_sha256"].items():
        if digest(corpus / name) != checksum:
            raise ValueError(f"Изменён корпус: {name}")
    previous_manifest = read_json(previous / "manifest.json")
    if previous_manifest["corpus_manifest_sha256"] != digest(corpus / "manifest.json"):
        raise ValueError("Пилотная выборка построена на другом корпусе")
    if output.exists():
        raise FileExistsError(output)
    all_facts = read_jsonl(corpus / "facts.jsonl")
    by_id = {row["id"]: row for row in all_facts}
    documents = {row["id"]: row for row in read_jsonl(corpus / "documents.jsonl")}
    rng = random.Random(seed)
    quotas = {"validation": (4, 4, 4, 6, 6, 6, 6, 4),
              "test": (10, 10, 10, 20, 20, 20, 20, 10)}
    result = {}
    for split, counts in quotas.items():
        old_path = previous / f"{split}.jsonl"
        if digest(old_path) != previous_manifest["output_sha256"][old_path.name]:
            raise ValueError(f"Изменён пилотный набор: {split}")
        old_rows = read_jsonl(old_path)
        used_questions = {" ".join(row["question"].casefold().split()) for row in old_rows}
        used_pairs = {tuple(sorted(row["fact_ids"])) for row in old_rows if row["fact_ids"]}
        facts = [fact for fact in all_facts if fact["split"] == split]
        pools = (
            ("lookup", _fact_candidates(facts)),
            ("comparison", _pair_candidates(facts, "comparison")),
            ("difference", _pair_candidates(facts, "calculation")),
            ("relative_change", _calculation(facts, "relative_change")),
            ("three_month_mean", _calculation(facts, "three_month_mean")),
            ("salary_gap", _salary_gap(facts)),
            ("interpretation", _interpretation_candidates(facts, documents)),
            ("absent", _absent_candidates(facts, all_facts)),
        )
        rows = []
        for (task, pool), count in zip(pools, counts, strict=True):
            fresh = (row for row in pool if " ".join(row["question"].casefold().split())
                     not in used_questions)
            chosen = _balanced(fresh, count, rng, used_pairs if task != "absent" else None)
            rows.extend(_complete(dict(row, task=task), split, by_id, documents, used_questions)
                        for row in chosen)
        rng.shuffle(rows)
        result[split] = rows
    output.mkdir(parents=True)
    for split, rows in result.items():
        write_jsonl(output / f"{split}.jsonl", rows)
    report = {"corpus_manifest_sha256": digest(corpus / "manifest.json"),
              "pilot_manifest_sha256": digest(previous / "manifest.json"), "seed": seed,
              "counts": {split: len(rows) for split, rows in result.items()},
              "by_task": {split: dict(Counter(row["task"] for row in rows))
                          for split, rows in result.items()},
              "answerable": {split: sum(row["answerable"] for row in rows)
                             for split, rows in result.items()},
              "review_status": "automatic", "human_review_required_for_final_test": True,
              "output_sha256": {f"{split}.jsonl": digest(output / f"{split}.jsonl") for split in result}}
    write_json(output / "manifest.json", report)
    return report
