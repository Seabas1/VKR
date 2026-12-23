"""Воспроизводимые автоматические проверки ответа и ссылок."""

from __future__ import annotations

import re
from decimal import Decimal

from pipeline.retrieval.search import _region_pattern
from pipeline.serve.prompts import CITATION

DATE = re.compile(r"(?<!\d)20\d{2}-\d{2}(?:-\d{2})?(?!\d)")
NUMBER = re.compile(r"(?<![\w-])[-+]?(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?(?![\w])")
REFUSAL = re.compile(r"^(?:в (?:предоставленных )?документах ответа нет|"
                     r"в (?:предоставленных )?(?:данных|документах|контексте) нет|"
                     r"нет (?:данных|сведений|информации)|недостаточно (?:данных|информации))",
                     re.IGNORECASE)
COMPARISON = re.compile(r"выше|больше|превыш|наибольш", re.IGNORECASE)
LOWER = re.compile(r"ниже|меньше|наименьш", re.IGNORECASE)


def clean_answer(text):
    return CITATION.sub("", text).strip()


def numbers(text):
    clean = DATE.sub(" ", clean_answer(text))
    return [Decimal(re.sub(r"[ \u00a0\u202f]", "", item).replace(",", "."))
            for item in NUMBER.findall(clean)]


def numeric_present(expected, observed):
    target = Decimal(expected)
    tolerance = Decimal(0) if target == target.to_integral_value() else Decimal("0.005")
    return any(abs(value - target) <= tolerance for value in observed)


def refusal_status(answer):
    text = clean_answer(answer)
    strict = text.strip().rstrip(".").casefold() == "в документах ответа нет"
    semantic = re.search(r"не указан[оаы]?|не содержится|не найден[оаы]?|"
                         r"данные отсутствуют|нет (?:данных|сведений|информации)", text, re.IGNORECASE)
    return strict, bool(REFUSAL.search(text) or semantic)


def unit_present(unit, answer):
    text = clean_answer(answer).casefold()
    if "₽" in unit:
        return bool(re.search(r"₽|рубл|\bруб\.?\b", text))
    if "резюме/вакансия" in unit:
        return "резюме" in text and "ваканси" in text
    if "тыс. чел." in unit:
        return bool(re.search(r"тыс|тысяч", text))
    stem = {"объявлений": "объявлен", "вакансий": "ваканси", "резюме": "резюме"}.get(unit)
    return stem in text if stem else True


def direction_match(row, answer, facts):
    value = row["calculation"]["expected"]
    text = clean_answer(answer).casefold()
    if value == "equal":
        return bool(re.search(r"равн|одинаков|совпада", text))
    left, right = [facts[fid] for fid in row["fact_ids"]]
    winner, loser = (left, right) if value == "left" else (right, left)
    same_region = winner["region"] == loser["region"]
    winning = re.escape(winner["period"]) if same_region else _region_pattern(winner["region_name"])
    losing = re.escape(loser["period"]) if same_region else _region_pattern(loser["region_name"])
    sentences = re.split(r"(?<=[.!?])\s+|\n|;|,\s+(?=[а-яё])|\s+чем\s+", text)
    return any(
        (COMPARISON.search(sentence) and re.search(winning, sentence)
         and not re.search(losing, sentence))
        or (LOWER.search(sentence) and re.search(losing, sentence)
            and not re.search(winning, sentence))
        for sentence in sentences
    )


def definition_match(definition, answer):
    stop = {"это", "для", "число", "всех", "значение", "относится", "характеризует"}
    wanted = {word[:5] for word in re.findall(r"[а-яёa-z]{3,}", definition.casefold())
              if word not in stop}
    present = {word[:5] for word in re.findall(r"[а-яёa-z]{3,}", clean_answer(answer).casefold())}
    return bool(wanted) and len(wanted & present) / len(wanted) >= 0.6


def score(row, result, mode, facts):
    raw = result["raw_answer"]
    strict_refusal, refusal = refusal_status(raw)
    citations = set(result["citations"])
    unknown = set(result["unknown_citations"])
    expected = set(row["sources"])
    predicted_numbers = numbers(raw)
    if not row["answerable"]:
        return {"answerable": False, "refusal": refusal, "strict_refusal": strict_refusal,
                "auto_pass": refusal and not predicted_numbers, "numeric_match": None,
                "unit_match": None, "direction_match": None, "definition_match": None,
                "citation_recall": None, "citation_precision": None}
    numeric = all(numeric_present(item["value"], predicted_numbers)
                  for item in row["expected_facts"])
    units = all(unit_present(item["unit"], raw) for item in row["expected_facts"])
    direction = None
    definition = None
    if row["kind"] == "calculation":
        numeric = numeric and numeric_present(row["calculation"]["expected"], predicted_numbers)
    elif row["kind"] == "comparison":
        direction = direction_match(row, raw, facts)
    elif row["kind"] == "interpretation":
        definition = definition_match(row["definition"], raw)
    recall = len(citations & expected) / len(expected) if mode != "base" else None
    precision = (len(citations & expected) / (len(citations) + len(unknown))
                 if citations or unknown else 0.0) if mode != "base" else None
    checks = [not refusal, numeric, units]
    if direction is not None:
        checks.append(direction)
    if definition is not None:
        checks.append(definition)
    if mode != "base":
        checks.extend([recall == 1, precision == 1])
    return {"answerable": True, "refusal": refusal, "strict_refusal": strict_refusal,
            "numeric_match": numeric, "unit_match": units, "direction_match": direction,
            "definition_match": definition, "citation_recall": recall,
            "citation_precision": precision, "auto_pass": all(checks)}

