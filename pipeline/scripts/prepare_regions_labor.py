"""Build the small regional labour corpus from saved project outputs."""

import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path


REPOSITORY = "https://github.com/Seabas1/The-regions-economy"
OUTPUT = Path(__file__).resolve().parents[1] / "data" / "regional_labor"
REGIONS = ("saratovskaya", "moskovskaya", "ulyanovskaya")


def number(value):
    return f"{Decimal(str(value)):,}".replace(",", " ").replace(".", ",")


def write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )


def build(source_root, output):
    documents = []
    questions = []
    source_hashes = {}

    def read_source(relative_path):
        raw = (source_root / relative_path).read_bytes()
        source_hashes[relative_path] = hashlib.sha256(raw).hexdigest()
        return raw.decode("utf-8-sig")

    def add_document(doc_id, region, text, paths, **metadata):
        documents.append({
            "id": doc_id,
            "region": region,
            "text": text,
            "source_paths": paths,
            **metadata,
        })

    def add_question(kind, question, answer, *sources):
        questions.append({
            "id": f"labor-q{len(questions) + 1:02}",
            "kind": kind,
            "question": question,
            "answer": answer,
            "answerable": bool(sources),
            "sources": list(sources),
        })

    method_path = "ОПИСАНИЕ_РАБОТЫ.md"
    read_source(method_path)
    cards = {}
    for slug in REGIONS:
        prefix = f"regions/{slug}"
        card_path = f"{prefix}/region_card.json"
        catalog_path = f"{prefix}/catalog/index.md"
        card = json.loads(read_source(card_path))
        read_source(catalog_path)
        cards[slug] = card
        region = card["region"]["name"]
        indicators = card["indicators"]
        labor = card["labor"]
        source_paths = [card_path, catalog_path]
        snapshot_date = card["built"]

        add_document(
            f"{slug}-rosstat", region,
            f"{region}. Показатели рынка труда по сборнику Росстата "
            "«Регионы России. Социально-экономические показатели — 2025», таблица 1.1. "
            f"Среднемесячная номинальная начисленная заработная плата работников "
            f"организаций за 2024 год — {number(indicators['wage_rub'])} руб. в месяц.",
            source_paths, source_name="Росстат, сборник 2025, таблица 1.1",
            observation_period="2024", snapshot_date=snapshot_date,
        )

        salary = labor["salary_rub"]["median"]
        if labor["vacancies"] is not None and salary is not None:
            vacancy_path = f"{prefix}/catalog/labor.vacancies.json"
            passport = json.loads(read_source(vacancy_path))
            if passport["rows"] != labor["vacancies"]:
                raise ValueError(f"{region}: число вакансий расходится с паспортом")
            restrictions = passport["limitations"]
            if slug == "saratovskaya":
                coverage = " ".join(line for line in restrictions if "историческая" in line)
            else:
                coverage = (
                    "Сохранённая выборка сформирована по ключевым словам. "
                    "Охват рынка труда зависит от выбранных профессий."
                )
            add_document(
                f"{slug}-vacancies", region,
                f"{region}. Сохранённая выборка портала «Работа в России» содержит "
                f"{number(labor['vacancies'])} объявлений. Медиана положительной нижней "
                f"границы предлагаемой зарплаты — {number(salary)} руб. {coverage}",
                [*source_paths, vacancy_path], source_name="Работа в России",
                observation_period=passport["source"].get("date"),
                snapshot_date=snapshot_date,
            )

        index = labor.get("hh_stats", {}).get("hh_index")
        if index:
            hh_path = f"{prefix}/catalog/labor.hh_stats.json"
            read_source(hh_path)
            add_document(
                f"{slug}-hh", region,
                f"{region}. hh.индекс за {index['period']} — "
                f"{number(index['value'])} активного резюме на вакансию. "
                "Показатель рассчитан для площадки hh и относится к её профобластям.",
                [*source_paths, hh_path], source_name="hh Статистика",
                observation_period=index["period"], snapshot_date=snapshot_date,
            )

    add_document(
        "labor-method", None,
        "Методика интерпретации показателей рынка труда. "
        "Сводка «Работа в России» учитывает объявления в сохранённой выборке. "
        "Предлагаемая зарплата в этой сводке рассчитана по положительным нижним границам "
        "зарплатных вилок. Среднемесячная начисленная зарплата Росстата относится "
        "к работникам организаций. Показатели описывают разные группы и рассчитаны "
        "по разным правилам. hh.индекс показывает число активных резюме на вакансию "
        "на платформе hh. При отсутствии источника показатель остаётся неизвестным.",
        [method_path], source_name="Методика проекта «Экономика регионов»",
        observation_period=None, snapshot_date=None,
    )

    sar, mos, uly = (cards[slug] for slug in REGIONS)
    sar_labor, mos_labor, uly_labor = (card["labor"] for card in (sar, mos, uly))
    sar_hh = sar_labor["hh_stats"]["hh_index"]
    mos_hh = mos_labor["hh_stats"]["hh_index"]
    if sar_hh["period"] != mos_hh["period"]:
        raise ValueError("Для сравнения hh.индекса нужен общий месяц")
    if uly_labor.get("hh_stats", {}).get("hh_index"):
        raise ValueError("Обновите вопрос об отсутствующем hh.индексе Ульяновской области")
    if mos_labor["vacancies"] is not None:
        raise ValueError("Обновите вопрос об отсутствующей выборке Московской области")

    sar_salary = number(sar_labor["salary_rub"]["median"])
    add_question(
        "fact", "Какова медиана зарплаты «от» в сохранённой выборке «Работа в России» для Саратовской области?",
        f"{sar_salary} руб., медиана положительных нижних границ зарплатных вилок.",
        "saratovskaya-vacancies",
    )
    add_question(
        "fact", "Сколько объявлений «Работы в России» вошло в сохранённую выборку по Ульяновской области?",
        f"{number(uly_labor['vacancies'])} объявлений в сохранённой выборке.",
        "ulyanovskaya-vacancies",
    )
    add_question(
        "fact", f"Какой hh.индекс указан для Московской области за {mos_hh['period']}?",
        f"{number(mos_hh['value'])} активного резюме на вакансию на площадке hh.",
        "moskovskaya-hh",
    )
    for slug, name in zip(REGIONS, ("Саратовской", "Московской", "Ульяновской")):
        wage = number(cards[slug]["indicators"]["wage_rub"])
        add_question(
            "fact", f"Какая среднемесячная начисленная зарплата работников организаций в {name} области за 2024 год?",
            f"{wage} руб. в месяц по сборнику Росстата.", f"{slug}-rosstat",
        )

    values = {card["region"]["name"]: Decimal(str(index["value"]))
              for card, index in ((sar, sar_hh), (mos, mos_hh))}
    highest = max(values, key=values.get)
    gap = max(values.values()) - min(values.values())
    hh_comparison = (
        f"Выше в регионе «{highest}» на {number(gap)} резюме на вакансию."
        if gap else "Значения hh.индекса совпадают."
    )
    add_question(
        "comparison",
        f"Где за {sar_hh['period']} hh.индекс выше, в Саратовской или Московской области, и на сколько?",
        f"Саратовская область — {number(sar_hh['value'])}; Московская область — "
        f"{number(mos_hh['value'])} резюме на вакансию. {hh_comparison}",
        "saratovskaya-hh", "moskovskaya-hh",
    )
    add_question(
        "comparison",
        "Каковы медиана зарплаты «от» и среднемесячная начисленная зарплата работников организаций в Саратовской области? Почему это разные показатели?",
        f"{sar_salary} руб. — медиана положительной нижней границы зарплаты в сохранённых "
        f"объявлениях; {number(sar['indicators']['wage_rub'])} руб. в месяц — средняя "
        "начисленная зарплата работников организаций за 2024 год. Различаются группы наблюдений и методики.",
        "saratovskaya-vacancies", "saratovskaya-rosstat",
    )
    add_question(
        "comparison",
        "Сколько объявлений «Работы в России» в сохранённых выборках Саратовской и Ульяновской областей? Можно ли по этим числам сравнить весь рынок вакансий?",
        f"Саратовская область — {number(sar_labor['vacancies'])}; Ульяновская область — "
        f"{number(uly_labor['vacancies'])} объявлений. Охват выборок ограничен; "
        "число сохранённых объявлений не даёт размера рынка вакансий в целом.",
        "saratovskaya-vacancies", "ulyanovskaya-vacancies",
    )

    add_question(
        "absent", f"Какой hh.индекс в Ульяновской области за {sar_hh['period']}?",
        "В сохранённых данных для Ульяновской области hh.индекса нет.",
    )
    add_question(
        "absent", "Сколько объявлений «Работы в России» сохранено для Московской области?",
        "В корпусе нет сохранённой выборки «Работы в России» по Московской области.",
    )
    add_question(
        "absent", "Какова среднемесячная начисленная зарплата работников организаций в Саратовской области в 2027 году?",
        "В корпусе отсутствует показатель за 2027 год.",
    )

    document_ids = {row["id"] for row in documents}
    assert len(document_ids) == len(documents)
    assert all(set(row["sources"]) <= document_ids for row in questions)

    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "documents.jsonl", documents)
    write_jsonl(output / "test.jsonl", questions)
    manifest = {
        "source_project": REPOSITORY,
        "source_snapshot": "Сохранённые локальные файлы; точные версии заданы SHA-256.",
        "regions": list(REGIONS),
        "documents": len(documents),
        "test_questions": len(questions),
        "by_kind": {kind: sum(row["kind"] == kind for row in questions)
                    for kind in ("fact", "comparison", "absent")},
        "source_sha256": source_hashes,
        "output_sha256": {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                          for name in ("documents.jsonl", "test.jsonl")},
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Путь к проекту «Экономика регионов»")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    manifest = build(args.source, args.output)
    print(f"Documents: {manifest['documents']}. Questions: {manifest['test_questions']}.")


if __name__ == "__main__":
    main()

