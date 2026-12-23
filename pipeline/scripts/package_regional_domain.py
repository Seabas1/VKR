"""Package the saved regional economy project as an input domain for the LLM pipeline."""

import argparse
import csv
import hashlib
import json
import tempfile
from decimal import Decimal
from pathlib import Path


REPOSITORY = "https://github.com/Seabas1/The-regions-economy"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "domains" / "regional_economy"

TABLES = {
    "обзор_показатели.csv": ("overview", "rosstat.tables", ["показатель"]),
    "обзор_секторы.csv": ("overview", "rosstat.tables", ["разрез"]),
    "вакансии_источники.csv": ("labor", "labor.vacancies", ["источник"]),
    "вакансии_по_сферам.csv": ("labor", "labor.vacancies", ["сфера деятельности"]),
    "вакансии_топ_профессий.csv": ("labor", "labor.vacancies", ["профессия"]),
    "рынок_труда_HH_динамика.csv": ("labor", "labor.hh_stats", ["месяц", "показатель"]),
    "финансы_ряды.csv": ("finance", "rosstat.tables", ["показатель"]),
    "финансы_Банк_России.csv": ("finance", "cbr.series", ["indicator", "period"]),
    "финансы_бренды.csv": ("finance", "osm.objects", ["бренд"]),
    "объекты_по_городам.csv": ("goods", "osm.objects", ["населённый пункт"]),
    "товары_сводка.csv": ("goods", "analiz.summary", ["показатель"]),
    "торговля_и_услуги_динамика.csv": ("goods", "rosstat.market", ["indicator", "period", "period_kind"]),
}

HH_INDICATORS = {
    "hh_active_resumes": ("Среднедневное число активных резюме HH", "резюме"),
    "hh_active_vacancies": ("Среднедневное число активных вакансий HH", "вакансий"),
    "hh_expected_salary_median": ("Медианная ожидаемая зарплата HH", "₽/мес."),
    "hh_offered_salary_median": ("Медианная предлагаемая зарплата HH", "₽/мес."),
    "hh_index": ("hh.индекс", "резюме/вакансия"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter=";")
        rows = list(reader)
        if not reader.fieldnames or any(None in row or None in row.values() for row in rows):
            raise ValueError(f"Некорректная структура CSV: {path}")
        return reader.fieldnames, rows


def availability(passport):
    details = passport.get("availability") or {}
    snapshot = details.get("snapshot") or {}
    return {
        "status": details.get("status"),
        "snapshot_status": snapshot.get("status"),
        "as_of": snapshot.get("as_of") or (passport.get("source") or {}).get("date"),
        "has_data": details.get("has_data"),
        "reason": details.get("reason"),
        "reported_rows": passport.get("rows"),
    }


def package(source, output):
    if output.exists():
        raise FileExistsError(f"Укажите свободный каталог для нового среза: {output}")
    regions = sorted(path for path in (source / "regions").iterdir()
                     if (path / "region_card.json").is_file())
    if not regions:
        raise ValueError("Карточки регионов не найдены")

    files = []
    region_meta = []
    coverage = []
    sources = []
    layouts = {}

    def copy(relative_source, relative_output):
        raw = (source / relative_source).read_bytes()
        destination = output / relative_output
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
        files.append({
            "path": relative_output.as_posix(),
            "upstream_path": relative_source.as_posix(),
            "sha256": sha256(raw),
            "bytes": len(raw),
        })

    for region_path in regions:
        slug = region_path.name
        prefix = Path("regions") / slug
        destination = Path("data") / slug
        card = read_json(region_path / "region_card.json")
        identity = card["region"]
        if identity["slug"] != slug:
            raise ValueError(f"Идентификатор карточки не совпадает с каталогом {slug}")
        region_meta.append({**identity, "card_built": card["built"],
                            "card": (destination / "region_card.json").as_posix()})
        copy(prefix / "region_card.json", destination / "region_card.json")

        passports = {}
        for path in sorted((region_path / "catalog").glob("*.json")):
            passport = read_json(path)
            catalog_id = passport["id"]
            passports[catalog_id] = passport
            relative = destination / "catalog" / path.name
            copy(prefix / "catalog" / path.name, relative)
            sources.append({
                "region": slug,
                "id": catalog_id,
                "title": passport["title"],
                "source": passport.get("source"),
                "passport": relative.as_posix(),
                **availability(passport),
            })
        copy(prefix / "catalog/index.md", destination / "catalog/index.md")
        catalog_tables = {Path(row["file"]).name: row for row in passports["analiz.summary"]["files"]}
        if set(catalog_tables) != set(TABLES):
            raise ValueError(f"{slug}: изменились состав или имена аналитических таблиц")
        cached = {}
        for filename, (category, passport_id, key) in TABLES.items():
            raw_relative = prefix / "analiz" / filename
            fields, rows = read_table(source / raw_relative)
            declared = catalog_tables[filename]
            if fields != declared["fields"] or len(rows) != declared["rows"]:
                raise ValueError(f"{slug}/{filename}: расхождение с паспортом")
            if len({tuple(row[field] for field in key) for row in rows}) != len(rows):
                raise ValueError(f"{slug}/{filename}: повторяющийся ключ {key}")
            relative = destination / "analiz" / filename
            copy(raw_relative, relative)
            dataset = layouts.setdefault(filename, {
                "category": category, "source_catalog_id": passport_id,
                "fields": fields, "key_within_region": key, "regions": {},
            })
            if fields != dataset["fields"]:
                raise ValueError(f"Несовместимые столбцы {filename} для {slug}")
            dataset["regions"][slug] = {"path": relative.as_posix(), "rows": len(rows)}
            cached[filename] = rows

        hh = cached["рынок_труда_HH_динамика.csv"]
        periods = sorted({row["месяц"] for row in hh})
        hh_labels = {row["показатель"] for row in hh}
        expected_labels = {label for label, unit in HH_INDICATORS.values()}
        if hh_labels != expected_labels:
            raise ValueError(f"{slug}: состав показателей HH изменён")
        hh_keys = {(row["месяц"], row["показатель"]): row for row in hh}
        latest = card["labor"]["hh_stats"]
        for indicator, (label, unit) in HH_INDICATORS.items():
            observed = latest[indicator]
            row = hh_keys[(observed["period"], label)]
            if row["единица"] != unit or Decimal(row["значение"]) != Decimal(str(observed["value"])):
                raise ValueError(f"{slug}: карточка и ряд HH расходятся для {indicator}")
        vacancy = next(row for row in cached["вакансии_источники.csv"] if row["источник"] == "Работа России")
        if int(vacancy["объявлений"]) != card["labor"]["vacancies"]:
            raise ValueError(f"{slug}: количество вакансий расходится с карточкой")
        if Decimal(vacancy["медиана зарплаты «от», ₽"]) != Decimal(str(card["labor"]["salary_rub"]["median"])):
            raise ValueError(f"{slug}: медиана вакансий расходится с карточкой")
        coverage.append({
            "region": slug,
            "name": identity["name"],
            "hh_from": periods[0], "hh_to": periods[-1], "hh_months": len(periods),
            "hh_rows": len(hh),
            "hh_missing_combinations": len(periods) * len(expected_labels) - len(hh),
            "vacancies": card["labor"]["vacancies"],
            "vacancy_source": availability(passports["labor.vacancies"]),
            "hh_source": availability(passports["labor.hh_stats"]),
            "hh_listings_source": availability(passports["labor.hh"]),
            "bank_source": availability(passports["cbr.series"]),
            "market_source": availability(passports["rosstat.market"]),
            "sme_source": availability(passports["fns.sme"]),
        })

    if len({row["code2"] for row in region_meta}) != len(region_meta):
        raise ValueError("Повторяющийся код субъекта")

    for name in ("README.md", "ОПИСАНИЕ_РАБОТЫ.md", "Обзор_скриптов.md", "scripts/metrics.py", "config/regions.json"):
        copy(Path(name), Path("provenance") / name)

    write_json(output / "metadata/regions.json", region_meta)
    write_json(output / "metadata/sources.json", sources)
    write_json(output / "metadata/datasets.json", layouts)
    write_json(output / "metadata/coverage.json", coverage)
    write_json(output / "metadata/source_manifest.json", {
        "upstream": REPOSITORY, "snapshot_kind": "local_saved_results",
        "regions": len(regions), "tables": len(regions) * len(TABLES),
        "rows_in_csv_tables": sum(item["rows"] for table in layouts.values() for item in table["regions"].values()),
        "files": files,
    })
    print(json.dumps({"regions": len(regions), "tables": len(regions) * len(TABLES),
                      "source_files": len(files), "hh_rows": sum(row["hh_rows"] for row in coverage)},
                     ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Укажите свободный каталог для нового среза: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="regional-domain-", dir=output.parent) as temp:
        staging = Path(temp) / "domain"
        package(args.source.resolve(), staging)
        staging.rename(output)


if __name__ == "__main__":
    main()

