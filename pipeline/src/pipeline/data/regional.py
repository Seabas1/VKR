"""Загрузка сохранённого регионального домена и подготовка поискового корпуса."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import yaml


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_yaml(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_json(path: Path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_id(prefix, key):
    raw = json.dumps(key, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return f"{prefix}-{hashlib.sha256(raw).hexdigest()[:20]}"


def format_value(value: str) -> str:
    rendered = f"{Decimal(value):,f}"
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return rendered.replace(",", " ").replace(".", ",")


def format_quantity(value: str, unit: str) -> str:
    """Отображение значения без потери точности и лишних нулей."""
    numeric = Decimal(value)
    names = {
        "₽/мес.": "₽ в месяц", "тыс. чел.": "тыс. человек",
        "резюме/вакансия": "резюме на вакансию",
    }
    forms = {"вакансий": ("вакансия", "вакансии", "вакансий"),
             "объявлений": ("объявление", "объявления", "объявлений")}
    if unit in forms and numeric == numeric.to_integral_value():
        count = abs(int(numeric))
        ending = 2 if 11 <= count % 100 <= 14 else 0 if count % 10 == 1 else 1 if 2 <= count % 10 <= 4 else 2
        unit = forms[unit][ending]
    return f"{format_value(value)} {names.get(unit, unit)}"


def date_label(period, kind):
    if not period:
        return "период не указан"
    if kind == "snapshot":
        return f"срез на {period}"
    if len(period) == 4:
        return f"за {period} год"
    if len(period) == 7:
        return f"за месяц {period}"
    return f"на {period}"


def resolve_inside(root: Path, path: str) -> Path:
    result = (root / path).resolve()
    if not result.is_relative_to(root):
        raise ValueError(f"Путь за пределами домена: {path}")
    return result


def verified_inputs(domain_dir, paths):
    manifest = read_json(resolve_inside(domain_dir, paths["source_manifest"]))
    for item in manifest["files"]:
        if digest(resolve_inside(domain_dir, item["path"])) != item["sha256"]:
            raise ValueError(f"Контрольная сумма домена не совпадает: {item['path']}")
    return manifest


def validate_split(plan, all_regions):
    groups = plan["splits"]
    if set(groups) != {"train", "validation", "test"}:
        raise ValueError("Нужны три части: train, validation и test")
    assigned = {}
    for split, regions in groups.items():
        if not regions:
            raise ValueError(f"Пустая часть: {split}")
        for region in regions:
            if region in assigned:
                raise ValueError(f"Регион встречается несколько раз: {region}")
            assigned[region] = split
    if set(assigned) != set(all_regions):
        raise ValueError("Разбиение должно покрывать все регионы домена ровно один раз")
    return assigned


def _read_table(domain_dir, dataset, fields):
    with resolve_inside(domain_dir, dataset["path"]).open(
        encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file, delimiter=";")
        if reader.fieldnames != fields:
            raise ValueError(f"Изменилась схема {dataset['path']}")
        rows = list(reader)
    if len(rows) != dataset["rows"]:
        raise ValueError(f"Изменилось число строк {dataset['path']}")
    return rows


def _period(spec, row, passport):
    if "fixed" in spec:
        value = spec["fixed"]
    elif "field" in spec:
        value = row[spec["field"]]
    elif "passport" in spec:
        value = passport["as_of"]
    else:
        raise ValueError(f"Не поддерживается описание периода {spec}")
    return value or None, spec.get("kind", "observation")


def _extract_facts(domain_dir, paths, plan, assigned, region_info, passports):
    indicators = read_json(resolve_inside(domain_dir, paths["indicators"]))["indicators"]
    datasets = read_json(resolve_inside(domain_dir, paths["datasets"]))
    facts = []
    missing = defaultdict(int)
    row_cache = {}
    seen = set()
    for indicator, spec in indicators.items():
        if spec["category"] not in plan["categories"]:
            continue
        table = datasets[spec["table"]]
        for region, dataset in table["regions"].items():
            cache_key = (spec["table"], region)
            if cache_key not in row_cache:
                row_cache[cache_key] = _read_table(domain_dir, dataset, table["fields"])
            passport = passports[(region, spec["source"])]
            for row in row_cache[cache_key]:
                if any(row[key] != value for key, value in spec["selector"].items()):
                    continue
                raw = row[spec["value_field"]].strip()
                if raw in ("", "—", "-", "н/д"):
                    missing[indicator] += 1
                    continue
                value = Decimal(raw.replace(" ", "").replace(",", "."))
                if not value.is_finite():
                    raise ValueError(f"Неконечное число в {dataset['path']}")
                period, period_kind = _period(spec["period"], row, passport)
                dimension = row[spec["dimension"]] if "dimension" in spec else None
                if ("единица" in row and row["единица"] != spec["unit"]
                        and not (indicator == "wage_rub" and row["единица"] == "₽")):
                    raise ValueError(f"Единица изменилась в {dataset['path']}: {indicator}")
                aggregation = spec.get("aggregation")
                identity = [region, indicator, period, period_kind, dimension,
                            spec["unit"], spec["source"], aggregation]
                fact_id = stable_id("fact", identity)
                if fact_id in seen:
                    raise ValueError(f"Повторное наблюдение: {identity}")
                seen.add(fact_id)
                source = passport.get("source") or {}
                quality = {name: row[name] for name in spec.get("quality_fields", [])}
                facts.append({
                    "id": fact_id, "region": region, "region_name": region_info[region]["name"],
                    "split": assigned[region], "category": spec["category"],
                    "indicator": indicator, "name": spec["name"], "value": str(value),
                    "unit": spec["unit"], "period": period, "period_kind": period_kind,
                    "dimension": dimension, "dimension_name": spec.get("dimension"),
                    "aggregation": aggregation, "source_id": spec["source"],
                    "source_name": source.get("name") or passport["title"],
                    "source_url": source.get("url"),
                    "source_status": passport["status"],
                    "snapshot_status": passport["snapshot_status"],
                    "source_as_of": passport["as_of"], "quality": quality,
                    "reference": {"path": dataset["path"],
                                  "key": {key: row[key] for key in table["key_within_region"]},
                                  "field": spec["value_field"], "passport": passport["passport"]},
                })
    if not facts:
        raise ValueError("Не найдено ни одного наблюдения выбранных категорий")
    return facts, dict(missing)


def _fact_line(fact):
    dimension = f" ({fact['dimension_name']}: {fact['dimension']})" if fact["dimension"] else ""
    return f"{fact['name']}{dimension} — {format_quantity(fact['value'], fact['unit'])}."


def _make_documents(facts, limit):
    grouped = defaultdict(list)
    for fact in facts:
        # Профессии укладываются в короткие последовательные документы.
        dimension_group = None if fact["dimension_name"] == "профессия" else fact["dimension"]
        key = (fact["region"], fact["source_id"], fact["period"], fact["period_kind"],
               fact["dimension_name"], dimension_group)
        grouped[key].append(fact)
    documents = []
    for key, group in sorted(grouped.items(), key=lambda item: str(item[0])):
        group.sort(key=lambda fact: (fact["dimension"] or "", fact["indicator"]))
        for offset in range(0, len(group), limit):
            part = group[offset:offset + limit]
            first = part[0]
            doc_id = stable_id("doc", [key, [fact["id"] for fact in part]])
            status = first["snapshot_status"] or first["source_status"]
            header = (f"{first['region_name']}. Источник: {first['source_name']}. "
                      f"{date_label(first['period'], first['period_kind'])}.")
            if status == "partial":
                header += " Сохранённая выборка неполная."
            text = "\n".join([header, *(_fact_line(fact) for fact in part)])
            for fact in part:
                fact["document_id"] = doc_id
            documents.append({
                "id": doc_id, "region": first["region"], "split": first["split"],
                "kind": "observations", "text": text,
                "fact_ids": [fact["id"] for fact in part],
                "source_paths": sorted({fact["reference"]["path"] for fact in part}),
                "passports": sorted({fact["reference"]["passport"] for fact in part}),
            })
    return documents


def _coverage_documents(facts):
    groups = defaultdict(list)
    for fact in facts:
        if fact["source_id"] == "labor.hh_stats":
            groups[fact["region"]].append(fact)
    docs = []
    for region, group in sorted(groups.items()):
        first = group[0]
        periods_by_indicator = defaultdict(list)
        for fact in group:
            periods_by_indicator[fact["indicator"]].append(fact["period"])
        lines = [f"{first['region_name']}. Покрытие сохранённой статистики hh."]
        labels_by_periods = defaultdict(list)
        for indicator, periods in sorted(periods_by_indicator.items()):
            label = next(fact["name"] for fact in group if fact["indicator"] == indicator)
            labels_by_periods[tuple(sorted(set(periods)))].append(label)
        for periods, labels in sorted(labels_by_periods.items()):
            lines.append(f"{', '.join(labels)}. Доступные месяцы: {', '.join(periods)}.")
        docs.append({
            "id": f"coverage-{region}-hh", "region": region, "split": first["split"],
            "kind": "coverage", "text": "\n".join(lines), "fact_ids": [],
            "source_paths": [first["reference"]["path"]],
            "passports": [first["reference"]["passport"]],
        })
    return docs


def prepare(domain_dir: Path, plan_path: Path, output: Path):
    domain_dir = domain_dir.resolve()
    config_path = domain_dir / "domain.yaml"
    domain = read_yaml(config_path)
    if domain["schema_version"] != 1:
        raise ValueError("Неподдерживаемая версия домена")
    paths = domain["paths"]
    verified_inputs(domain_dir, paths)
    plan = read_yaml(plan_path)
    if set(plan["categories"]) != {"labor"}:
        raise ValueError("В этой реализации поддерживается категория labor")
    if plan["document_max_facts"] < 1:
        raise ValueError("document_max_facts должен быть положительным")
    regions = {row["slug"]: row for row in read_json(resolve_inside(domain_dir, paths["regions"]))}
    assigned = validate_split(plan, regions)
    passports = {(row["region"], row["id"]): row
                 for row in read_json(resolve_inside(domain_dir, paths["sources"]))}
    facts, missing = _extract_facts(domain_dir, paths, plan, assigned, regions, passports)
    documents = _make_documents(facts, plan["document_max_facts"])
    documents.extend(_coverage_documents(facts))
    for filename in plan["methodology"]:
        relative = (Path(paths["documents"]) / filename).as_posix()
        documents.append({
            "id": f"method-{Path(filename).stem.split('_')[0]}", "region": None,
            "split": "shared", "kind": "methodology",
            "text": resolve_inside(domain_dir, relative).read_text(encoding="utf-8-sig").strip(),
            "fact_ids": [], "source_paths": [relative], "passports": [],
        })
    if len({row["id"] for row in documents}) != len(documents):
        raise ValueError("Повторяющийся идентификатор документа")

    if output.exists():
        raise FileExistsError(f"Укажите свободный каталог: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="prepare-", dir=output.parent) as temp:
        target = Path(temp) / "corpus"
        target.mkdir()
        write_jsonl(target / "facts.jsonl", facts)
        write_jsonl(target / "documents.jsonl", documents)
        write_json(target / "splits.json", plan["splits"])
        manifest = {
            "domain": domain["domain"], "categories": plan["categories"],
            "input_sha256": {name: digest(resolve_inside(domain_dir, relative))
                             for name, relative in paths.items() if name in
                             ("source_manifest", "regions", "indicators", "datasets", "sources", "coverage")},
            "domain_config_sha256": digest(config_path), "plan_sha256": digest(plan_path),
            "methodology_sha256": {row["source_paths"][0]: digest(resolve_inside(
                domain_dir, row["source_paths"][0])) for row in documents if row["kind"] == "methodology"},
            "facts": len(facts), "documents": len(documents), "missing_values": missing,
            "facts_per_split": {split: sum(fact["split"] == split for fact in facts)
                                for split in plan["splits"]},
            "documents_per_split": {split: sum(doc["split"] == split for doc in documents)
                                    for split in (*plan["splits"], "shared")},
            "output_sha256": {name: digest(target / name) for name in
                              ("facts.jsonl", "documents.jsonl", "splits.json")},
        }
        write_json(target / "manifest.json", manifest)
        target.rename(output)
    return manifest

