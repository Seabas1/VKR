"""Единые определения показателей для сводок и карточки региона."""
from statistics import mean, median, quantiles

from source_data import divide, number
from steps import rosstat_values as rv

TOTAL_PER_CAPITA = "вклады всего на жителя, ₽"
HOUSEHOLD_PER_CAPITA = "вклады физлиц на жителя, ₽"
SERIES_LABELS = {
    "household_deposits_excl_escrow": "Вклады и другие средства физлиц без эскроу",
    "business_credit_debt": "Задолженность по кредитам юрлиц и ИП",
    "business_overdue_debt": "Просроченная задолженность по кредитам юрлиц и ИП",
    "business_overdue_share": "Доля просроченной задолженности юрлиц и ИП",
    "retail_turnover_ytd": "Оборот розницы в текущих ценах с начала года",
    "retail_turnover_month": "Оборот розницы в текущих ценах за месяц",
    "retail_volume_index": "Индекс физического объёма розничного оборота",
    "services_volume_index": "Индекс физического объёма платных услуг населению",
    "hh_index": "hh.индекс",
    "hh_active_vacancies": "Среднедневное число активных вакансий HH",
    "hh_active_resumes": "Среднедневное число активных резюме HH",
    "hh_offered_salary_median": "Медианная предлагаемая зарплата HH",
    "hh_expected_salary_median": "Медианная ожидаемая зарплата HH",
}


def shown(value, spec=".0f"):
    return format(value, spec) if value is not None else "—"


def population_base(tables, municipalities, observation_date):
    estimates = {}
    for year in (2010, 2015, 2020, 2022, 2023):
        value = rv.find(tables, "2.1", year=year)
        if value is not None and value > 0:
            estimates["%d-01-01" % (year + 1)] = value * 1000
    published = rv.find(tables, "1.1", label="Численность населения")
    if published is not None and published > 0:
        estimates["2024-01-01"] = published * 1000
    for row in municipalities:
        value = number(row.get("population"))
        if row.get("level") == "region" and row.get("as_of") and value:
            estimates.setdefault(row["as_of"], value)
    date = max((day for day in estimates if day <= observation_date), default=None)
    return date, estimates.get(date)


def deposits_per_resident(tables, municipalities, amounts):
    """Остатки вкладов (млн руб.) / население на ближайшую не более позднюю дату."""
    result = {}
    for year, (all_deposits, household_deposits) in amounts.items():
        population_date, population = population_base(tables, municipalities, year + "-01-01")
        values = []
        for value in (all_deposits, household_deposits):
            per_resident = divide(value * 1e6 if value is not None else None, population)
            values.append(round(per_resident) if per_resident is not None else None)
        result[year] = {"population_as_of": population_date, "all": values[0], "households": values[1]}
    return result


def positive_salary(value):
    salary = number(value)
    return salary if salary is not None and salary > 0 else None


def salary_metrics(rows, field="salary_min", rubles_only=False):
    salaries = sorted(value for row in rows if not rubles_only or row.get("currency") in ("RUR", "RUB")
                      if (value := positive_salary(row.get(field))) is not None)
    quartiles = quantiles(salaries, n=4) if len(salaries) >= 4 else (None, None, None)
    summary = {
        "min": salaries[0] if salaries else None, "q1": quartiles[0],
        "median": median(salaries) if salaries else None, "mean": mean(salaries) if salaries else None,
        "q3": quartiles[2], "max": salaries[-1] if salaries else None,
    }
    return {
        "with_salary": len(salaries), "with_salary_share": divide(len(salaries), len(rows)),
        "salary_rub": {key: round(value) if value is not None else None for key, value in summary.items()},
        "vacancies_above_100k": sum(value > 100000 for value in salaries),
    }


def sme_metrics(rows, tables, municipalities):
    by_size = {row["category"]: row for row in rows}
    if "total" not in by_size:
        return {}
    total = by_size["total"]
    sizes = {key: number(by_size.get(key, {}).get("enterprises")) for key in ("micro", "small", "medium")}
    enterprises = number(total["enterprises"])
    share = divide(sizes["micro"], enterprises)
    population_date, population = population_base(tables, municipalities, total["as_of"])
    density = divide(enterprises, population)
    return {"as_of": total["as_of"], **sizes,
            "enterprises": enterprises, "legal_entities": number(total["legal_entities"]),
            "entrepreneurs": number(total["entrepreneurs"]),
            "micro_share_pct": round(100 * share, 2) if share is not None else None,
            "per_10000_residents": round(10000 * density, 2) if density is not None else None,
            "population_as_of": population_date}


def municipal_metrics(rows):
    municipalities = [r for r in rows if r.get("level") == "municipality" and number(r.get("population")) is not None]
    if not municipalities:
        return {}
    largest = max(municipalities, key=lambda row: number(row["population"]))
    region = next((r for r in rows if r.get("level") == "region" and r.get("as_of") == largest["as_of"]), {})
    return {"as_of": largest["as_of"], "municipalities": len(municipalities),
            "region_population": number(region.get("population")),
            "largest_municipality": {"name": largest["municipality"], "code": largest["code"],
                                     "population": number(largest["population"])}}


def bank_metrics(rows):
    debt = {row["period"]: number(row["value"]) for row in rows if row["indicator"] == "business_credit_debt"}
    shares = []
    for row in rows:
        if row["indicator"] == "business_overdue_debt":
            ratio = divide(number(row["value"]), debt.get(row["period"]))
            if ratio is not None:
                shares.append({**row, "indicator": "business_overdue_share", "value": round(100 * ratio, 3), "unit": "%"})
    return sorted(rows + shares, key=lambda row: (row["period"], row["indicator"]))


def market_metrics(rows):
    totals = {row["period"]: number(row["value"]) for row in rows if row["indicator"] == "retail_turnover_ytd"}
    monthly = []
    for row in rows:
        if row["indicator"] == "retail_turnover_ytd":
            year, month = row["period"].split("-")
            previous = 0 if month == "01" else totals.get("%s-%02d" % (year, int(month) - 1))
            current = totals[row["period"]]
            if previous is not None and current is not None and current >= previous:
                monthly.append({**row, "indicator": "retail_turnover_month", "period_kind": "месяц",
                                "value": round(current - previous, 6)})
    return sorted(rows + monthly, key=lambda row: (row["period"], row["indicator"]))


def latest_series(rows):
    series = {}
    for row in sorted(rows, key=lambda entry: entry["period"]):
        key = row["indicator"]
        value = number(row["value"])
        if value is not None:
            series[key] = {"label": SERIES_LABELS[key], "period": row["period"], "value": value,
                           "unit": row["unit"], "source": row["source"]}
    return series
