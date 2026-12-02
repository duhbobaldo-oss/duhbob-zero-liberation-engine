"""Build the dated crisis dataset from four downloaded publisher files."""

import argparse
import calendar
import csv
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent
PRICE_FIELDS = {
    "brent": "Crude oil, Brent",
    "dubai_oil": "Crude oil, Dubai",
    "gas_europe": "Natural gas, Europe",
    "lng_japan": "Liquefied natural gas, Japan",
}
OBS_CUTOFF = "2026-10"
# Flags record occurrence; intensities rate the event known in that month.
# 0.2 = limited, 0.5 = moderate, 0.8–1.0 = major. Intermediate points
# distinguish scope within a tier. No subsequent prices enter these ratings.
REGISTRY = {
    # Month: (hazard, intervention, label, hazard_intensity, intervention_intensity)
    "1997-07": (1, 0, "Asian financial crisis begins", 0.65, 0.0),
    "1997-08": (0, 1, "IMF Thailand program", 0.0, 0.50),
    "1998-08": (1, 0, "Russian financial crisis", 0.80, 0.0),
    "2008-09": (1, 0, "Lehman collapse", 0.95, 0.0),
    "2008-10": (0, 1, "Financial stabilization measures", 0.0, 0.90),
    "2011-06": (0, 1, "IEA coordinated emergency oil release", 0.0, 0.55),
    "2014-03": (1, 0, "Crimea crisis", 0.65, 0.0),
    "2019-09": (1, 0, "Shock to Saudi oil supply", 0.85, 0.0),
    "2020-03": (1, 0, "Pandemic and abrupt economic disruption", 1.0, 0.0),
    "2020-04": (0, 1, "OPEC+ production agreement", 0.0, 0.85),
    "2022-02": (1, 0, "Full-scale Russian invasion of Ukraine", 1.0, 0.0),
    "2022-03": (0, 1, "IEA emergency oil release", 0.0, 0.55),
    "2022-04": (0, 1, "Second IEA oil release", 0.0, 0.75),
    "2022-07": (0, 1, "Black Sea Grain Initiative signed", 0.0, 0.65),
    "2023-07": (1, 0, "Black Sea Grain Initiative expires", 0.55, 0.0),
    "2023-11": (1, 0, "Red Sea commercial shipping crisis", 0.60, 0.0),
    "2024-04": (1, 0, "Direct Iran-Israel escalation", 0.65, 0.0),
    "2025-04": (1, 0, "US tariff announcement", 0.65, 0.0),
    "2025-06": (1, 1, "Iran-Israel war and June ceasefire", 0.85, 0.60),
    "2025-09": (1, 0, "Iran nuclear sanctions snapback", 0.50, 0.0),
    "2026-02": (1, 0, "Wider Iran war starts on February 28", 0.95, 0.0),
    "2026-03": (1, 1, "Gulf impacts and IEA release announcement", 1.0, 0.90),
    "2026-04": (1, 1, "Temporary ceasefire and continuing restrictions", 0.80, 0.60),
    "2026-06": (1, 1, "Renewed fighting and June memorandum", 0.85, 0.70),
    "2026-07": (1, 1, "Renewed exchange and indirect Doha talks", 0.80, 0.35),
    "2026-08": (1, 0, "Fragile arrangements and continuing restrictions", 0.60, 0.0),
    "2026-09": (1, 0, "Renewed strikes and Hormuz disruption", 0.85, 0.0),
    "2026-10": (1, 0, "Continuing disruption and reopening proposal", 0.70, 0.0),
    "2026-11": (1, 1, "Renewed exchanges and mediation", 0.75, 0.20),
}
VALUE_FIELDS = [*PRICE_FIELDS, "fao_food", "fao_cereals", "gscpi", "hormuz_daily", "hormuz_tanker_daily"]


def number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (ValueError, TypeError):
        return None


def prices(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook["Monthly Prices"].values
        for _ in range(4):
            next(rows)
        header = next(rows)
        columns = {
            field: next(i for i, label in enumerate(header) if str(label).startswith(prefix))
            for field, prefix in PRICE_FIELDS.items()
        }
        result = {}
        for row in rows:
            date = str(row[0])
            if re.fullmatch(r"\d{4}M\d{2}", date):
                result[date.replace("M", "-")] = {
                    field: number(row[i]) for field, i in columns.items()
                }
        return result
    finally:
        workbook.close()


def food(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        return {
            row[0]: {"fao_food": number(row[1]), "fao_cereals": number(row[4])}
            for row in reader if row and re.fullmatch(r"\d{4}-\d{2}", row[0])
        }


def supply_index(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        dates = next(reader)
        vintage = datetime(1899, 12, 30) + timedelta(days=int(dates[-1]))
        values = {}
        for row in reader:
            if row and row[0]:
                month = datetime.strptime(row[0], "%d-%b-%Y").strftime("%Y-%m")
                values[month] = {"gscpi": number(row[-1])}
        return values, vintage.date().isoformat()


def hormuz(path):
    source = json.loads(path.read_text(encoding="utf-8-sig"))
    if source.get("exceededTransferLimit") or source.get("error"):
        raise ValueError("PortWatch query is incomplete")
    by_month = defaultdict(list)
    dates = set()
    for row in source["features"]:
        item = row["attributes"]
        date = (item["year"], item["month"], item["day"])
        if date in dates or item["portid"] != "chokepoint6":
            raise ValueError(f"Unexpected or duplicate AIS record: {date}")
        dates.add(date)
        total, tanker = item["n_total"], item["n_tanker"]
        if not 0 <= tanker <= total:
            raise ValueError(f"Invalid AIS counts: {date}")
        by_month[f"{date[0]:04}-{date[1]:02}"].append((total, tanker))
    return {
        month: {
            "hormuz_daily": mean(pair[0] for pair in values),
            "hormuz_tanker_daily": mean(pair[1] for pair in values),
            "hormuz_days": len(values),
            "hormuz_calendar_days": calendar.monthrange(*map(int, month.split("-")))[1],
        }
        for month, values in sorted(by_month.items())
    }


def month_offset(month, origin):
    y, m = map(int, month.split("-"))
    oy, om = map(int, origin.split("-"))
    return 12 * (y - oy) + m - om


def write_table(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    wb = prices(args.inputs / "world-bank.xlsx")
    ffpi = food(args.inputs / "fao.csv")
    gscpi, vintage = supply_index(args.inputs / "gscpi.csv")
    maritime = hormuz(args.inputs / "hormuz.json")
    months = sorted(set(wb) | set(ffpi) | set(gscpi) | set(maritime) | set(REGISTRY))
    rows = []
    for month in months:
        d, u, event, hazard_intensity, intervention_intensity = REGISTRY.get(
            month, (0, 0, "", 0.0, 0.0),
        )
        if not (0.0 <= hazard_intensity <= 1.0 and 0.0 <= intervention_intensity <= 1.0
                and d == (hazard_intensity > 0.0) and u == (intervention_intensity > 0.0)):
            raise ValueError(f"Event intensities do not match the flags for {month}.")
        values = {**wb.get(month, {}), **ffpi.get(month, {}), **gscpi.get(month, {}), **maritime.get(month, {})}
        if month > OBS_CUTOFF:
            values = {key: value for key, value in values.items() if key.startswith("hormuz")}
        rows.append({
            "month": month, **values,
            "iran_k": month_offset(month, "2026-02"),
            "ukraine_k": month_offset(month, "2022-02"),
            "hazard": d, "intervention": u, "coded_event": event,
            "hazard_intensity": hazard_intensity, "intervention_intensity": intervention_intensity,
        })
    fields = ["month", *VALUE_FIELDS, "hormuz_days", "hormuz_calendar_days",
              "iran_k", "ukraine_k", "hazard", "intervention", "coded_event",
              "hazard_intensity", "intervention_intensity"]
    write_table(ROOT / "monthly-indicators.csv", fields, rows)
    annual = []
    for year in sorted({row["month"][:4] for row in rows}):
        current = [row for row in rows if row["month"][:4] == year and row["month"] <= OBS_CUTOFF]
        summary = {"year": year, "calendar_months_in_scope": len(current)}
        for field in VALUE_FIELDS:
            values = [row[field] for row in current if row.get(field) is not None]
            summary[field] = round(mean(values), 6) if values else None
            summary[f"{field}_months"] = len(values)
        annual.append(summary)
    write_table(ROOT / "annual-indicators.csv", list(annual[0]), annual)
    print(json.dumps({
        "source_counts": {"world_bank": len(wb), "fao": len(ffpi), "gscpi": len(gscpi)},
        "gscpi_vintage_reference": vintage,
        "hormuz_months": len(maritime), "hormuz_end": max(maritime),
        "hormuz_last_days": maritime[max(maritime)]["hormuz_days"],
        "published_monthly_rows": len(rows), "published_annual_rows": len(annual),
    }))


if __name__ == "__main__":
    main()
