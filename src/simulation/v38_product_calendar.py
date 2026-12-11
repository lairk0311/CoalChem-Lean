"""Finished-product supply under a project commissioning roadmap, in 10,000 tonnes."""
import csv
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/v38/product_calendar.json"
REGISTER = ROOT / "experiments/v37/project_register.csv"
DAYS_PER_YEAR = 365


@dataclass(frozen=True)
class Project:
    project_id: str
    project_name: str
    group: str
    capacity_wan_tpy: float
    entry_date: date | None

    def is_online(self, day):
        return self.group == "incumbent" or (self.entry_date is not None and self.entry_date <= day)

    def service_days(self, start, days):
        if self.is_online(start):
            return days
        if self.entry_date is None:
            return 0
        return max(0, days - (self.entry_date - start).days)


def annual_shortfall(balance):
    """Remaining domestic-and-imported crude supply has no coal-derived product in it."""
    remaining_crude = balance["domestic_crude"] + balance["crude_imports"] - balance["route_exposed_crude"]
    return max(0., balance["refined_product_consumption"] - remaining_crude * balance["refined_product_yield"])


def load_projects(reserve_years):
    with REGISTER.open(encoding="utf-8", newline="") as source:
        register = list(csv.DictReader(source))
    if set(reserve_years) - {row["project_id"] for row in register}:
        raise ValueError("Commissioning schedule contains an unknown project ID.")
    projects = []
    for row in register:
        project_id = row["project_id"]
        if project_id in reserve_years:
            group = "reserve"
            year = reserve_years[project_id]
            day = date(year, 12, 31) if year is not None else None
        elif row["status"] == "operating":
            group, day = "incumbent", None
        elif row["status"] in {"construction", "approved"}:
            group, day = "construction_approved", date.fromisoformat(row["target_date"])
        else:
            continue
        projects.append(Project(project_id, row["project_name"], group, float(row["capacity_wan_tpy"]), day))
    if len({p.project_id for p in projects}) != len(projects):
        raise ValueError("Project identifiers must be unique.")
    return projects


def generate_product_tables(output_dir):
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    yearly_gap = annual_shortfall(config["national_balance_wan_tpy"])
    calendars, annuals, windows, project_windows = [], [], [], []
    for scenario, reserve_years in config["reserve_opening_years"].items():
        projects = load_projects(reserve_years)
        for p in projects:
            calendars.append({"scenario": scenario, "project_id": p.project_id, "project_name": p.project_name,
                              "group": p.group, "capacity_wan_tpy": p.capacity_wan_tpy,
                              "entry_date": p.entry_date.isoformat() if p.entry_date else ""})
        for year in range(config["first_year"], config["last_year"] + 1):
            jan, dec = date(year, 1, 1), date(year, 12, 31)
            year_days = (dec - jan).days + 1
            opening = sum(p.capacity_wan_tpy for p in projects if p.is_online(jan))
            closing = sum(p.capacity_wan_tpy for p in projects if p.is_online(dec))
            supplied = sum(p.capacity_wan_tpy * p.service_days(jan, year_days) for p in projects) / DAYS_PER_YEAR
            gap = yearly_gap * year_days / DAYS_PER_YEAR
            annuals.append({"scenario": scenario, "year": year, "opening_capacity_wan_tpy": opening,
                            "added_capacity_wan_tpy": closing - opening, "closing_capacity_wan_tpy": closing,
                            "annual_supply_wan_t": supplied, "annual_gap_wan_t": gap,
                            "annual_remaining_wan_t": max(0., gap - supplied),
                            "annual_coverage": min(supplied / gap, 1.) if gap > 0 else 1.})
            start = date(year, 7, 1)
            for days in (30, 90):
                total = 0.
                for p in projects:
                    active = p.service_days(start, days)
                    quantity = p.capacity_wan_tpy * active / DAYS_PER_YEAR
                    total += quantity
                    if scenario == "baseline":
                        project_windows.append({"scenario": scenario, "year": year, "project_id": p.project_id,
                                                "start_date": start.isoformat(), "window_days": days,
                                                "service_days": active, "supply_wan_t": quantity})
                gap = yearly_gap * days / DAYS_PER_YEAR
                windows.append({"scenario": scenario, "year": year, "start_date": start.isoformat(),
                                "window_days": days, "supply_wan_t": total, "gap_wan_t": gap,
                                "remaining_wan_t": max(0., gap - total),
                                "coverage": min(total / gap, 1.) if gap > 0 else 1.})

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("project_calendar", calendars), ("annual_capacity", annuals),
                           ("window_supply", windows), ("baseline_project_windows", project_windows)):
        pd.DataFrame(rows).to_csv(output_dir / f"{filename}.csv", index=False, lineterminator="\n",
                                  float_format="%.12g")
