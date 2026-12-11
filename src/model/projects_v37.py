"""Dated project opportunities from the November 2026 Chinese CTL register."""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REGISTER = ROOT / "experiments/v37/project_register.csv"
SCHEDULES = {
    "table_targets": "表列目标兑现",
    "hami_late": "仅哈密延期",
    "no_rongsheng": "仅荣盛期内未投产",
    "no_yili_blending": "仅伊犁无合格调和通道",
}
HAMI_DELAY_DATE = date(2030, 1, 1)


def load_projects(schedule="table_targets"):
    if schedule not in SCHEDULES:
        raise ValueError(f"Unknown commissioning scenario {schedule!r}.")
    register = pd.read_csv(REGISTER).set_index("project_id", verify_integrity=True)
    roster = register.loc[register.incumbent_year.notna() | register.target_date.notna()].copy()
    period = int(roster.review_slot.max()) + 1
    if schedule == "no_rongsheng":
        roster = roster.drop("rongsheng")
    if schedule == "hami_late":
        roster.loc["hami", "target_date"] = HAMI_DELAY_DATE.isoformat()

    original = pd.read_csv(ROOT / "experiments/v34/projects.csv").set_index("project_id")
    roster = roster.sort_values("review_slot").join(original[[
        "normal_load", "response_days", "operating_days", "diesel_share", "diesel_share_basis",
    ]])
    roster["design_capacity_tpy"] = roster.capacity_wan_tpy * 10_000
    roster["pipeline"] = roster.target_date.notna()
    starts = pd.to_datetime(roster.target_date)
    roster["commission_year"] = starts.dt.year.fillna(roster.incumbent_year).astype(int)
    roster["first_unavailable_year"] = roster.commission_year + 30
    roster["review_period"] = period
    roster["review_slot"] = roster.review_slot.astype(int)
    direct = roster.loc["shenhua_erdos", "diesel_share"]
    indirect = roster.loc["ningmei", "diesel_share"]
    parameters = {
        "yitai_yili": (.3724, "37.24_wan_t_design_component_per_100_wan_t_nameplate_if_blended"),
        "yulin_direct": (direct, "existing_direct_route_proxy"),
        "hami": ((320 * direct + 80 * indirect) / 400, "existing_routes_320_direct_80_indirect_proxy"),
        "ordos_upgrade": ((220 * direct + 80 * indirect) / 300, "existing_routes_220_direct_80_indirect_proxy"),
        "rongsheng": (indirect, "existing_indirect_route_proxy"),
    }
    if schedule == "no_yili_blending":
        parameters["yitai_yili"] = (0., "no_certified_blending_channel")
    for project_id in roster.index[roster.pipeline]:
        roster.loc[project_id, ["diesel_share", "diesel_share_basis"]] = parameters[project_id]
        roster.loc[project_id, ["normal_load", "response_days", "operating_days"]] = (.90, 5, 330)
    if "rongsheng" in roster.index:
        roster.loc["rongsheng", "operating_days"] = 8000 / 24
    return roster.reset_index()


def opening_calendar(projects, year):
    """End-of-year registration, calendar operating time and July tender eligibility."""
    opening_year = projects.commission_year.to_numpy()
    starts = np.array([date.fromisoformat(s) if isinstance(s, str) else date(int(y), 1, 1)
                       for s, y in zip(projects.target_date, opening_year)], dtype="datetime64[D]")
    first = np.datetime64(f"{year}-01-01")
    end = np.datetime64(f"{year + 1}-01-01")
    share = np.clip((end - np.maximum(starts, first)) / (end - first), 0., 1.)
    return share, starts <= np.datetime64(f"{year}-07-01")
