"""V3.13.1 project registry with the public construction calendar.

Fixes the turn-49 audit error: the V3.11/V3.13 cohort mistakenly listed the
Yitai Yili 1.0 Mt/yr plant (UNDER CONSTRUCTION, first output planned for
2027-H1) as the 8th OPERATING project.  The operating cohort is SEVEN
plants totalling 8.59 Mt/yr; under-construction plants enter the cohort
per the public schedule, and reserve projects never enter the game
(their evidence grade and schedule risk are too high) -- they only scale
the coverage stress test.

Sources: user audit memo tables 1-3 (NEA / MEE / NDRC / company filings,
cross-checked against the V3.6/V3.7 project calendars already in this
repo, which always carried yitai_yili as an entrant, never as operating).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.model.parameters import ModelParams
from src.model.v313_payoff import V313Cohort

# --- Operating cohort: SEVEN plants (user memo table 1) ----------------------
# Capacity = public nameplate ("按项目公称规模统计"), tonnes of liquid fuel/yr.
OPERATING_PROJECTS: tuple[tuple[str, str, float], ...] = (
    ("ningmei", "神华宁煤煤间接液化", 4_000_000.0),
    ("yitai_hangjin", "伊泰杭锦旗120万吨", 1_200_000.0),
    ("shenhua_erdos", "神华鄂尔多斯直接液化一期", 1_080_000.0),
    ("yk_future", "兖矿煤间接液化示范", 1_000_000.0),
    ("luan", "潞安油化电热一体化一期", 1_000_000.0),
    ("yitai_demo", "伊泰16万吨示范", 160_000.0),
    ("yc_yulin", "延长石油榆林合成气制油", 150_000.0),
)


@dataclass(frozen=True)
class UnderConstructionProject:
    """One under-construction / approved-but-not-started plant."""

    project_id: str
    name: str
    capacity_t_year: float
    entry_year: float            # scheduled full-capacity year (decimal, baseline)
    optimistic_year: float
    conservative_year: float
    first_year_load: float = 0.7  # ramp: effective share of K_i in the entry year
    note: str = ""


UNDER_CONSTRUCTION: tuple[UnderConstructionProject, ...] = (
    UnderConstructionProject(
        "yitai_yili", "伊泰伊犁100万吨示范", 1_000_000.0, 2027.5, 2027.25, 2028.0,
        note="中科合成油2026-06: 2026年底中交, 2027H1投料产出产品",
    ),
    UnderConstructionProject(
        "hami", "国能哈密一阶段煤制油", 4_000_000.0, 2028.0, 2027.75, 2028.5,
        note="直接320+间接80; 暂定2027年底建成, 长江证券2026-10研报提示进度不及预期",
    ),
    UnderConstructionProject(
        "yulin_direct", "国能榆林后续直接液化", 2_160_000.0, 2029.5, 2029.4, 2029.75,
        note="青矩技术2026-09: 计划2029年6月投产",
    ),
    UnderConstructionProject(
        "ordos_upgrade", "国能鄂尔多斯煤液化升级示范", 3_000_000.0, 2029.75, 2029.6, 2030.0,
        note="已核准拟2026Q4开工, 建设周期约35个月, 2029下半年建成投运",
    ),
)


@dataclass(frozen=True)
class ReserveProject:
    """One reserve / planned project -- NEVER enters the evolutionary game."""

    project_id: str
    name: str
    capacity_t_year: float
    baseline_year: float
    optimistic_year: float
    conservative_year: float
    note: str = ""


RESERVE_PROJECTS: tuple[ReserveProject, ...] = (
    ReserveProject(
        "rongsheng", "荣盛（内蒙古）煤制油一期", 3_000_000.0, 2029.0, 2028.0, 2030.5,
        note="2026-07环评公示, 无核准开工官宣; 2029为市场预期情景",
    ),
    ReserveProject(
        "shidai", "陕西时代能源煤间接液化一期", 2_000_000.0, 2033.0, 2032.0, 2034.5,
        note="2026-09首次环评公示, 公开渠道无官方时间表",
    ),
    ReserveProject(
        "hami_reserve", "哈密600万吨战略储备盘子", 6_000_000.0, 2034.0, 2033.0, 2035.5,
        note="规划储备集合口径, 十五五末力争布局落地; 独立于国能哈密400万吨在建项目",
    ),
)


def build_cohort_from(
    project_rows: tuple[tuple[str, str, float], ...], params: ModelParams
) -> V313Cohort:
    """Generic cohort builder -- identical accounting to build_v313_cohort.

    rel_capacity r_i = K_i / mean(K) and F_i = 1.6M * r_i are recomputed for
    whatever project set is passed in, exactly as build_v313_cohort does for
    the (now corrected) registry, so the degenerate case (old 8-plant set)
    reproduces the V3.13 cohort field by field.
    """
    caps = np.array([row[2] for row in project_rows], dtype=float)
    rel = caps / caps.mean()
    return V313Cohort(
        n_projects=len(caps),
        project_ids=tuple(row[0] for row in project_rows),
        project_names=tuple(row[1] for row in project_rows),
        capacity_t_year=caps,
        rel_capacity=rel,
        maintenance_cost_yuan=(
            params.fixed_maintenance_cost_yuan_per_project_year * rel
        ),
        maintenance_env_yuan=(
            params.maintenance_environmental_damage_yuan_per_project_year * rel
        ),
    )


def build_operating_cohort(params: ModelParams) -> V313Cohort:
    """The corrected T0 baseline cohort: seven operating plants, 8.59 Mt/yr."""
    return build_cohort_from(OPERATING_PROJECTS, params)


@dataclass(frozen=True)
class CalendarPeriod:
    """One schedule period: the cumulative set of plants with full capacity."""

    label: str
    year: float
    project_rows: tuple[tuple[str, str, float], ...]
    entered: tuple[str, ...] = ()   # ids newly reaching full capacity this period

    @property
    def total_capacity(self) -> float:
        return float(sum(row[2] for row in self.project_rows))


def calendar_periods(hami_year: float = 2028.0) -> list[CalendarPeriod]:
    """T0..T4 following the construction schedule (baseline years).

    Periods split at each entry event; hami_year shifts T2's label only
    (optimistic 2027.75 / baseline 2028.0 / conservative 2028.5), keeping
    the period count and membership fixed so scenario comparisons stay
    period-aligned.
    """
    rows = list(OPERATING_PROJECTS)
    periods = [
        CalendarPeriod("T0", 2026.9, tuple(rows), ()),
    ]
    # Entry events ordered by their effective (possibly shifted) years.
    events: list[tuple[float, str]] = [
        (2027.5, "yitai_yili"),
        (hami_year, "hami"),
        (2029.5, "yulin_direct"),
        (2029.75, "ordos_upgrade"),
    ]
    for k, (year, project_id) in enumerate(sorted(events), start=1):
        project = next(p for p in UNDER_CONSTRUCTION if p.project_id == project_id)
        rows.append((project.project_id, project.name, project.capacity_t_year))
        label = {"yitai_yili": "T1", "hami": "T2",
                 "yulin_direct": "T3", "ordos_upgrade": "T4"}[project_id]
        periods.append(CalendarPeriod(label, year, tuple(rows), (project_id,)))
    return periods


def first_year_effective_capacity(period: CalendarPeriod) -> float:
    """Fleet capacity in the FIRST year after the period's entries (ramp-down).

    Plants entering this period contribute first_year_load * K_i in their
    first calendar year; everything already operating contributes K_i.
    """
    total = 0.0
    entered = set(period.entered)
    for project_id, _, capacity in period.project_rows:
        if project_id in entered:
            project = next(p for p in UNDER_CONSTRUCTION if p.project_id == project_id)
            total += project.first_year_load * capacity
        else:
            total += capacity
    return total
