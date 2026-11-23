"""来源表读取与基础校验。

所有 CSV 均为馆方提供的虚构业务资料；空字段表示来源未提供或不适用。
本模块只做结构性校验（表头、键、外键、枚举），不做业务推断。
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

TABLE_FIELDS = {
    "connections": ["layout", "origin", "dest", "base_minutes", "access", "state"],
    "services": [
        "exhibit", "area_base", "area_trial", "experience",
        "alternatives", "crowd_capacity", "spillover",
    ],
    "calendar": ["day", "layout", "exhibit", "area", "from_minute",
                 "to_minute", "open_state", "activity"],
    "visits": ["visit", "day", "layout", "mobility", "people", "ended", "sample_set"],
    "positions": ["ping", "visit", "member", "minute", "zone", "signal"],
    "spotchecks": ["observation", "visit", "start", "end", "area", "reason",
                   "spillover_confirmed"],
    "plans": ["plan", "state", "robots_zone", "shared_room", "talk_zone",
              "observed_from", "observed_through"],
    "rules": ["scope", "min_retained", "max_queue_minutes", "window_minutes"],
}

ZONES = ["I", "E", "F", "G", "C", "X"]
EXHIBITS = ["robots", "optics", "workshop", "restroom", "talk"]
MOBILITY_ALL = "any"
MOBILITY_STEP_FREE = "step_free"


@dataclass(frozen=True)
class Bundle:
    """一次性读入的全部来源表（字符串已转换为数值/布尔）。"""

    connections: list[dict]
    services: dict[str, dict]
    calendar: list[dict]
    visits: dict[str, dict]
    positions: list[dict]
    spotchecks: list[dict]
    plans: list[dict]
    rules: dict[str, dict]

    def visits_in(self, layout: str) -> list[dict]:
        return [v for v in self.visits.values() if v["layout"] == layout]


def _read_table(path: Path, fields: list[str]) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != fields:
            raise ValueError(f"{path.name} 表头与资料约定不符: {reader.fieldnames}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path.name} 为空")
    for row in rows:
        if None in row or any(v is None for v in row.values()):
            raise ValueError(f"{path.name} 存在缺列行")
    return rows


def load_bundle(data_dir: str | Path) -> Bundle:
    data_dir = Path(data_dir)
    raw = {name: _read_table(data_dir / f"{name}.csv", fields)
           for name, fields in TABLE_FIELDS.items()}

    connections = [{
        "layout": r["layout"], "origin": r["origin"], "dest": r["dest"],
        "base_minutes": int(r["base_minutes"]), "access": r["access"],
        "state": r["state"],
    } for r in raw["connections"]]

    services: dict[str, dict] = {}
    for r in raw["services"]:
        services[r["exhibit"]] = {
            "exhibit": r["exhibit"],
            "area_base": r["area_base"], "area_trial": r["area_trial"],
            "experience": r["experience"],
            "alternatives": tuple(filter(None, r["alternatives"].split("|"))),
            "crowd_capacity": int(r["crowd_capacity"]),
            "spillover": r["spillover"],
        }

    calendar = [{
        "day": r["day"], "layout": r["layout"], "exhibit": r["exhibit"],
        "area": r["area"], "from_minute": int(r["from_minute"]),
        "to_minute": int(r["to_minute"]), "open_state": r["open_state"],
        "activity": r["activity"],
    } for r in raw["calendar"]]

    visits: dict[str, dict] = {}
    for r in raw["visits"]:
        visits[r["visit"]] = {
            "visit": r["visit"], "day": r["day"], "layout": r["layout"],
            "mobility": r["mobility"], "people": int(r["people"]),
            "ended": r["ended"], "sample_set": r["sample_set"],
        }

    positions = [{
        "ping": r["ping"], "visit": r["visit"], "member": int(r["member"]),
        "minute": int(r["minute"]), "zone": r["zone"], "signal": r["signal"],
    } for r in raw["positions"]]

    spotchecks = [{
        "observation": r["observation"], "visit": r["visit"],
        "start": int(r["start"]), "end": int(r["end"]), "area": r["area"],
        "reason": r["reason"],
        "spillover_confirmed": r["spillover_confirmed"] == "True",
    } for r in raw["spotchecks"]]

    plans = [{
        "plan": r["plan"], "state": r["state"], "robots_zone": r["robots_zone"],
        "shared_room": r["shared_room"], "talk_zone": r["talk_zone"],
        "observed_from": r["observed_from"] or None,
        "observed_through": r["observed_through"] or None,
    } for r in raw["plans"]]

    rules = {r["scope"]: {
        "scope": r["scope"], "min_retained": float(r["min_retained"]),
        "max_queue_minutes": int(r["max_queue_minutes"]),
        "window_minutes": int(r["window_minutes"]),
    } for r in raw["rules"]}

    bundle = Bundle(connections, services, calendar, visits, positions,
                    spotchecks, plans, rules)
    _validate_references(bundle)
    return bundle


def _validate_references(bundle: Bundle) -> None:
    visit_ids = set(bundle.visits)
    for p in bundle.positions:
        if p["visit"] not in visit_ids:
            raise ValueError(f"定位点 {p['ping']} 引用未知 visit")
        if p["zone"] not in ZONES:
            raise ValueError(f"定位点 {p['ping']} 出现未知区域 {p['zone']}")
        if p["signal"] not in {"direct", "edge"}:
            raise ValueError(f"定位点 {p['ping']} 信号类型异常")
    for s in bundle.spotchecks:
        if s["visit"] not in visit_ids:
            raise ValueError(f"抽记 {s['observation']} 引用未知 visit")
        if s["reason"] not in {"engaged", "passing", "queue"}:
            raise ValueError(f"抽记 {s['observation']} reason 异常")
    for v in bundle.visits.values():
        if v["mobility"] not in {MOBILITY_ALL, MOBILITY_STEP_FREE}:
            raise ValueError(f"visit {v['visit']} mobility 异常")
        if v["sample_set"] not in {"regular", "held_out"}:
            raise ValueError(f"visit {v['visit']} sample_set 异常")
    for c in bundle.connections:
        if c["access"] not in {"step_free", "step_only"}:
            raise ValueError("connections access 枚举异常")
        if c["state"] not in {"open", "closed"}:
            raise ValueError("connections state 枚举异常")
    for ex, s in bundle.services.items():
        for alt in s["alternatives"]:
            if alt not in bundle.services:
                raise ValueError(f"services {ex} 的替代 {alt} 未登记")
