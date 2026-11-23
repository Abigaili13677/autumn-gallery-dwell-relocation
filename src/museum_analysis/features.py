"""家庭级特征工程与跨区域可比指标。

可比性处理
----------
- 各区域停留统一用“家庭在场分钟数 / 家庭被观察分钟数”的占比，
  消除不同 visit 采样长度差异；成员同区不重复累加（在 episodes 层合并）。
- 区域间比较同时给出按观测覆盖归一的强度（每观察分钟停留分钟），
  避免面积/覆盖不同的区域被直接拿总量排序。
- 排队分钟单列，不混入停留，防止把等待算成受欢迎度。
- 特征只使用定位与排期证据；spotchecks 留给独立校验，不进聚类特征，
  避免“用同一批证据训练又用同一批证据验收”。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .episodes import FamilyEpisode, stay_minutes_by_zone, queue_minutes_by_zone
from .io import Bundle, ZONES

FEATURE_ZONES = ["I", "E", "F", "G", "C"]  # X 为出口通道，不参与分型
SESSION_EXHIBITS = ("workshop", "talk")


@dataclass
class FeatureRow:
    visit: str
    layout: str
    day: str
    mobility: str
    people: int
    sample_set: str
    complete: bool
    values: np.ndarray
    names: tuple[str, ...]

    def as_dict(self) -> dict:
        return {name: float(value) for name, value in zip(self.names, self.values)}


def _exhibit_area(bundle: Bundle, layout: str, exhibit: str) -> str:
    svc = bundle.services[exhibit]
    return svc["area_trial"] if layout == "trial" else svc["area_base"]


def build_feature_row(visit: dict, ep: FamilyEpisode, bundle: Bundle) -> FeatureRow:
    stays = stay_minutes_by_zone(ep)
    queues = queue_minutes_by_zone(ep)
    observed = max(ep.observed_minutes, 1)
    names: list[str] = []
    values: list[float] = []

    # 1) 区域停留占比（观测覆盖归一，区域间可比）
    for z in FEATURE_ZONES:
        names.append(f"stay_share_{z}")
        values.append(stays.get(z, 0) / observed)

    # 2) 排队占比（单列）
    for z in FEATURE_ZONES:
        names.append(f"queue_share_{z}")
        values.append(queues.get(z, 0) / observed)

    # 3) 经过占比（区分“路过”与“停留”）
    pass_minutes: dict[str, int] = {z: 0 for z in FEATURE_ZONES}
    for iv in ep.passes:
        if iv.zone in pass_minutes:
            pass_minutes[iv.zone] += iv.minutes
    for z in FEATURE_ZONES:
        names.append(f"pass_share_{z}")
        values.append(pass_minutes[z] / observed)

    # 4) 体验维度：动手类 vs 讲解类的投入，以及休息/入口占用
    hands_on = sum(stays.get(_exhibit_area(bundle, visit["layout"], ex), 0)
                   for ex in ("robots", "optics"))
    guided = sum(stays.get(_exhibit_area(bundle, visit["layout"], ex), 0)
                 for ex in ("workshop", "talk"))
    names += ["hands_on_share", "guided_share", "rest_share", "entry_share"]
    values += [
        hands_on / observed,
        guided / observed,
        stays.get("E", 0) / observed,
        stays.get("I", 0) / observed,
    ]

    # 5) 整场讲解参与数与停留点数量（节奏指标）
    names += ["sessions_joined", "stay_count", "zone_breadth", "span_minutes"]
    covered_zones = sum(1 for z in FEATURE_ZONES if stays.get(z, 0) > 0)
    values += [
        float(len(ep.sessions)),
        float(len(ep.stays)),
        float(covered_zones),
        float(ep.span_minutes),
    ]

    return FeatureRow(
        visit=visit["visit"], layout=visit["layout"], day=visit["day"],
        mobility=visit["mobility"], people=visit["people"],
        sample_set=visit["sample_set"], complete=ep.complete,
        values=np.array(values, dtype=float), names=tuple(names),
    )


def build_feature_matrix(bundle: Bundle, episodes: dict[str, FamilyEpisode]
                         ) -> list[FeatureRow]:
    rows = [build_feature_row(bundle.visits[vid], ep, bundle)
            for vid, ep in episodes.items()]
    rows.sort(key=lambda r: r.visit)
    return rows


def matrix(rows: list[FeatureRow]) -> np.ndarray:
    return np.vstack([r.values for r in rows])


def standardize(rows: list[FeatureRow], mean: np.ndarray | None = None,
                std: np.ndarray | None = None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = matrix(rows)
    if mean is None:
        mean = x.mean(axis=0)
    if std is None:
        std = x.std(axis=0)
        std[std == 0] = 1.0
    return (x - mean) / std, mean, std
