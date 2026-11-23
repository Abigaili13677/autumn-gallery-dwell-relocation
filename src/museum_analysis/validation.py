"""独立人工记录(spotchecks)与留出开放日(held_out)校验。

spotchecks 不参与特征与聚类，只用于检验定位推断的判定质量：
- engaged 抽记应与定位“停留”同区同窗；
- passing 抽记应与“经过/短停留”一致，不应被误判为长停留；
- queue 抽记应进入排队证据，且不被计入受欢迎度停留。
输出每类判定的一致率与置信区间（Wilson），并按布局分组比较。
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from .episodes import FamilyEpisode
from .io import Bundle


def wilson_interval(success: int, total: int, z: float = 1.96
                    ) -> tuple[float, float, float]:
    if total == 0:
        return float("nan"), float("nan"), float("nan")
    phat = success / total
    denom = 1 + z * z / total
    center = (phat + z * z / (2 * total)) / denom
    half = z * math.sqrt(phat * (1 - phat) / total
                         + z * z / (4 * total * total)) / denom
    return phat, max(0.0, center - half), min(1.0, center + half)


@dataclass
class CheckResult:
    reason: str
    layout: str
    total: int
    consistent: int
    rate: float
    ci_low: float
    ci_high: float


def _overlaps(intervals, area: str, start: int, end: int) -> bool:
    return any(iv.zone == area and not (iv.end < start or iv.start > end)
               for iv in intervals)


def validate_against_spotchecks(bundle: Bundle,
                                episodes: dict[str, FamilyEpisode]
                                ) -> list[CheckResult]:
    grouped: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for s in bundle.spotchecks:
        ep = episodes[s["visit"]]
        layout = bundle.visits[s["visit"]]["layout"]
        if s["reason"] == "engaged":
            ok = _overlaps(ep.stays, s["area"], s["start"], s["end"])
        elif s["reason"] == "passing":
            # 人工 passing：事件判定应把同窗定位降级/识别为经过
            ok = _overlaps(ep.passes, s["area"], s["start"], s["end"])
        else:  # queue
            ok = _overlaps(ep.queues, s["area"], s["start"], s["end"])
        grouped[(s["reason"], layout)].append(ok)

    out: list[CheckResult] = []
    for (reason, layout), flags in sorted(grouped.items()):
        total = len(flags)
        success = sum(flags)
        rate, lo, hi = wilson_interval(success, total)
        out.append(CheckResult(reason, layout, total, success,
                               round(rate, 4), round(lo, 4), round(hi, 4)))
    return out
