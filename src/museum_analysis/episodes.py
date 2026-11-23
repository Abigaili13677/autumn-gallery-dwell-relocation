"""家庭级事件证据判定：停留、经过、排队、整场活动参与、空档解释。

证据层级（可复核、可追溯到具体 ping/observation）
--------------------------------------------------
A. 定位直证：同一成员在同一区域有覆盖时间窗 >= STAY_MINUTES 的采样
   （两次 ping 之间的间隔按“在场”处理，符合采样点而非事件点的约定）。
B. 人工直证：spotchecks 4 分钟窗口与家庭定位覆盖同一区域；
   reason=engaged/queue/passing 由人工登记，独立于定位流。
C. 单点旁证：该区域仅有一次 ping，只能支持“经过”，不支持“停留”。
D. 无观察：空档区间不产生任何在场认定。

家庭合并规则
------------
家庭成员分开再会合仍属同一 visit；家庭在某分钟对某区域的在场
取成员并集，同一区域同一时间不重复累加（避免把成员经过累加成家庭停留）。
停留强度用“家庭在场分钟数”，参与人数只作辅助字段。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .io import Bundle, ZONES
from .network import LayoutNetwork

# 两次同区采样至少跨过的分钟数才构成停留直证（抽样约每 2 分钟一次）。
STAY_MINUTES = 4
# 判定“整场参与”：讲解窗口内家庭在该区的覆盖分钟数达到整场口径。
# 采样约每 2 分钟一次、家庭可短暂分开，数据中窗口覆盖上限约 9/30 分钟，
# 因此采用固定 8 分钟（覆盖窗口的约 1/4，且显著高于路过水平）作为整场口径。
SESSION_MIN_MINUTES = 8
# 空档解释：允许的最大无信号分钟数，超过则不做路线内插。
GAP_FEASIBLE_TOLERANCE = 2


@dataclass
class Interval:
    start: int
    end: int  # 闭区间末分钟
    zone: str
    members: tuple[int, ...]
    kind: str          # stay | pass | gap
    evidence: str      # position | spotcheck | both | inferred | none
    detail: str = ""

    @property
    def minutes(self) -> int:
        return self.end - self.start + 1


@dataclass
class FamilyEpisode:
    visit: str
    stays: list[Interval] = field(default_factory=list)
    passes: list[Interval] = field(default_factory=list)
    queues: list[Interval] = field(default_factory=list)
    sessions: list[dict] = field(default_factory=list)
    gaps: list[Interval] = field(default_factory=list)
    observed_minutes: int = 0
    span_minutes: int = 0
    complete: bool = False
    gap_reasons: dict[str, int] = field(default_factory=dict)


def _member_segments(visit_positions: list[dict]) -> dict[int, list[tuple[int, int, str, str]]]:
    """按成员把连续同区 ping 合并成 (start,end,zone,evidence) 段。"""
    by_member: dict[int, list[dict]] = {}
    for p in visit_positions:
        by_member.setdefault(p["member"], []).append(p)
    segments: dict[int, list[tuple[int, int, str, str]]] = {}
    for member, pings in by_member.items():
        pings.sort(key=lambda r: r["minute"])
        member_segments: list[tuple[int, int, str, str]] = []
        for p in pings:
            if (member_segments and member_segments[-1][2] == p["zone"]
                    and p["minute"] <= member_segments[-1][1] + 2):
                start, _, zone, _ = member_segments[-1]
                member_segments[-1] = (start, p["minute"], zone, "position")
            else:
                member_segments.append((p["minute"], p["minute"], p["zone"], "position"))
        segments[member] = member_segments
    return segments


def _family_zone_intervals(segments: dict[int, list[tuple[int, int, str, str]]]
                           ) -> dict[str, list[tuple[int, int, frozenset[int]]]]:
    """成员并集：同区域重叠/相邻的成员段合并为家庭区间，保留在场成员集合。"""
    by_zone: dict[str, list[tuple[int, int, frozenset[int]]]] = {}
    for member, segs in segments.items():
        for start, end, zone, _ in segs:
            by_zone.setdefault(zone, []).append((start, end, frozenset({member})))
    merged: dict[str, list[tuple[int, int, frozenset[int]]]] = {}
    for zone, ivs in by_zone.items():
        ivs.sort()
        out: list[tuple[int, int, frozenset[int]]] = []
        for start, end, members in ivs:
            if out and start <= out[-1][1] + 1:
                p_start, p_end, p_members = out[-1]
                out[-1] = (p_start, max(p_end, end), p_members | members)
            else:
                out.append((start, end, frozenset(members)))
        merged[zone] = out
    return merged


def _spotcheck_index(spotchecks: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for s in spotchecks:
        out.setdefault(s["visit"], []).append(s)
    return out


def _open_windows(bundle: Bundle, visit: dict) -> dict[str, list[tuple[int, int, str, str]]]:
    """当日该布局下各展项的开放/关闭窗口与活动类型。"""
    windows: dict[str, list[tuple[int, int, str, str]]] = {}
    for r in bundle.calendar:
        if r["day"] != visit["day"] or r["layout"] != visit["layout"]:
            continue
        windows.setdefault(r["exhibit"], []).append(
            (r["from_minute"], r["to_minute"], r["open_state"], r["activity"]))
    return windows


def classify_visit(visit: dict, bundle: Bundle,
                   networks: dict[str, LayoutNetwork]) -> FamilyEpisode:
    vid = visit["visit"]
    network = networks[visit["layout"]]
    visit_positions = [p for p in bundle.positions if p["visit"] == vid]
    segments = _member_segments(visit_positions)
    family_ivs = _family_zone_intervals(segments)
    checks = _spotcheck_index(bundle.spotchecks).get(vid, [])
    windows = _open_windows(bundle, visit)

    ep = FamilyEpisode(visit=vid)
    all_minutes: set[int] = set()
    for zone, ivs in family_ivs.items():
        for start, end, members in ivs:
            all_minutes.update(range(start, end + 1))
            covered = end - start + 1
            matching = [s for s in checks
                        if s["area"] == zone and not (s["end"] < start or s["start"] > end)]
            spot_kinds = {s["reason"] for s in matching}
            if "queue" in spot_kinds:
                ep.queues.append(Interval(start, end, zone, tuple(sorted(members)),
                                          "queue", "both",
                                          "人工 queue 抽记与定位同区"))
            elif "engaged" in spot_kinds:
                # 人工 engaged 直证：即使定位覆盖不足 4 分钟也升级为停留
                ep.stays.append(Interval(start, end, zone, tuple(sorted(members)),
                                         "stay", "both", "人工 engaged 直证"))
            elif "passing" in spot_kinds:
                # 人工 passing 与定位停留冲突时以人工登记为准，降级为经过，
                # 保留定位证据来源以便复核（不把路过误算成受欢迎度）
                ep.passes.append(Interval(start, end, zone, tuple(sorted(members)),
                                          "pass", "both",
                                          "人工 passing 覆盖定位停留，按经过处理"))
            elif covered >= STAY_MINUTES:
                ep.stays.append(Interval(start, end, zone, tuple(sorted(members)),
                                         "stay", "position", "定位覆盖>=4分钟"))
            else:
                ep.passes.append(Interval(start, end, zone, tuple(sorted(members)),
                                          "pass", "position", "单点/短于停留阈值"))

    # 整场活动参与：讲解窗口内家庭在该区域的覆盖比例
    area_of = {ex: (bundle.services[ex]["area_trial"] if visit["layout"] == "trial"
                    else bundle.services[ex]["area_base"]) for ex in bundle.services}
    for exhibit, wins in windows.items():
        zone = area_of[exhibit]
        zone_ivs = family_ivs.get(zone, [])
        for w_start, w_end, state, activity in wins:
            if activity != "guided" or state != "open":
                continue
            win_minutes = set(range(w_start, w_end))
            covered = 0
            for start, end, _ in zone_ivs:
                covered += len(win_minutes & set(range(start, end + 1)))
            ratio = covered / len(win_minutes)
            if covered >= SESSION_MIN_MINUTES:
                ep.sessions.append({
                    "exhibit": exhibit, "zone": zone,
                    "from_minute": w_start, "to_minute": w_end,
                    "covered_minutes": covered,
                    "cover_ratio": round(ratio, 3), "evidence": "position",
                })

    # 空档解释：以单个成员连续段之间的无观察分钟为单位（家庭区间已做跨成员
    # 并集，直接对家庭时间线求差会把成员分开再会合误判成空档）。
    gap_reasons: dict[str, int] = {}
    for member, segs in segments.items():
        for (s1, e1, z1, _), (s2, e2, z2, _) in zip(segs, segs[1:]):
            gap_start, gap_end = e1 + 1, s2 - 1
            if gap_end < gap_start:
                continue
            gap_len = gap_end - gap_start + 1
            route = network.shortest(z1, z2, visit["mobility"])
            if route is not None and route.minutes <= gap_len + GAP_FEASIBLE_TOLERANCE:
                reason = "feasible_route"
                kind = "inferred"
                detail = (f"成员{member} {z1}->{z2} 最短 {route.minutes} 分钟，"
                          f"空档 {gap_len} 分钟")
            elif route is None:
                reason = "unreachable_or_closed"
                kind = "gap"
                detail = (f"成员{member} {z1}->{z2} 在 {visit['mobility']} 条件下"
                          "无可行路线（含封闭/step_only 限制），不做可达性填空")
            else:
                reason = "missing_signal_or_exit"
                kind = "gap"
                detail = (f"成员{member} 空档 {gap_len} 分钟超过路线所需 "
                          f"{route.minutes} 分钟，漏报与离馆无法区分，保留观察不足")
            gap_reasons[reason] = gap_reasons.get(reason, 0) + 1
            ep.gaps.append(Interval(gap_start, gap_end, f"{z1}->{z2}",
                                    (member,), kind, "none", detail))
    ep.gap_reasons = gap_reasons

    # 完整可观察路线：每个成员首 ping 在入口 I、末观察在出口 X，
    # 且无不可解释空档；家庭整体以“全部成员满足”为准。
    complete = True
    for member, segs in segments.items():
        if segs[0][2] != "I" or segs[-1][2] != "X":
            complete = False
    if ("unreachable_or_closed" in gap_reasons
            or "missing_signal_or_exit" in gap_reasons):
        complete = False
    ep.complete = complete
    ep.observed_minutes = len(all_minutes)
    ep.span_minutes = max(all_minutes) - min(all_minutes) + 1
    return ep


def classify_all(bundle: Bundle, networks: dict[str, LayoutNetwork]
                 ) -> dict[str, FamilyEpisode]:
    return {vid: classify_visit(v, bundle, networks)
            for vid, v in bundle.visits.items()}


def stay_minutes_by_zone(ep: FamilyEpisode) -> dict[str, int]:
    out = {z: 0 for z in ZONES}
    for iv in ep.stays:
        out[iv.zone] = out.get(iv.zone, 0) + iv.minutes
    return out


def queue_minutes_by_zone(ep: FamilyEpisode) -> dict[str, int]:
    out: dict[str, int] = {}
    for iv in ep.queues:
        out[iv.zone] = out.get(iv.zone, 0) + iv.minutes
    return out
