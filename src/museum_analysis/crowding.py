"""同窗容量压力与队列外溢归因。

口径
----
- 容量按同一 15 分钟窗（rules.window_minutes）内“在场家庭数”计，
  家庭成员只算一个家庭（episodes 层已做成员并集）。
- 家庭在窗口内任一分钟出现在区域即计入该窗在场量。
- 排队外溢可占相邻区域承载：services.spillover 给出每个展项的外溢区，
  外溢家庭同时占用本区与外溢区容量，必须从外溢区的“停留证据”中剥离，
  才能区分：(a) 展项真的更受欢迎 (b) 等待替代展项 (c) 同一队列被两边各认一次。
- 人工 spillover_confirmed 是独立直证；无人工直证时只做规则推断并标注置信度。
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .episodes import FamilyEpisode
from .io import Bundle

WINDOW_MINUTES_DEFAULT = 15


@dataclass
class WindowLoad:
    day: str
    window_start: int
    zone: str
    families_present: int
    families_queuing: int
    spillover_in: int          # 作为其他展项外溢区承载的家庭数
    capacity: int | None
    load_ratio: float
    capped: bool


def _window_of(minute: int, width: int) -> int:
    return (minute // width) * width


def _family_zone_minutes(ep: FamilyEpisode) -> dict[str, set[int]]:
    """家庭在每个区域的在场分钟（停留+经过+排队的并集）。"""
    out: dict[str, set[int]] = defaultdict(set)
    for iv in ep.stays + ep.passes + ep.queues:
        out[iv.zone].update(range(iv.start, iv.end + 1))
    return out


def _family_queue_minutes(ep: FamilyEpisode) -> dict[str, set[int]]:
    out: dict[str, set[int]] = defaultdict(set)
    for iv in ep.queues:
        out[iv.zone].update(range(iv.start, iv.end + 1))
    return out


def _zone_capacity(bundle: Bundle, layout: str) -> dict[str, int]:
    cap: dict[str, int] = {}
    for svc in bundle.services.values():
        zone = svc["area_trial"] if layout == "trial" else svc["area_base"]
        cap[zone] = cap.get(zone, 0) + svc["crowd_capacity"]
    return cap


def window_loads(bundle: Bundle, episodes: dict[str, FamilyEpisode]
                 ) -> list[WindowLoad]:
    width = next(iter(bundle.rules.values()))["window_minutes"]
    checks_by_visit: dict[str, list[dict]] = defaultdict(list)
    for s in bundle.spotchecks:
        checks_by_visit[s["visit"]].append(s)
    loads: list[WindowLoad] = []
    by_day_layout = defaultdict(list)
    for vid, ep in episodes.items():
        v = bundle.visits[vid]
        by_day_layout[(v["day"], v["layout"])].append((vid, ep))

    for (day, layout), members in sorted(by_day_layout.items()):
        capacity = _zone_capacity(bundle, layout)
        present: dict[tuple[int, str], set[str]] = defaultdict(set)
        queuing: dict[tuple[int, str], set[str]] = defaultdict(set)
        spill: dict[tuple[int, str], set[str]] = defaultdict(set)
        # 外溢关系：展项所在区 -> 外溢区（按当日布局解析）
        spill_pairs = []
        for svc in bundle.services.values():
            src = svc["area_trial"] if layout == "trial" else svc["area_base"]
            spill_pairs.append((src, svc["spillover"]))

        for vid, ep in members:
            zm = _family_zone_minutes(ep)
            qm = _family_queue_minutes(ep)
            for zone, minutes in zm.items():
                for minute in minutes:
                    present[(_window_of(minute, width), zone)].add(vid)
            for zone, minutes in qm.items():
                for minute in minutes:
                    queuing[(_window_of(minute, width), zone)].add(vid)
            # 规则推断的外溢（低一档证据，必须有人工 queue 直证的家庭才参与）：
            # 家庭在源区有人工排队登记，且同窗出现在登记的外溢区。
            checked_queues = {s["area"] for s in checks_by_visit.get(vid, [])
                              if s["reason"] == "queue"}
            for src, spill_zone in spill_pairs:
                if src not in checked_queues:
                    continue
                src_q = qm.get(src, set())
                dst_p = zm.get(spill_zone, set())
                for minute in src_q & dst_p:
                    spill[(_window_of(minute, width), spill_zone)].add(vid)

        keys = sorted(set(present) | set(queuing) | set(spill))
        for win, zone in keys:
            n_present = len(present.get((win, zone), set()))
            n_queue = len(queuing.get((win, zone), set()))
            n_spill = len(spill.get((win, zone), set()))
            cap = capacity.get(zone)
            ratio = n_present / cap if cap else float("nan")
            loads.append(WindowLoad(
                day=day, window_start=win, zone=zone,
                families_present=n_present, families_queuing=n_queue,
                spillover_in=n_spill, capacity=cap, load_ratio=ratio,
                capped=cap is not None and n_present > cap,
            ))
    return loads


@dataclass
class ZoneEvidence:
    """区域受欢迎度的三向归因证据（按 visit 汇总后归一）。"""
    zone: str
    engaged_families: int       # 人工 engaged 直证的家庭数
    queue_families: int         # 本区有人工 queue 直证
    spillover_families: int     # 人工确认外溢（同一队列，不算本区受欢迎）
    inferred_spillover_families: int
    mean_stay_share: float      # 剥除外溢家庭后的停留强度
    n_observed: int             # 当日被定位观察且覆盖该区域的家庭数


def zone_evidence(bundle: Bundle, episodes: dict[str, FamilyEpisode],
                  layout: str) -> list[ZoneEvidence]:
    checks_by_visit: dict[str, list[dict]] = defaultdict(list)
    for s in bundle.spotchecks:
        checks_by_visit[s["visit"]].append(s)

    zones = sorted({iv.zone for ep in episodes.values()
                    for iv in ep.stays + ep.passes + ep.queues})
    out: list[ZoneEvidence] = []
    members = [(vid, ep) for vid, ep in episodes.items()
               if bundle.visits[vid]["layout"] == layout]
    for zone in zones:
        engaged, queue, spill_conf, spill_inf = set(), set(), set(), set()
        stay_shares: list[float] = []
        covered = 0
        spill_src = {svc["area_trial" if layout == "trial" else "area_base"]:
                     svc["spillover"] for svc in bundle.services.values()}
        for vid, ep in members:
            zm = _family_zone_minutes(ep)
            if zone not in zm:
                continue
            covered += 1
            for s in checks_by_visit.get(vid, []):
                if s["area"] != zone:
                    continue
                if s["reason"] == "engaged":
                    engaged.add(vid)
                if s["reason"] == "queue":
                    queue.add(vid)
                if s["spillover_confirmed"]:
                    spill_conf.add(vid)
            # 规则推断外溢（无人工 spillover_confirmed 时的低一档证据，
            # 仅对有人工 queue 直证的家庭生效）
            checked_queues = {s["area"] for s in checks_by_visit.get(vid, [])
                              if s["reason"] == "queue"}
            for src, dst in spill_src.items():
                if dst == zone and src in checked_queues and (
                        zm.get(src, set())
                        & _family_queue_minutes(ep).get(src, set())):
                    spill_inf.add(vid)
            if vid not in spill_conf:
                stay = sum(iv.minutes for iv in ep.stays if iv.zone == zone)
                stay_shares.append(stay / max(ep.observed_minutes, 1))
        out.append(ZoneEvidence(
            zone=zone, engaged_families=len(engaged),
            queue_families=len(queue), spillover_families=len(spill_conf),
            inferred_spillover_families=len(spill_inf - spill_conf),
            mean_stay_share=round(
                sum(stay_shares) / len(stay_shares), 4) if stay_shares else 0.0,
            n_observed=covered,
        ))
    return out
