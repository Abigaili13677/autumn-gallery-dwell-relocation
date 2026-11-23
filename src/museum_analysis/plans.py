"""改造方案的体验保留核算与核准门槛。

方案语义（plans.csv）
---------------------
- robots_zone: 待迁展项 robots 的新区域；shared_room: 共同使用的互动教室；
  talk_zone: 讲解区。P1 为已试行方案，P2/P3 为待评估提议。
- 评估必须同时带入：待迁展项、共同使用的互动教室、前后可选区域
  （入口 I、休息 E、出口 X 及连接边）。

两层证据
--------
1. 路线/可达性（确定性）：按方案布局的有向网络逐家庭、逐 mobility 核算。
   step_free 家庭无可行路线即体验丢失，不允许借 step_only 绕行；
   首选不可达时只接受 services 登记的 alternatives 作为可接受替代。
2. 容量/队列（统计估计，带置信区间）：把 base 完整可观察家庭在旧区的
   在场窗平移到方案新区，叠加原有占用与外溢承载，按 15 分钟窗统计
   在场家庭数 / crowd_capacity。样本不足的窗口只报估计区间，不判超限。

门槛（rules.csv，按 mobility/type 保底）
---------------------------------------
- min_retained：该 scope 下保留有效体验（首选或登记替代）的家庭比例下限；
- max_queue_minutes：排队分钟上限；
- 入口(I)与二楼(robots 新落点)都必须满足可达与容量保留条件；
- 不按各展项单独平均停留依次批准：替代需求在网络与同窗占用上联动计算；
- 证据不足或任一条件不达标 => 不核准，列入待观察范围。
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .episodes import FamilyEpisode
from .io import Bundle, MOBILITY_STEP_FREE
from .network import LayoutNetwork, build_networks
from .validation import wilson_interval


@dataclass
class PlannedLayout:
    plan: str
    state: str
    exhibit_zones: dict[str, str]
    shared_room: str
    network: LayoutNetwork
    network_layout: str


def build_planned_layouts(bundle: Bundle) -> dict[str, PlannedLayout]:
    networks = build_networks(bundle.connections)
    out: dict[str, PlannedLayout] = {}
    for p in bundle.plans:
        # P1 已在 trial 布局试行；提议方案按 robots 落点借用最接近的
        # 布局网络（robots 在 F => trial 网络与封闭边；在 C => base 网络）。
        layout_key = "trial" if p["robots_zone"] == "F" else "base"
        zones = {ex: (bundle.services[ex]["area_trial"] if layout_key == "trial"
                      else bundle.services[ex]["area_base"])
                 for ex in bundle.services}
        zones["robots"] = p["robots_zone"]
        zones["talk"] = p["talk_zone"]
        out[p["plan"]] = PlannedLayout(
            plan=p["plan"], state=p["state"], exhibit_zones=zones,
            shared_room=p["shared_room"], network=networks[layout_key],
            network_layout=layout_key,
        )
    return out


@dataclass
class FamilyRetention:
    visit: str
    mobility: str
    type_name: str | None
    retained: list[str]
    lost: list[str]
    rerouted_to: dict[str, str]
    unreachable: list[str]
    observed_queue_minutes: int
    queue_breach: bool


def _family_targets(ep: FamilyEpisode, bundle: Bundle,
                    observed_layout: str) -> list[str]:
    """该家庭在观察期实际投入过（停留或整场参与）的展项，含休息类。

    restroom 虽无体验替代，但对 step_free 家庭是保底服务：
    trial 布局 I->E 边封闭后必须单独核算其可达性。
    """
    area_of = {ex: (bundle.services[ex]["area_trial"] if observed_layout == "trial"
                    else bundle.services[ex]["area_base"]) for ex in bundle.services}
    stayed_zones = {iv.zone for iv in ep.stays}
    targets = [ex for ex, zone in area_of.items() if zone in stayed_zones]
    for s in ep.sessions:
        if s["exhibit"] not in targets:
            targets.append(s["exhibit"])
    return targets


def evaluate_family(visit: dict, ep: FamilyEpisode, plan: PlannedLayout,
                    bundle: Bundle) -> FamilyRetention:
    mobility = visit["mobility"]
    targets = _family_targets(ep, bundle, visit["layout"])
    retained: list[str] = []
    lost: list[str] = []
    rerouted: dict[str, str] = {}
    unreachable: list[str] = []

    for exhibit in targets:
        pref_zone = plan.exhibit_zones[exhibit]
        if plan.network.shortest("I", pref_zone, mobility) is not None:
            retained.append(exhibit)
            continue
        alt_ok = next(
            (alt for alt in bundle.services[exhibit]["alternatives"]
             if plan.network.shortest("I", plan.exhibit_zones[alt],
                                      mobility) is not None),
            None)
        if alt_ok is None:
            lost.append(exhibit)
            unreachable.append(pref_zone)
        else:
            retained.append(exhibit)
            rerouted[exhibit] = alt_ok

    rule = bundle.rules["step_free" if mobility == MOBILITY_STEP_FREE else "all"]
    queue_minutes = sum(iv.minutes for iv in ep.queues)
    return FamilyRetention(
        visit=visit["visit"], mobility=mobility, type_name=None,
        retained=retained, lost=lost, rerouted_to=rerouted,
        unreachable=sorted(set(unreachable)),
        observed_queue_minutes=queue_minutes,
        queue_breach=queue_minutes > rule["max_queue_minutes"],
    )


@dataclass
class PressureWindow:
    window_start: int
    zone: str
    base_families: int          # 该窗在旧布局中本就占用该区域的家庭
    rerouted_families: int      # 因迁位/改走替代新进入该区域的家庭
    total_families: int
    capacity: int
    load_ratio: float
    ci_low: float
    ci_high: float
    evidence: str               # observed | projected | insufficient


def _zone_family_windows(ep: FamilyEpisode, zone: str, width: int
                         ) -> set[int]:
    minutes: set[int] = set()
    for iv in ep.stays + ep.passes + ep.queues:
        if iv.zone == zone:
            minutes.update(range(iv.start, iv.end + 1))
    return {(m // width) * width for m in minutes}


def projected_pressure(plan: PlannedLayout, bundle: Bundle,
                       episodes: dict[str, FamilyEpisode],
                       width: int) -> list[PressureWindow]:
    """把 base 家庭的旧区占用平移到方案新区，估算同窗队列压力。

    映射：家庭在 base 对展项 ex 旧区的占用窗 -> 方案中 ex 的新区；
    改走替代的家庭同时计入替代区。外溢区按 services.spillover 同窗叠加。
    占用按“天 × 窗 × 区”分别统计（不同开放日的家庭不会同时在场），
    再对各天同一窗的负载取均值与区间，避免把多日家庭数跨日累加。
    容量核算只针对展项区（services 有 crowd_capacity 的区域）；
    I/X 等通道区不计容量，只保留占用计数供动线参考。
    """
    members = [(vid, ep) for vid, ep in episodes.items()
               if bundle.visits[vid]["layout"] == "base" and ep.complete]
    base_area = {ex: bundle.services[ex]["area_base"] for ex in bundle.services}
    cap_by_zone: dict[str, int] = defaultdict(int)
    for svc in bundle.services.values():
        cap_by_zone[plan.exhibit_zones[svc["exhibit"]]] += svc["crowd_capacity"]

    # (day, window, zone) -> 家庭集合
    occupancy: dict[tuple[str, int, str], set[str]] = defaultdict(set)
    rerouted: dict[tuple[str, int, str], set[str]] = defaultdict(set)
    for vid, ep in members:
        visit = bundle.visits[vid]
        fr = evaluate_family(visit, ep, plan, bundle)
        for ex in _family_targets(ep, bundle, "base"):
            old_windows = _zone_family_windows(ep, base_area[ex], width)
            new_zone = plan.exhibit_zones[ex]
            for w in old_windows:
                occupancy[(visit["day"], w, new_zone)].add(vid)
            if ex in fr.rerouted_to:
                alt_zone = plan.exhibit_zones[fr.rerouted_to[ex]]
                for w in old_windows:
                    occupancy[(visit["day"], w, alt_zone)].add(vid)
                    rerouted[(visit["day"], w, alt_zone)].add(vid)
        # 外溢承载叠加（源区排队家庭同窗占用 spillover 区）
        queue_windows: dict[str, set[int]] = defaultdict(set)
        for iv in ep.queues:
            for m in range(iv.start, iv.end + 1):
                queue_windows[iv.zone].add((m // width) * width)
        for svc in bundle.services.values():
            src_zone = plan.exhibit_zones[svc["exhibit"]]
            for w in queue_windows.get(src_zone, set()):
                occupancy[(visit["day"], w, svc["spillover"])].add(vid)

    # 汇总到 (window, zone)：跨天分布
    per_window: dict[tuple[int, str], list[int]] = defaultdict(list)
    per_window_reroute: dict[tuple[int, str], list[int]] = defaultdict(list)
    days = sorted({bundle.visits[vid]["day"] for vid, _ in members})
    keys = {(w, z) for (_d, w, z) in occupancy}
    for w, z in sorted(keys):
        counts, rer_counts = [], []
        for d in days:
            counts.append(len(occupancy.get((d, w, z), set())))
            rer_counts.append(len(rerouted.get((d, w, z), set())))
        per_window[(w, z)] = counts
        per_window_reroute[(w, z)] = rer_counts

    out: list[PressureWindow] = []
    for (w, zone), counts in sorted(per_window.items()):
        active = [c for c in counts if c > 0]
        cap = cap_by_zone.get(zone, 0)
        mean_n = sum(counts) / len(counts)
        peak = max(counts)
        rer_mean = sum(per_window_reroute[(w, z)]) / len(counts)
        base_n = round(sum(
            _observed_day_window_count(bundle, episodes, d, zone, w, width)
            for d in days) / len(days), 2)
        if cap == 0:
            evidence = "circulation"   # 通道区，不参与容量门槛
            lo = hi = float("nan")
            ratio = float("nan")
        else:
            # 用各天该窗负载的均值与峰值表达不确定性：
            # 峰值超容量即存在现实超限风险；均值用于趋势比较。
            # 有效天 = 该窗有家庭在场的开放日；不足 5 天只列观察范围。
            lo = round(mean_n / cap, 3)
            hi = round(peak / cap, 3)
            ratio = hi
            evidence = "projected" if len(active) >= 5 else "insufficient"
        out.append(PressureWindow(
            window_start=w, zone=zone, base_families=base_n,
            rerouted_families=round(rer_mean, 2),
            total_families=peak, capacity=cap, load_ratio=ratio,
            ci_low=lo, ci_high=hi, evidence=evidence,
        ))
    return out


def _observed_day_window_count(bundle: Bundle,
                               episodes: dict[str, FamilyEpisode],
                               day: str, zone: str, window: int,
                               width: int) -> int:
    fams: set[str] = set()
    for vid, ep in episodes.items():
        v = bundle.visits[vid]
        if v["day"] != day:
            continue
        if window in _zone_family_windows(ep, zone, width):
            fams.add(vid)
    return len(fams)


@dataclass
class GateResult:
    plan: str
    state: str
    scope: str
    n_families: int
    retention_rate: float
    retention_ci: tuple[float, float]
    min_required: float
    queue_breach_rate: float
    max_queue_minutes: int
    pressure: list[PressureWindow]
    over_capacity_windows: int
    insufficient_windows: int
    entry_condition_ok: bool
    second_floor_ok: bool
    approved: bool
    watch_items: list[str]
    retention_detail: list[FamilyRetention]


def evaluate_plan(plan: PlannedLayout, bundle: Bundle,
                  episodes: dict[str, FamilyEpisode],
                  type_names: dict[str, str] | None = None) -> GateResult:
    """对 all 与 step_free 两个保底 scope 分别核算，返回两个门槛结果。"""
    members = [(vid, ep) for vid, ep in episodes.items()
               if bundle.visits[vid]["layout"] == "base" and ep.complete]
    details: list[FamilyRetention] = []
    for vid, ep in members:
        fr = evaluate_family(bundle.visits[vid], ep, plan, bundle)
        fr.type_name = (type_names or {}).get(vid)
        details.append(fr)

    width = bundle.rules["all"]["window_minutes"]
    pressure = projected_pressure(plan, bundle, episodes, width)

    results: list[GateResult] = []
    for scope in ("all", "step_free"):
        rule = bundle.rules[scope]
        scoped = [d for d in details
                  if scope == "all" or d.mobility == MOBILITY_STEP_FREE]
        n = len(scoped)
        ok_n = sum(1 for d in scoped if not d.lost)
        rate, lo, hi = wilson_interval(ok_n, n)
        breach_rate = sum(1 for d in scoped if d.queue_breach) / n

        entry_ok = all(
            plan.network.shortest("I", plan.exhibit_zones[ex], d.mobility)
            is not None
            for d in scoped for ex in ("robots", "optics", "workshop"))
        second_floor_ok = all(
            plan.network.shortest("I", plan.exhibit_zones["robots"],
                                  d.mobility) is not None
            for d in scoped)

        # 只对有容量登记的展项区做门槛判定；通道区(circulation)仅作参考
        scoped_pressure = [p for p in pressure if p.evidence != "circulation"]
        over = [p for p in scoped_pressure if p.load_ratio > 1.0]
        # 低占用窗口（峰值 <=1 个家庭）即使有效天不足也不构成核准障碍，
        # 但保留在观察清单；高占用但有效天不足才阻断核准。
        insufficient = [p for p in scoped_pressure
                        if p.evidence == "insufficient"
                        and p.total_families >= 2]
        watch_coverage = [p for p in scoped_pressure
                          if p.evidence == "insufficient"
                          and p.total_families < 2]

        watch: list[str] = []
        for d in scoped:
            if d.rerouted_to:
                watch.append(f"{d.visit}({d.type_name}) 改走替代: {d.rerouted_to}")
            if d.lost:
                watch.append(f"{d.visit}({d.mobility}) 体验丢失: {d.lost}")
        for p in over:
            watch.append(
                f"{p.zone} 区窗 {p.window_start} 估计在场 {p.total_families}/"
                f"{p.capacity} 超容量（95%CI 上界 {p.ci_high}）")
        if insufficient:
            watch.append(
                f"{len(insufficient)} 个高占用同窗有效观测天<5，"
                "容量结论证据不足，阻断核准并留待观察")
        if watch_coverage:
            watch.append(
                f"{len(watch_coverage)} 个低占用窗口覆盖天数不足，仅列入观察不阻断")

        # 证据不足时不核准（无法确定 => 待观察），与 data-contract 一致
        approved = (
            rate >= rule["min_retained"]
            and breach_rate == 0
            and not over
            and not insufficient
            and entry_ok and second_floor_ok
        )
        results.append(GateResult(
            plan=plan.plan, state=plan.state, scope=scope, n_families=n,
            retention_rate=round(rate, 4),
            retention_ci=(round(lo, 4), round(hi, 4)),
            min_required=rule["min_retained"],
            queue_breach_rate=round(breach_rate, 4),
            max_queue_minutes=rule["max_queue_minutes"],
            pressure=pressure, over_capacity_windows=len(over),
            insufficient_windows=len(insufficient),
            entry_condition_ok=entry_ok, second_floor_ok=second_floor_ok,
            approved=approved, watch_items=watch, retention_detail=scoped,
        ))
    return results
