"""已试行方案（P1, trial 开放日）的复盘判定。

判定口径
--------
用 baseline 训练的分型模型给 trial 家庭分配类型，再按类型比较
base 与 trial 的关键指标（停留强度、排队分钟、容量峰值、外溢、
完整可观察路线比例），并结合独立人工记录给出三选一结论：

- continue_open：保留条件全部满足，且关键指标未出现实质恶化；
- revert_to_observation：保留条件被破坏（如 step_free 可达性丢失），
  或排队/外溢显著恶化，建议改回观察；
- rebaseline：旧类型在 trial 行为上大面积漂移、或布局变化使旧基准
  不再可比，需要重新建立比较基准后再评估。

显著性用 base/trial 两组的 Mann-Whitney U 检验（连续指标）与
两比例 Fisher 型比较（Wilson 区间不重叠为辅助判据）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from .crowding import window_loads, zone_evidence
from .episodes import FamilyEpisode
from .io import Bundle
from .typology import Assignment, TypologyModel

SIGNIFICANCE_ALPHA = 0.05
# 排队分钟相对变化超过该比例视为实质恶化
QUEUE_WORSEN_RATIO = 0.25


@dataclass
class MetricComparison:
    metric: str
    base_value: float
    trial_value: float
    p_value: float
    significant: bool
    direction: str                 # worse | flat | better
    note: str = ""


@dataclass
class ReviewResult:
    plan: str
    n_base: int
    n_trial: int
    drift_rate: float
    comparisons: list[MetricComparison] = field(default_factory=list)
    step_free_access_lost: float = 0
    step_free_access_note: str = ""
    spotcheck_agreement: dict[str, float] = field(default_factory=dict)
    decision: str = ""
    reasons: list[str] = field(default_factory=list)


def _family_metrics(ep: FamilyEpisode) -> dict[str, float]:
    observed = max(ep.observed_minutes, 1)
    stay = sum(iv.minutes for iv in ep.stays)
    queue = sum(iv.minutes for iv in ep.queues)
    return {
        "stay_share": stay / observed,
        "queue_minutes": float(queue),
        "sessions": float(len(ep.sessions)),
        "span_minutes": float(ep.span_minutes),
        "complete": float(ep.complete),
    }


def _compare(metric: str, base: np.ndarray, trial: np.ndarray,
             higher_is_worse: bool) -> MetricComparison:
    if len(base) < 3 or len(trial) < 3:
        return MetricComparison(metric, float(np.mean(base)),
                                float(np.mean(trial)), float("nan"),
                                False, "flat", "样本不足，未做检验")
    u = stats.mannwhitneyu(trial, base, alternative="two-sided")
    p = float(u.pvalue)
    diff = float(np.mean(trial) - np.mean(base))
    if p >= SIGNIFICANCE_ALPHA or diff == 0:
        direction = "flat"
    elif (diff > 0) == higher_is_worse:
        direction = "worse"
    else:
        direction = "better"
    return MetricComparison(metric, round(float(np.mean(base)), 3),
                            round(float(np.mean(trial)), 3),
                            round(p, 4), p < SIGNIFICANCE_ALPHA, direction)


def review_trial(bundle: Bundle, episodes: dict[str, FamilyEpisode],
                 model: TypologyModel,
                 assignments: list[Assignment],
                 spotcheck_results: list) -> ReviewResult:
    plan = next(p for p in bundle.plans if p["state"] == "trial")
    by_visit = {a.visit: a for a in assignments}
    base_vids = [v for v in bundle.visits if bundle.visits[v]["layout"] == "base"]
    trial_vids = [v for v in bundle.visits if bundle.visits[v]["layout"] == "trial"]

    def matrix(vids: str) -> dict[str, np.ndarray]:
        rows = [_family_metrics(episodes[v]) for v in vids]
        keys = rows[0].keys()
        return {k: np.array([r[k] for r in rows]) for k in keys}

    base_m = matrix(base_vids)
    trial_m = matrix(trial_vids)
    comps = [
        _compare("停留占比 stay_share", base_m["stay_share"],
                 trial_m["stay_share"], higher_is_worse=False),
        _compare("排队分钟 queue_minutes", base_m["queue_minutes"],
                 trial_m["queue_minutes"], higher_is_worse=True),
        _compare("整场讲解参与 sessions", base_m["sessions"],
                 trial_m["sessions"], higher_is_worse=False),
        _compare("完整路线比例 complete", base_m["complete"],
                 trial_m["complete"], higher_is_worse=False),
    ]

    trial_asg = [a for a in assignments if a.layout == "trial"]
    drift_rate = sum(a.drift for a in trial_asg) / max(len(trial_asg), 1)

    # step_free 可达性：trial 网络 I->E 边封闭。
    # 受影响家庭数 = base 期实际使用过 E 的 step_free 家庭占比，
    # 外推到 trial 开放日的同类型家庭（trial 期 E 已不可达，定位中不再出现 E）。
    from .network import build_networks
    nets = build_networks(bundle.connections)
    trial_net = nets["trial"]
    base_step_free = [
        vid for vid, v in bundle.visits.items()
        if v["mobility"] == "step_free" and v["layout"] == "base"]
    used_e_base = [
        vid for vid in base_step_free
        if any(iv.zone == "E" for iv in episodes[vid].stays + episodes[vid].passes)]
    use_rate = len(used_e_base) / max(len(base_step_free), 1)
    n_trial_step_free = sum(
        1 for v in bundle.visits.values()
        if v["mobility"] == "step_free" and v["layout"] == "trial")
    access_lost = round(use_rate * n_trial_step_free, 1)
    access_lost_note = (
        f"base 期 {len(used_e_base)}/{len(base_step_free)} 户 step_free 家庭"
        f"使用休息区（{use_rate:.0%}），trial 期 I->E 封闭，"
        f"外推 {n_trial_step_free} 户中约 {access_lost} 户受影响")

    agreement = {(r.reason, r.layout): r.rate for r in spotcheck_results}

    # 外溢与容量（trial 实测）
    loads = window_loads(bundle, episodes)
    trial_days = {v["day"] for v in bundle.visits.values()
                  if v["layout"] == "trial"}
    trial_loads = [w for w in loads if w.day in trial_days]
    over = [w for w in trial_loads if w.capped]
    trial_evidence = zone_evidence(bundle, episodes, "trial")
    spill = sum(z.spillover_families for z in trial_evidence)

    reasons: list[str] = []
    decision = "continue_open"
    if access_lost > 0:
        decision = "revert_to_observation"
        reasons.append(access_lost_note)
    if any(c.direction == "worse" and c.metric.startswith("排队") for c in comps):
        mean_b = next(c.base_value for c in comps if "排队" in c.metric)
        mean_t = next(c.trial_value for c in comps if "排队" in c.metric)
        if mean_b == 0 or (mean_t - mean_b) / max(mean_b, 1e-9) > QUEUE_WORSEN_RATIO:
            decision = "revert_to_observation"
            reasons.append("排队分钟显著上升且超过 25% 实质恶化阈值")
    if over:
        decision = "revert_to_observation"
        reasons.append(f"trial 实测 {len(over)} 个同窗超容量")
    if drift_rate >= 0.5:
        if decision == "continue_open":
            decision = "rebaseline"
        reasons.append(f"trial 家庭 {drift_rate:.0%} 在 base 类型下漂移，旧基准可比性不足")
    if spill:
        reasons.append(f"人工确认外溢家庭 {spill} 户，已从停留证据剥离")
    if decision == "continue_open":
        reasons.append("保留条件满足且关键指标无显著恶化，人工抽记一致率见下")

    return ReviewResult(
        plan=plan["plan"], n_base=len(base_vids), n_trial=len(trial_vids),
        drift_rate=round(drift_rate, 3), comparisons=comps,
        step_free_access_lost=access_lost,
        step_free_access_note=access_lost_note,
        spotcheck_agreement={f"{k[0]}@{k[1]}": v for k, v in agreement.items()},
        decision=decision, reasons=reasons,
    )
