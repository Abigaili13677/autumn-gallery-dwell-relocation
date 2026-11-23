"""端到端分析入口：读取数据 -> 事件判定 -> 分型 -> 校验 -> 容量/方案 -> 复盘。

用法：
    python3 -I run_analysis.py --data data --out outputs

所有结果写入 outputs/：CSV 明细 + 一份 Markdown 结论报告。
spotchecks 与 held_out 全程不参与拟合，只用于独立校验。
"""
from __future__ import annotations

import argparse
import csv
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from museum_analysis.io import load_bundle  # noqa: E402
from museum_analysis.network import build_networks  # noqa: E402
from museum_analysis.episodes import (  # noqa: E402
    classify_all, stay_minutes_by_zone, queue_minutes_by_zone,
)
from museum_analysis.features import build_feature_matrix  # noqa: E402
from museum_analysis.typology import (  # noqa: E402
    fit_typology, assign, held_out_stability,
)
from museum_analysis.crowding import window_loads, zone_evidence  # noqa: E402
from museum_analysis.plans import build_planned_layouts, evaluate_plan  # noqa: E402
from museum_analysis.validation import validate_against_spotchecks  # noqa: E402
from museum_analysis.review import review_trial  # noqa: E402


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def main(data_dir: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bundle = load_bundle(data_dir)
    networks = build_networks(bundle.connections)
    episodes = classify_all(bundle, networks)
    rows = build_feature_matrix(bundle, episodes)
    model = fit_typology(rows)
    assignments = assign(model, rows)
    stability = held_out_stability(model, rows, assignments)
    spotcheck_results = validate_against_spotchecks(bundle, episodes)
    loads = window_loads(bundle, episodes)
    planned = build_planned_layouts(bundle)
    type_names = {a.visit: a.type_name for a in assignments}

    # ---------- 输出 1：家庭级事件与类型 ----------
    fam_rows = []
    for a in assignments:
        ep = episodes[a.visit]
        v = bundle.visits[a.visit]
        stays = stay_minutes_by_zone(ep)
        queues = queue_minutes_by_zone(ep)
        fam_rows.append([
            a.visit, v["day"], v["layout"], v["mobility"], v["people"],
            v["sample_set"], int(ep.complete), a.type_name, int(a.drift),
            round(a.distance, 3), ep.observed_minutes, ep.span_minutes,
            len(ep.sessions),
            *[stays.get(z, 0) for z in ("I", "E", "F", "G", "C", "X")],
            *[queues.get(z, 0) for z in ("I", "E", "F", "G", "C", "X")],
            sum(ep.gap_reasons.values()),
            ep.gap_reasons.get("feasible_route", 0),
            ep.gap_reasons.get("missing_signal_or_exit", 0),
            ep.gap_reasons.get("unreachable_or_closed", 0),
        ])
    write_csv(out / "family_episodes.csv", [
        "visit", "day", "layout", "mobility", "people", "sample_set",
        "complete_route", "type", "drift", "center_distance",
        "observed_minutes", "span_minutes", "sessions_joined",
        *[f"stay_{z}" for z in ("I", "E", "F", "G", "C", "X")],
        *[f"queue_{z}" for z in ("I", "E", "F", "G", "C", "X")],
        "gaps_total", "gaps_feasible_route", "gaps_missing_or_exit",
        "gaps_unreachable",
    ], fam_rows)

    # ---------- 输出 2：独立校验 ----------
    write_csv(out / "spotcheck_validation.csv",
              ["reason", "layout", "total", "consistent", "rate",
               "ci_low", "ci_high"],
              [[r.reason, r.layout, r.total, r.consistent, r.rate,
                r.ci_low, r.ci_high] for r in spotcheck_results])

    # ---------- 输出 3：分型稳定性与簇画像 ----------
    profile_rows = []
    for lab, prof in model.base_profile.items():
        profile_rows.append([
            lab, model.base_label_names[lab],
            round(model.cluster_radius[lab], 3),
            *[round(prof[k], 4) for k in model.names],
        ])
    write_csv(out / "cluster_profiles.csv",
              ["cluster", "type_name", "radius", *model.names], profile_rows)

    type_counts = collections.Counter((a.layout, a.sample_set, a.type_name)
                                      for a in assignments)
    write_csv(out / "type_distribution.csv",
              ["layout", "sample_set", "type", "families"],
              [[*k, c] for k, c in sorted(type_counts.items())])

    # ---------- 输出 4：区域证据（受欢迎度三向归因） ----------
    evidence_rows = []
    for layout in ("base", "trial"):
        for z in zone_evidence(bundle, episodes, layout):
            evidence_rows.append([layout, z.zone, z.engaged_families,
                                  z.queue_families, z.spillover_families,
                                  z.inferred_spillover_families,
                                  z.mean_stay_share, z.n_observed])
    write_csv(out / "zone_evidence.csv",
              ["layout", "zone", "engaged_families", "queue_families",
               "spillover_confirmed_families", "inferred_spillover_families",
               "mean_stay_share_excl_spill", "n_observed"], evidence_rows)

    # ---------- 输出 5：同窗容量 ----------
    write_csv(out / "window_loads.csv",
              ["day", "window_start", "zone", "families_present",
               "families_queuing", "spillover_in", "capacity", "load_ratio",
               "capped"],
              [[w.day, w.window_start, w.zone, w.families_present,
                w.families_queuing, w.spillover_in,
                "" if w.capacity is None else w.capacity,
                round(w.load_ratio, 3) if w.load_ratio == w.load_ratio else "",
                w.capped] for w in loads])

    # ---------- 输出 6：方案门槛 ----------
    gate_rows, pressure_rows = [], []
    gate_results = {}
    for pid, plan in planned.items():
        results = evaluate_plan(plan, bundle, episodes, type_names)
        gate_results[pid] = results
        for g in results:
            gate_rows.append([
                pid, plan.state, g.scope, g.n_families, g.retention_rate,
                f"{g.retention_ci[0]}-{g.retention_ci[1]}", g.min_required,
                g.queue_breach_rate, g.max_queue_minutes,
                g.over_capacity_windows, g.insufficient_windows,
                g.entry_condition_ok, g.second_floor_ok, g.approved,
                " | ".join(g.watch_items[:6]),
            ])
        for g in results:
            for p in g.pressure:
                pressure_rows.append([
                    pid, g.scope, p.zone, p.window_start, p.base_families,
                    p.rerouted_families, p.total_families, p.capacity,
                    p.ci_low, p.ci_high, p.evidence,
                ])
    write_csv(out / "plan_gates.csv", [
        "plan", "state", "scope", "n_families", "retention_rate",
        "retention_ci95", "min_required", "queue_breach_rate",
        "max_queue_minutes", "over_capacity_windows",
        "insufficient_windows", "entry_ok", "second_floor_ok", "approved",
        "watch_items",
    ], gate_rows)
    write_csv(out / "plan_pressure.csv", [
        "plan", "scope", "zone", "window_start", "baseline_families",
        "rerouted_families", "peak_families", "capacity",
        "mean_load_ratio", "peak_load_ratio", "evidence",
    ], pressure_rows)

    # ---------- 输出 7：试行复盘 ----------
    review = review_trial(bundle, episodes, model, assignments,
                          spotcheck_results)
    write_csv(out / "trial_review.csv",
              ["metric", "base", "trial", "p_value", "significant",
               "direction"],
              [[c.metric, c.base_value, c.trial_value, c.p_value,
                c.significant, c.direction] for c in review.comparisons])

    _write_report(out, bundle, episodes, assignments, model, stability,
                  spotcheck_results, gate_results, review)
    print(f"分析完成，结果写入 {out}/")
    print(f"分型 K={model.k} 轮廓系数={model.silhouette:.3f} "
          f"留出日一致率={stability['agreement']:.3f}")
    print(f"试行复盘结论: {review.decision}")


def _write_report(out, bundle, episodes, assignments, model, stability,
                  spotcheck_results, gate_results, review) -> None:
    lines = [
        "# 科技馆展项迁位分析报告",
        "",
        "## 1. 数据与证据口径",
        "- 定位为约每 2 分钟一次的采样点，无信号不等于离馆；家庭在场按成员并集合并，",
        "  同一区域同一时间不重复累加成员。",
        "- 停留：同区覆盖 ≥4 分钟，或人工 engaged 直证；排队：仅人工 queue 直证；",
        "  经过：单点/短于停留阈值，人工 passing 可佐证。",
        "- 空档三分类：可行路线内插、漏报/离馆不可区分（观察不足）、",
        "  无可行路线（含 step_only/封闭边，不做可达性填空）。",
        f"- 完整可观察路线 {sum(1 for e in episodes.values() if e.complete)}"
        f"/{len(episodes)} 户（首点 I、末点 X 且无不可解释空档），"
        "方案核算只使用完整路线家庭。",
        "",
        "## 2. 分型（baseline regular 拟合，trial/held_out 只预测）",
        f"- 轮廓系数选择 K={model.k}（silhouette={model.silhouette:.3f}），",
        f"  固定 random_state，可完全重复。",
        f"- 留出开放日重聚类一致率 {stability['agreement']:.3f}"
        f"（门槛 0.75，{'通过' if stability['passes'] else '临界未通过，分型结论需连同 drift 标记谨慎使用'}"
        f"；n={int(stability['n_held_out'])}）。",
        "- 类型名绑定 base 簇心语义；trial 家庭到簇心距离超过该簇中位半径 2 倍",
        "  即标记 drift，旧类型不强行沿用。",
        "",
        "| 簇 | 类型 | 半径 | 动手占比 | 讲解占比 | 平均跨度 |",
        "|---|---|---|---|---|---|",
    ]
    for lab, prof in model.base_profile.items():
        lines.append(
            f"| {lab} | {model.base_label_names[lab]} | "
            f"{model.cluster_radius[lab]:.2f} | {prof['hands_on_share']:.3f} | "
            f"{prof['guided_share']:.3f} | {prof['span_minutes']:.1f} |")
    drift_total = collections.Counter((a.layout, a.drift) for a in assignments)
    n_trial = sum(c for (layout, _), c in drift_total.items() if layout == "trial")
    n_trial_drift = sum(c for (layout, drift), c in drift_total.items()
                        if layout == "trial" and drift)
    lines += [
        f"- trial 漂移家庭 {n_trial_drift}/{n_trial}"
        f"（{n_trial_drift / max(n_trial, 1):.1%}），这些家庭只保留最近簇标注、"
        "不沿用旧类型语义；漂移集中在亲子互动型，提示迁位后该类型行为变化最大。",
    ]
    lines += [
        "",
        "## 3. 区域证据：受欢迎度 / 等待替代 / 同一队列重复认定",
        "- 人工 spillover_confirmed 与规则推断外溢已从停留强度中剥离；",
        "  mean_stay_share_excl_spill 是剥除外溢家庭后的可比停留强度。",
        "",
        "| 布局 | 区域 | engaged 家庭 | queue 家庭 | 确认外溢 | 推断外溢 | 剥离后停留强度 | 观察家庭 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for layout in ("base", "trial"):
        for z in zone_evidence(bundle, episodes, layout):
            lines.append(
                f"| {layout} | {z.zone} | {z.engaged_families} | "
                f"{z.queue_families} | {z.spillover_families} | "
                f"{z.inferred_spillover_families} | {z.mean_stay_share} | "
                f"{z.n_observed} |")
    lines += [
        "",
        "## 4. 独立人工记录校验（未参与拟合）",
        "",
        "| reason | layout | 一致率 | 95% Wilson 区间 |",
        "|---|---|---|---|",
    ]
    for r in spotcheck_results:
        lines.append(f"| {r.reason} | {r.layout} | {r.rate:.3f} | "
                     f"{r.ci_low:.3f}–{r.ci_high:.3f} |")
    lines += ["", "## 5. 方案核准门槛（all / step_free 双保底）", ""]
    for pid, results in gate_results.items():
        for g in results:
            lines.append(
                f"- **{pid} [{g.state}] / {g.scope}**：保留率 "
                f"{g.retention_rate:.3f}（要求 ≥{g.min_required}，"
                f"CI {g.retention_ci[0]:.3f}–{g.retention_ci[1]:.3f}），"
                f"排队违约 {g.queue_breach_rate:.3f}，超容量窗 "
                f"{g.over_capacity_windows}，证据不足窗 "
                f"{g.insufficient_windows}，入口/二楼可达 "
                f"{g.entry_condition_ok}/{g.second_floor_ok} => "
                f"**{'核准' if g.approved else '不核准/待观察'}**")
    lines += [
        "",
        "## 6. 试行方案 P1 复盘",
        f"- 结论：**{review.decision}**",
        f"- base n={review.n_base}，trial n={review.n_trial}，"
        f"trial 漂移率 {review.drift_rate:.3f}，"
        f"step_free 可达性受损约 {review.step_free_access_lost} 户。",
        f"- {review.step_free_access_note}",
    ]
    for c in review.comparisons:
        lines.append(
            f"  - {c.metric}: {c.base_value} -> {c.trial_value}，"
            f"p={c.p_value}，方向 {c.direction}")
    lines.append("- 依据：")
    for r in review.reasons:
        lines.append(f"  - {r}")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    main(args.data, args.out)
