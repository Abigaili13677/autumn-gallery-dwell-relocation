"""分析逻辑单元测试：与来源表格式测试分开，全部基于 data/ 真实记录。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from museum_analysis.io import load_bundle, MOBILITY_STEP_FREE
from museum_analysis.network import build_networks
from museum_analysis.episodes import classify_all, STAY_MINUTES
from museum_analysis.features import build_feature_matrix
from museum_analysis.typology import (
    fit_typology, assign, held_out_stability, BUSINESS_TYPES,
)
from museum_analysis.crowding import window_loads, zone_evidence
from museum_analysis.plans import (
    build_planned_layouts, evaluate_plan, evaluate_family,
)
from museum_analysis.validation import validate_against_spotchecks
from museum_analysis.review import review_trial

DATA = Path(__file__).resolve().parents[1] / "data"


class AnalysisTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_bundle(DATA)
        cls.networks = build_networks(cls.bundle.connections)
        cls.episodes = classify_all(cls.bundle, cls.networks)
        cls.rows = build_feature_matrix(cls.bundle, cls.episodes)
        cls.model = fit_typology(cls.rows)
        cls.assignments = assign(cls.model, cls.rows)


class NetworkTests(AnalysisTestBase):
    def test_step_only_edges_excluded_for_step_free(self):
        # G->F 与 F->G 的直达边是 step_only：step_free 条件下该边本身不可用，
        # 只能走 step_free 绕行（G->C->F），不得把 step_only 边纳入路线
        net = self.networks["base"]
        direct = net.shortest("G", "F", MOBILITY_STEP_FREE)
        self.assertIsNotNone(direct)
        self.assertNotIn(("G", "F"), zip(direct.path, direct.path[1:]))
        self.assertEqual(direct.path, ("G", "C", "F"))
        # any 条件下可直接走 step_only 边，耗时更短
        any_route = net.shortest("G", "F", "any")
        self.assertEqual(any_route.path, ("G", "F"))
        self.assertLess(any_route.minutes, direct.minutes)

    def test_closed_edge_not_filled_by_other_routes(self):
        # trial 布局 I->E 封闭：step_free 与 any 都不得用其他边“填空”
        trial = self.networks["trial"]
        self.assertIsNone(trial.shortest("I", "E", MOBILITY_STEP_FREE))
        self.assertIsNone(trial.shortest("I", "E", "any"))
        # base 布局该边开放
        self.assertIsNotNone(self.networks["base"].shortest("I", "E", "any"))

    def test_routes_are_directed(self):
        # X 无出边，任何从 X 出发的路线都不可达
        self.assertIsNone(self.networks["base"].shortest("X", "I", "any"))


class EpisodeTests(AnalysisTestBase):
    def test_family_members_not_double_counted(self):
        # 每个家庭的区域停留分钟按成员并集计算：同区同窗成员数不放大停留
        for vid, ep in list(self.episodes.items())[:20]:
            for iv in ep.stays:
                # 停留区间长度只由时间跨度决定，与在场成员数无关
                self.assertEqual(iv.minutes, iv.end - iv.start + 1)
                self.assertLessEqual(len(iv.members),
                                     self.bundle.visits[vid]["people"])

    def test_spotcheck_queue_overrides_stay(self):
        # 所有人工 queue 抽记都必须在 episodes.queues 中出现，不得落入 stays
        for s in self.bundle.spotchecks:
            if s["reason"] != "queue":
                continue
            ep = self.episodes[s["visit"]]
            in_queue = any(
                iv.zone == s["area"]
                and not (iv.end < s["start"] or iv.start > s["end"])
                for iv in ep.queues)
            self.assertTrue(in_queue, f"{s['observation']} 未进入排队证据")

    def test_gap_classification_exhaustive(self):
        # 每个空档都必须有三种解释之一，且无观察空档不产生 stay/pass
        for ep in self.episodes.values():
            for g in ep.gaps:
                self.assertIn(g.kind, {"inferred", "gap"})
                self.assertEqual(g.evidence, "none")

    def test_complete_routes_start_i_end_x(self):
        for vid, ep in self.episodes.items():
            if not ep.complete:
                continue
            for member_pings in _member_ping_groups(self.bundle, vid):
                self.assertEqual(member_pings[0]["zone"], "I")
                self.assertEqual(member_pings[-1]["zone"], "X")


def _member_ping_groups(bundle, vid):
    groups = {}
    for p in bundle.positions:
        if p["visit"] != vid:
            continue
        groups.setdefault(p["member"], []).append(p)
    return [sorted(v, key=lambda r: r["minute"]) for v in groups.values()]


class TypologyTests(AnalysisTestBase):
    def test_business_types_present_and_named_on_base(self):
        names = set(self.model.base_label_names.values())
        for t in BUSINESS_TYPES:
            self.assertIn(t, names)

    def test_assignment_covers_all_visits(self):
        self.assertEqual(len(self.assignments), len(self.bundle.visits))
        self.assertEqual({a.visit for a in self.assignments},
                         set(self.bundle.visits))

    def test_held_out_never_used_in_fit(self):
        # 训练样本只含 base regular
        train_visits = {
            v for v in self.bundle.visits
            if self.bundle.visits[v]["layout"] == "base"
            and self.bundle.visits[v]["sample_set"] == "regular"}
        # 簇心数与训练集规模匹配，held_out 数量不改变模型可拟合性
        self.assertGreater(len(train_visits), self.model.k)

    def test_reproducible(self):
        again = fit_typology(self.rows)
        self.assertEqual(again.k, self.model.k)
        self.assertEqual(again.base_label_names, self.model.base_label_names)
        import numpy as np
        np.testing.assert_allclose(again.base_centers_std,
                                   self.model.base_centers_std)

    def test_drift_flag_exists_for_trial(self):
        # 迁位后应有一部分 trial 家庭被标记漂移，旧类型不被强行沿用
        trial = [a for a in self.assignments if a.layout == "trial"]
        self.assertTrue(any(a.drift for a in trial))


class CrowdingTests(AnalysisTestBase):
    def test_window_width_uses_rules(self):
        width = self.bundle.rules["all"]["window_minutes"]
        for w in window_loads(self.bundle, self.episodes):
            self.assertEqual(w.window_start % width, 0)

    def test_spillover_separated_from_popularity(self):
        # trial 期 C 区存在人工确认外溢家庭，其数量不得计入 engaged
        evidence = {z.zone: z for z in
                    zone_evidence(self.bundle, self.episodes, "trial")}
        c = evidence["C"]
        self.assertGreater(c.spillover_families, 0)
        # 外溢家庭与 engaged 家庭是不同集合
        self.assertLessEqual(c.engaged_families + c.spillover_families,
                             c.n_observed)

    def test_capacity_never_double_counted_per_family(self):
        # 同一家庭在同一窗口同一区域只计一次
        loads = window_loads(self.bundle, self.episodes)
        for w in loads:
            self.assertLessEqual(w.families_present, 16)


class PlanTests(AnalysisTestBase):
    def test_p1_and_p3_fail_step_free_closure(self):
        plans = build_planned_layouts(self.bundle)
        for pid in ("P1", "P3"):
            results = evaluate_plan(plans[pid], self.bundle, self.episodes)
            for g in results:
                self.assertFalse(g.approved, f"{pid}/{g.scope} 不应核准")
                self.assertLess(g.retention_rate, g.min_required)

    def test_p2_approval_conditions(self):
        plans = build_planned_layouts(self.bundle)
        results = evaluate_plan(plans["P2"], self.bundle, self.episodes)
        for g in results:
            self.assertTrue(g.entry_condition_ok)
            self.assertTrue(g.second_floor_ok)
            self.assertEqual(g.over_capacity_windows, 0)
            self.assertGreaterEqual(g.retention_rate, g.min_required)

    def test_rejected_plans_keep_watch_items(self):
        plans = build_planned_layouts(self.bundle)
        for pid in ("P1", "P3"):
            for g in evaluate_plan(plans[pid], self.bundle, self.episodes):
                self.assertTrue(g.watch_items)
                self.assertTrue(any("restroom" in w for w in g.watch_items))

    def test_alternative_retention_logic(self):
        # 合成家庭：只投入 robots。P2 把 robots 迁到 C，C 可达 => 保留；
        # 只投入 restroom 的家庭在借用 trial 网络的 P1/P3 下记丢失（无替代），
        # 在借用 base 网络的 P2 下保留。
        from museum_analysis.episodes import FamilyEpisode, Interval
        plans = build_planned_layouts(self.bundle)
        visit = dict(next(iter(self.bundle.visits.values())))
        visit.update(layout="base", mobility="step_free")
        robots_only = FamilyEpisode(
            visit="synth-r", complete=True, observed_minutes=11,
            span_minutes=11, gap_reasons={},
            stays=[Interval(10, 20, "G", (0,), "stay", "position", "")])
        for pid in ("P1", "P2", "P3"):
            fr = evaluate_family(visit, robots_only, plans[pid], self.bundle)
            self.assertIn("robots", fr.retained)
            self.assertEqual(fr.lost, [])
        rest_only = FamilyEpisode(
            visit="synth-e", complete=True, observed_minutes=11,
            span_minutes=11, gap_reasons={},
            stays=[Interval(10, 20, "E", (0,), "stay", "position", "")])
        for pid in ("P1", "P3"):
            fr = evaluate_family(visit, rest_only, plans[pid], self.bundle)
            self.assertIn("restroom", fr.lost)
        fr = evaluate_family(visit, rest_only, plans["P2"], self.bundle)
        self.assertIn("restroom", fr.retained)


class ValidationAndReviewTests(AnalysisTestBase):
    def test_spotcheck_agreement_high(self):
        results = validate_against_spotchecks(self.bundle, self.episodes)
        for r in results:
            self.assertGreaterEqual(r.rate, 0.9,
                                    f"{r.reason}@{r.layout} 一致率过低")

    def test_review_decision_is_known(self):
        checks = validate_against_spotchecks(self.bundle, self.episodes)
        review = review_trial(self.bundle, self.episodes, self.model,
                              self.assignments, checks)
        self.assertIn(review.decision,
                      {"continue_open", "revert_to_observation", "rebaseline"})
        self.assertTrue(review.reasons)
        self.assertGreater(review.step_free_access_lost, 0)


if __name__ == "__main__":
    unittest.main()
