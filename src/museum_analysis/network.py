"""分布局、分无障碍条件的有向可达网络。

规则（来自 data-contract.md 与 connections.csv）：
- connections 为有向边，base_minutes 是该路段的通行分钟数。
- access=step_only 的边不能为 step_free 访客使用。
- state=closed 的边不参与任何可行路线计算；无障碍路线关闭时
  不再用常规可达性“填空”，即不允许借 step_only 边绕行。
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

from .io import MOBILITY_STEP_FREE


@dataclass(frozen=True)
class Route:
    origin: str
    dest: str
    minutes: int
    path: tuple[str, ...]
    usable: bool


class LayoutNetwork:
    def __init__(self, layout: str, edges: list[dict]):
        self.layout = layout
        self._adj_all: dict[str, list[tuple[str, int]]] = {}
        self._adj_step_free: dict[str, list[tuple[str, int]]] = {}
        for e in edges:
            if e["layout"] != layout or e["state"] != "open":
                continue
            self._adj_all.setdefault(e["origin"], []).append(
                (e["dest"], e["base_minutes"]))
            if e["access"] == "step_free":
                self._adj_step_free.setdefault(e["origin"], []).append(
                    (e["dest"], e["base_minutes"]))

    def _adj(self, mobility: str) -> dict[str, list[tuple[str, int]]]:
        if mobility == MOBILITY_STEP_FREE:
            return self._adj_step_free
        return self._adj_all

    def shortest(self, origin: str, dest: str, mobility: str) -> Route | None:
        """返回有向最短路线；不可达时返回 None（不做跨条件绕行）。"""
        if origin == dest:
            return Route(origin, dest, 0, (origin,), True)
        adj = self._adj(mobility)
        queue: list[tuple[int, str, tuple[str, ...]]] = [(0, origin, (origin,))]
        best: dict[str, int] = {origin: 0}
        while queue:
            cost, node, path = heapq.heappop(queue)
            if cost > best.get(node, 10**9):
                continue
            if node == dest:
                return Route(origin, dest, cost, path, True)
            for nxt, minutes in adj.get(node, []):
                new_cost = cost + minutes
                if new_cost < best.get(nxt, 10**9):
                    best[nxt] = new_cost
                    heapq.heappush(queue, (new_cost, nxt, path + (nxt,)))
        return None

    def reachable(self, origin: str, dest: str, mobility: str) -> bool:
        return self.shortest(origin, dest, mobility) is not None

    def all_routes(self, zones: list[str], mobility: str) -> dict[tuple[str, str], Route]:
        out: dict[tuple[str, str], Route] = {}
        for a in zones:
            for b in zones:
                route = self.shortest(a, b, mobility)
                if route is not None:
                    out[(a, b)] = route
        return out


def build_networks(connections: list[dict]) -> dict[str, LayoutNetwork]:
    layouts = sorted({c["layout"] for c in connections})
    return {layout: LayoutNetwork(layout, connections) for layout in layouts}
