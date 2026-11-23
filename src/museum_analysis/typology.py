"""可重复的参观方式分型与跨开放状态的类型对应。

设计要点
--------
- 分型只在 baseline(regular) 家庭上拟合，trial/held_out 只做预测，
  防止一期数据改变同名类型的含义（概念漂移先检测后对齐）。
- 簇数 K 用轮廓系数在 2..MAX_K 中选择，固定 random_state 保证可重复。
- 类型语义由 base 期簇心在“体验维度特征”上的排序命名（快线、亲子互动等），
  名称绑定到 base 簇心而不是某一期的数据分布。
- trial 期通过“到 base 簇心的归一化距离”做类型对齐；若最近距离超过
  DRIFT_THRESHOLD，则标记 drifted，明确指出不能沿用旧类型。
- 留出开放日(held_out) 与人工 spotchecks 用于独立检查区分度与稳定性。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .features import FeatureRow, standardize

MAX_K = 5
RANDOM_STATE = 20261123
# 簇心平均半径（base 训练样本到所属簇心的中位距离）的倍数；
# 超过该倍数视为在 base 语义下没有合理对应的新行为（漂移）。
DRIFT_RADIUS_RATIO = 2.0
# held_out 重新聚类与训练模型分配的一致率门槛
STABILITY_MIN = 0.75
# 业务分型集合：馆方已有的命名类型，其余作为数据发现的补充类型
BUSINESS_TYPES = ("专程亲子互动型", "快线浏览型", "讲解参与型")


@dataclass
class TypologyModel:
    k: int
    kmeans: KMeans
    mean: np.ndarray
    std: np.ndarray
    names: tuple[str, ...]
    base_centers_std: np.ndarray          # 标准化空间中的 base 簇心
    base_label_names: dict[int, str]
    base_profile: dict[int, dict[str, float]]
    cluster_radius: dict[int, float]      # 各 base 簇的中位半径，用于漂移判定
    silhouette: float
    k_scores: dict[int, float]


def _train_split(rows: list[FeatureRow]) -> list[FeatureRow]:
    return [r for r in rows if r.layout == "base" and r.sample_set == "regular"]


def select_k(x: np.ndarray) -> tuple[int, float, dict[int, float]]:
    scores: dict[int, float] = {}
    best_k, best_score = 2, -1.0
    upper = min(MAX_K, len(x) - 1)
    for k in range(2, upper + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        labels = km.fit_predict(x)
        score = float(silhouette_score(x, labels))
        scores[k] = score
        if score > best_score:
            best_k, best_score = k, score
    return best_k, best_score, scores


def _name_clusters(rows: list[FeatureRow], labels: np.ndarray,
                   names: tuple[str, ...]) -> dict[int, str]:
    """按原始（未标准化）特征均值给簇起业务名，名称绑定 base 语义。

    三个业务名按各自评分在簇间做贪心唯一分配；未获得业务名的簇
    以“数据发现型N”保留，允许从数据发现更合适的分型，但不占用馆方类型名。
    """
    idx = {n: i for i, n in enumerate(names)}
    profile: dict[int, dict[str, float]] = {}
    raw = np.vstack([r.values for r in rows])
    people = np.array([r.people for r in rows], dtype=float)
    for lab in sorted(set(labels)):
        m = raw[labels == lab].mean(axis=0)
        p = {n: float(m[idx[n]]) for n in names}
        p["_mean_people"] = float(people[labels == lab].mean())
        profile[int(lab)] = p

    scores = {
        "专程亲子互动型": {
            lab: p["hands_on_share"] + p["stay_share_G"] + p["stay_share_F"]
                 + 0.25 * (p["_mean_people"] - 2)
            for lab, p in profile.items()},
        "讲解参与型": {
            lab: p["guided_share"] + p["sessions_joined"] / 3.0
            for lab, p in profile.items()},
        "快线浏览型": {
            lab: (sum(p[f"pass_share_{z}"] for z in ("F", "G", "C"))
                  - p["span_minutes"] / 100.0 - p["stay_count"] / 10.0)
            for lab, p in profile.items()},
    }
    # 贪心：每轮在未分配的 (类型,簇) 中取最高分
    label_names: dict[int, str] = {}
    used_types: set[str] = set()
    used_labs: set[int] = set()
    candidates = [(score, t, lab) for t, per in scores.items()
                  for lab, score in per.items()]
    for score, t, lab in sorted(candidates, reverse=True):
        if t in used_types or lab in used_labs:
            continue
        label_names[lab] = t
        used_types.add(t)
        used_labs.add(lab)
    extra = 1
    for lab in sorted(profile):
        if lab not in label_names:
            label_names[lab] = f"数据发现型{extra}"
            extra += 1
    return label_names


def fit_typology(rows: list[FeatureRow]) -> TypologyModel:
    train = _train_split(rows)
    if len(train) < 4:
        raise ValueError("baseline regular 样本不足以分型")
    x_train, mean, std = standardize(train)
    k, sil, k_scores = select_k(x_train)
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(x_train)
    base_labels = km.labels_
    label_names = _name_clusters(train, base_labels, train[0].names)

    idx = {n: i for i, n in enumerate(train[0].names)}
    raw = np.vstack([r.values for r in train])
    base_profile: dict[int, dict[str, float]] = {}
    for lab in range(k):
        m = raw[base_labels == lab].mean(axis=0)
        base_profile[lab] = {n: float(m[idx[n]]) for n in train[0].names}

    # 各簇中位半径：作为“该类型正常变化范围”的经验尺度
    radii: dict[int, float] = {}
    for lab in range(k):
        d = np.linalg.norm(x_train[base_labels == lab] - km.cluster_centers_[lab],
                           axis=1)
        radii[lab] = float(np.median(d)) if len(d) else 1.0

    return TypologyModel(
        k=k, kmeans=km, mean=mean, std=std, names=train[0].names,
        base_centers_std=km.cluster_centers_.copy(),
        base_label_names=label_names, base_profile=base_profile,
        cluster_radius=radii, silhouette=sil, k_scores=k_scores,
    )


@dataclass
class Assignment:
    visit: str
    cluster: int
    type_name: str
    drift: bool
    distance: float
    layout: str
    sample_set: str
    day: str


def assign(model: TypologyModel, rows: list[FeatureRow]) -> list[Assignment]:
    x, _, _ = standardize(rows, model.mean, model.std)
    # 到每个 base 簇心的归一化欧氏距离（比 kmeans.predict 更利于漂移判定）
    dist = np.linalg.norm(
        x[:, None, :] - model.base_centers_std[None, :, :], axis=2)
    nearest = dist.argmin(axis=1)
    nearest_dist = dist.min(axis=1)
    out: list[Assignment] = []
    for row, near, d in zip(rows, nearest, nearest_dist):
        lab = int(near)
        # 漂移判定：距离超过该 base 簇经验半径的倍数，旧类型不可沿用
        drift = bool(d > model.cluster_radius[lab] * DRIFT_RADIUS_RATIO)
        out.append(Assignment(
            visit=row.visit, cluster=lab,
            type_name=model.base_label_names[lab],
            drift=drift, distance=float(round(d, 3)),
            layout=row.layout, sample_set=row.sample_set, day=row.day,
        ))
    return out


def held_out_stability(model: TypologyModel, rows: list[FeatureRow],
                       assignments: list[Assignment]) -> dict[str, float]:
    """在 held_out 家庭上重新聚类，与模型分配比较（匈牙利式最优映射后一致率）。"""
    held = [r for r in rows if r.sample_set == "held_out"]
    if len(held) <= model.k:
        return {"agreement": float("nan"), "n_held_out": float(len(held))}
    x, _, _ = standardize(held, model.mean, model.std)
    km = KMeans(n_clusters=model.k, n_init=20,
                random_state=RANDOM_STATE + 1).fit(x)
    new_labels = km.labels_
    old = np.array([a.cluster for a in assignments if a.visit in
                    {r.visit for r in held}])
    # 找新簇->旧簇的最优一一映射（按重合数）
    best_map = _best_cluster_mapping(new_labels, old, model.k)
    mapped = np.array([best_map[l] for l in new_labels])
    agreement = float((mapped == old).mean())
    return {"agreement": agreement, "n_held_out": float(len(held)),
            "passes": agreement >= STABILITY_MIN}


def _best_cluster_mapping(new_labels: np.ndarray, old_labels: np.ndarray,
                          k: int) -> dict[int, int]:
    overlap = np.zeros((k, k), dtype=int)
    for a, b in zip(new_labels, old_labels):
        overlap[a, b] += 1
    mapping: dict[int, int] = {}
    for _ in range(k):
        a, b = np.unravel_index(overlap.argmax(), overlap.shape)
        mapping[int(a)] = int(b)
        overlap[a, :] = -1
        overlap[:, b] = -1
    return mapping
