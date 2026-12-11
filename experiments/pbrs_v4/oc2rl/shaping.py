"""基于势函数的奖励塑形：Φ = 手头的东西离满足当前订单还差多少。

塑形奖励 = γ·Φ(s') − Φ(s)，回合结束那一帧 Φ = 0。势函数的形式保证沿任何轨迹，塑形奖励
之和只取决于起点和终点，不能靠绕圈子刷分，也不改变最优策略。

Φ 的计算（单位：分，和分数奖励同一个单位）：
1. 需求 = 所有当前订单的成分合起来（订单需求的描述，例如 'Pot[Cooked](SushiRice)'）
2. 场上每件相关的食材按加工进度打 0~1 分（见 stage_value）。装盘的食材：
   - 盘子正好是某张订单（完整的一道菜）：每个成分算 1
   - 盘子是某张订单的一部分（还没装完）：按装盘前的进度 + PARTIAL_PLATE_BONUS
     （装上去略有加分，但大头留给“装完”这一步，否则拆在几个盘子里和装成一盘一样值钱）
   - 其他组合：按装盘前的进度
3. 每种成分只取进度最高的前“需求份数”个（防止囤积：多拿的食材不加分）
4. Φ = points_per_unit × 进度之和 − fire_points × 着火的工作台数

煮好以后还留在锅里会过熟：进度超过 cookingTime 后，价值从“煮好”线性降到 0（到
BURN_RATIO × cookingTime 时烧焦）。这样每多煮一步都立刻扣一点，“及时出锅”有即时的梯度，
不用等到烧焦那一刻才知道。
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from . import codes
from .encoder import _merge_stacks

_WRAPPED = re.compile(r"^\w+\[\w+\]\((?P<inner>.+)\)$")

PARTIAL_PLATE_BONUS = 0.1  # 装进还没装完的盘子：比装盘前多这么多（远小于装完时跳到 1）
BURN_RATIO = 2.0           # progress 到 cookingTime 的这么多倍时烧焦（实测锅：cookingTime 12，24 时变 Ruined）


@dataclass(frozen=True)
class ShapingConfig:
    gamma: float = 0.99            # 和 PPO 的 γ 相同
    points_per_unit: float = 10.0  # 一个成分从零到装盘值 10 分；一张 3 成分的 60 分单备齐 = 30 分
    fire_points: float = 20.0      # 每个着火的工作台扣 20 分


def node_of(desc: str) -> str:
    """订单需求或盘子内容的描述 → 食材节点名，例如 'Pot[Cooked](SushiRice)' → 'SushiRice'。"""
    m = _WRAPPED.match(desc)
    return node_of(m.group("inner")) if m else desc


def _chain(node: str) -> tuple[bool, bool]:
    """(要不要切, 要不要煮/炸)。"""
    ing = codes.INGREDIENTS.get(node)
    if ing is None:
        return False, False
    return ing.raw is not None, bool(ing.cooked)


def stage_value(node: str, stage: str, progress: float = 0.0) -> float:
    """一件食材的加工进度（0~1）。

    stage: 'raw'（要切、还没切好，progress = 切菜进度）、'ready'（可装盘的状态，要煮的食材
    还没下锅）、'cooking'（在锅里，progress = 烹饪进度）、'cooked'（progress = 过熟程度，
    0 = 刚煮好，1 = 烧焦）、'burnt'、'plated'。
    """
    chop, cook = _chain(node)
    p = min(max(progress, 0.0), 1.0)
    if stage == "plated":
        return 1.0
    if stage == "burnt":
        return 0.0
    if stage == "cooked":
        return _cooked_value(chop) * (1.0 - p)
    if not chop and not cook:                        # 海苔
        return 0.5
    if chop and not cook:                            # 鱼、虾、黄瓜
        return 0.3 + 0.3 * p if stage == "raw" else 0.6
    if cook and not chop:                            # 米
        return {"ready": 0.2, "cooking": 0.4 + 0.3 * p}.get(stage, 0.2)
    return {                                         # 土豆、鸡肉
        "raw": 0.2 + 0.2 * p, "ready": 0.4, "cooking": 0.5 + 0.3 * p,
    }.get(stage, 0.2)


def _cooked_value(chop: bool) -> float:
    """刚煮好时的价值：米 0.7，土豆、鸡肉（要先切）0.8。"""
    return 0.8 if chop else 0.7


def _fits_some_order(plate_nodes: Counter, demands: list[Counter]) -> bool:
    return any(all(order[n] >= k for n, k in plate_nodes.items()) for order in demands)


def _completes_some_order(plate_nodes: Counter, demands: list[Counter]) -> bool:
    return any(plate_nodes == order for order in demands)


def _unplated_value(desc: str) -> float:
    """盘子里一个成分装盘前的进度（描述带烹饪包装就是煮好了）。"""
    node = node_of(desc)
    return stage_value(node, "cooked" if _WRAPPED.match(desc) else "ready")


def item_units(item: dict, demands: list[Counter]) -> list[tuple[str, float]]:
    """一件物品里的食材 → [(节点, 进度)]。"""
    comps = set(item.get("components") or [])
    contents = item.get("contents") or []

    if "ServerPlate" in comps or "ServerCleanPlateStack" in comps:
        nodes = Counter(node_of(d) for d in contents)
        if _completes_some_order(nodes, demands):
            return [(node_of(d), 1.0) for d in contents]
        if _fits_some_order(nodes, demands):
            return [(node_of(d), min(_unplated_value(d) + PARTIAL_PLATE_BONUS, 1.0)) for d in contents]
        return [(node_of(d), _unplated_value(d)) for d in contents]

    cooking = item.get("cooking")
    if cooking is not None:
        state = cooking.get("state", "")
        cook_time = float(cooking.get("cookingTime") or 0.0)
        frac = float(cooking.get("progress", 0.0)) / cook_time if cook_time > 0 else 0.0
        if state in codes.BURNT_STATES:
            stage, p = "burnt", 0.0
        elif state in codes.COOKED_STATES:
            # 过熟程度：progress 从 cookingTime 到 BURN_RATIO × cookingTime 对应 0 → 1
            stage, p = "cooked", (frac - 1.0) / (BURN_RATIO - 1.0)
        else:
            stage, p = "cooking", frac
        return [(n, stage_value(n, stage, p)) for n in contents]

    if item.get("nextPrefab"):
        node = item["nextPrefab"].get("ingredient")
        return [(node, stage_value(node, "raw", float(item.get("chopProgress", 0.0))))] if node else []

    if item.get("ingredient"):
        node = item["ingredient"]
        return [(node, stage_value(node, "ready"))]

    return []


def potential(snapshot: dict[str, Any], cfg: ShapingConfig = ShapingConfig()) -> float:
    """Φ(s)，单位是分。"""
    orders = (snapshot.get("orders") or {}).get("active") or []
    demands = [Counter(node_of(d) for d in o.get("contents") or []) for o in orders]
    need: Counter = Counter()
    for d in demands:
        need.update(d)

    by_node: dict[str, list[float]] = {}
    for item in _merge_stacks(snapshot.get("items") or [], _NullCtx()):
        for node, value in item_units(item, demands):
            if node in need:
                by_node.setdefault(node, []).append(value)

    progress = sum(sum(sorted(values, reverse=True)[:need[node]]) for node, values in by_node.items())
    return cfg.points_per_unit * progress - cfg.fire_points * count_fires(snapshot)


def count_fires(snapshot: dict[str, Any]) -> int:
    return sum(1 for s in (snapshot.get("stations") or {}).get("list") or [] if s.get("onFire"))


class Shaper:
    """按步给出塑形奖励。reset 时传第一帧的 Φ，之后每步传新一帧的 Φ（用 potential() 算）。"""

    def __init__(self, cfg: ShapingConfig = ShapingConfig()):
        self.cfg = cfg
        self.phi = 0.0

    def reset(self, phi: float) -> None:
        self.phi = phi

    def step(self, phi: float, terminated: bool) -> float:
        phi_next = 0.0 if terminated else phi  # 回合结束那一帧 Φ = 0
        reward = self.cfg.gamma * phi_next - self.phi
        self.phi = phi_next
        return reward


class _NullCtx:
    """_merge_stacks 要一个能记警告的上下文；塑形不关心警告（编码器已经报过了）。"""

    def warn(self, message: str) -> None:
        pass
