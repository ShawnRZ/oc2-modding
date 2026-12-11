"""编码表和查表规则。

- 物体编码表：doc/rl_obs_encoding.zh-CN.md 第 2 节
- 工作台编码表：第 3 节，识别规则见 3.1 节
- 物体编码的查法：13.3 节
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

EMPTY = 0
UNKNOWN = 1

# ---------- 物体编码（第 2 节） ----------

SEAWEED = 2
SUSHI_RICE = 3
SUSHI_RICE_COOKED = 4
FISH = 5
FISH_CHOPPED = 6
PRAWN = 7
PRAWN_CHOPPED = 8
CUCUMBER = 9
CUCUMBER_CHOPPED = 10
POTATO = 11
POTATO_CHOPPED = 12
POTATO_FRIED = 13
CHICKEN = 14
CHICKEN_CHOPPED = 15
CHICKEN_FRIED = 16
PLATE = 17
DIRTY_PLATE = 18
EXTINGUISHER = 19
POT = 20
FRYER_BASKET = 21
BURNT = 22


@dataclass(frozen=True)
class Ingredient:
    """一种食材在各个状态下的编号，键是游戏的食材节点名（IngredientOrderNode）。"""

    ready: int
    """可装盘的状态：不用切的食材本身，或者切好的食材。"""
    raw: int | None = None
    """要切的食材切之前的状态；不用切的食材为 None。"""
    cooked: dict[str, int] = field(default_factory=dict)
    """烹饪类型（CookingStepData 的名字，例如 "Pot"）→ 煮或炸之后的编号。"""


INGREDIENTS: dict[str, Ingredient] = {
    "Seaweed": Ingredient(ready=SEAWEED),
    "SushiRice": Ingredient(ready=SUSHI_RICE, cooked={"Pot": SUSHI_RICE_COOKED}),
    "SushiFish": Ingredient(ready=FISH_CHOPPED, raw=FISH),
    "SushiPrawn": Ingredient(ready=PRAWN_CHOPPED, raw=PRAWN),
    "Cucumber": Ingredient(ready=CUCUMBER_CHOPPED, raw=CUCUMBER),
    "Potato": Ingredient(ready=POTATO_CHOPPED, raw=POTATO, cooked={"DeepFatFryer": POTATO_FRIED}),
    "NuggetChicken": Ingredient(ready=CHICKEN_CHOPPED, raw=CHICKEN, cooked={"DeepFatFryer": CHICKEN_FRIED}),
}

# 炊具：按烹饪类型（ServerCookingHandler.AccessCookingType）区分
COOKERS: dict[str, int] = {
    "Pot": POT,
    "DeepFatFryer": FRYER_BASKET,
}

# 炊具的烹饪状态（CookingUIController.State）
COOKED_STATES = frozenset({"Completed", "OverDoing"})
BURNT_STATES = frozenset({"Ruined"})

# ---------- 工作台编码（第 3 节） ----------

COUNTER = 2
CHOPPING_BOARD = 3
HOB = 4
FRYER = 5
BIN = 6
SERVING_WINDOW = 7
PLATE_RETURN = 8
SINK = 9
DRYING_RACK = 10
CORNER_COUNTER = 17

# 快照里 stations[].kind（StateSnapshot.StationKind，按 3.1 节的组件规则算出）→ 编号
STATION_KINDS: dict[str, int] = {
    "Counter": COUNTER,
    "ChoppingBoard": CHOPPING_BOARD,
    "Hob": HOB,
    "Fryer": FRYER,
    "Bin": BIN,
    "ServingWindow": SERVING_WINDOW,
    "PlateReturn": PLATE_RETURN,
    "Sink": SINK,
    "DryingRack": DRYING_RACK,
    "CornerCounter": CORNER_COUNTER,
}

# 原料台：按产出的预制体名（PickupItemSpawner.m_itemPrefab）选编号
CRATES: dict[str, int] = {
    "SushiRice": 11,
    "SushiFish": 12,
    "Seaweed": 13,
    "SushiPrawn": 14,
    "Potato": 15,
    "NuggetChicken": 16,
    "Cucumber": 18,
}

# ---------- 查表 ----------

# 节点描述：烹饪类型[烹饪进度](里面的内容)，例如 "Pot[Cooked](SushiRice)"
_WRAPPED = re.compile(r"(?P<step>\w+)\[(?P<progress>\w+)\]\((?P<inner>.+)\)")


def content_code(descriptor: str) -> int | None:
    """盘子内容或订单需求的一项（节点描述）→ 物体编号；查不到返回 None。

    - "SushiFish"                    → 6 鱼-切
    - "Pot[Cooked](SushiRice)"       → 4 寿司米-煮
    - "DeepFatFryer[Burnt](Potato)"  → 22 焦
    """
    m = _WRAPPED.fullmatch(descriptor)
    if m is None:
        ing = INGREDIENTS.get(descriptor)
        return ing.ready if ing else None

    progress = m["progress"]
    if progress == "Burnt":
        return BURNT
    ing = INGREDIENTS.get(m["inner"])
    if ing is None:
        return None
    if progress == "Cooked":
        return ing.cooked.get(m["step"])
    return ing.ready  # Raw：还没熟，按里面的食材本身算


def cooker_content_code(node: str, state: str, cooking_type: str | None) -> int | None:
    """炊具里的一项内容 → 物体编号（13.2 节）。

    游戏在炊具里只记生原料，按炊具的烹饪状态换成“现在倒出来会得到什么”。
    """
    if state in BURNT_STATES:
        return BURNT
    code = content_code(node)  # 内容通常是单个节点名；保险起见也接受带包装的描述
    if code is None or state not in COOKED_STATES:
        return code
    ing = INGREDIENTS.get(node)
    if ing is None or cooking_type is None:
        return None
    return ing.cooked.get(cooking_type)


def station_code(kind: str | None, dispenses: str | None) -> int | None:
    """工作台类型 → 编号；查不到返回 None。"""
    if kind == "Crate":
        return CRATES.get(dispenses or "")
    return STATION_KINDS.get(kind or "")
