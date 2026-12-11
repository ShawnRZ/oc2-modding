"""把 F12 快照（OC2Modding/StateSnapshot.cs 输出的 JSON）编码成观测。

观测的定义见 doc/rl_obs_encoding.zh-CN.md，编码器的实现约定见第 13 节。
做法是先按文档拼出每一行的完整向量（item 24 维、厨师 38 维、工作台 39 维、
散放物品 32 维、订单 16 维），最后才按 13.1 节拆成编码字段和数值字段两个数组。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import codes

log = logging.getLogger(__name__)

Snapshot = dict[str, Any]

MAX_ORDERS = 5
MAX_CHEFS = 4
MAX_STATIONS = 48
MAX_LOOSE = 64
MAX_CONTENTS = 6

GLOBAL_DIM = 7
ORDER_DIM = 16
ITEM_DIM = 24
CHEF_DIM = 14 + ITEM_DIM
TARGET_DIM = 2 * MAX_CHEFS  # J、K 目标标记（7.3 节）：[被第 1–4 位厨师当作 J 目标, 被第 1–4 位厨师当作 K 目标]
STATION_OWN_DIM = 7 + TARGET_DIM
STATION_DIM = STATION_OWN_DIM + ITEM_DIM
LOOSE_DIM = TARGET_DIM + ITEM_DIM

UNLIMITED_TIME = 1000.0  # 12.2 节：无限时模式按 1000 秒算

# 编码字段所在的列（13.1 节），其余列是数值字段
ITEM_CODE_COLS = (4, 9, 17, 19, 20, 21, 22, 23)  # 所在工作台、容器、物体 1、物体 2–6
ORDER_CODE_COLS = tuple(range(6))  # 需求 1–6
CHEF_CODE_COLS = tuple(14 + c for c in ITEM_CODE_COLS)
STATION_CODE_COLS = (0,) + tuple(STATION_OWN_DIM + c for c in ITEM_CODE_COLS)
LOOSE_CODE_COLS = tuple(TARGET_DIM + c for c in ITEM_CODE_COLS)


def T(t: float) -> list[float]:
    """截断多尺度时间编码（第 5 节）。"""
    t = max(0.0, float(t))
    return [min(t, 10.0) / 10.0, min(t, 100.0) / 100.0, min(t, 1000.0) / 1000.0]


@dataclass
class Observation:
    """13.1 节的输出形式。编码字段是整数，数值字段是 float32，掩码有效行为 1。"""

    global_nums: np.ndarray  # [7]
    order_codes: np.ndarray  # [5, 6]
    order_nums: np.ndarray  # [5, 10]
    order_mask: np.ndarray  # [5]
    chef_codes: np.ndarray  # [4, 8]
    chef_nums: np.ndarray  # [4, 30]
    chef_mask: np.ndarray  # [4]
    station_codes: np.ndarray  # [48, 9]
    station_nums: np.ndarray  # [48, 30]
    station_mask: np.ndarray  # [48]
    loose_codes: np.ndarray  # [64, 8]
    loose_nums: np.ndarray  # [64, 24]
    loose_mask: np.ndarray  # [64]
    warnings: list[str] = field(default_factory=list)
    """编码过程中遇到的问题，例如编码表以外的东西（编成 1）、行数超过上限。"""


class Frame:
    """世界坐标 → 观测坐标（4.1 节）：原点是网格 0 的格子 (0,0,0)，用网格 0 的坐标轴，单位是格。"""

    def __init__(self, grid0: dict[str, Any]):
        self.ox, _, self.oz = grid0["cell0Pos"]
        cell = grid0.get("cellSize") or [1.2, 1.0, 1.2]
        self.sx, self.sz = cell[0], cell[2]
        theta = math.radians(grid0.get("rotationY", 0.0))
        self.cos, self.sin = math.cos(theta), math.sin(theta)

    def _rotate(self, dx: float, dz: float) -> tuple[float, float]:
        # 世界轴 → 网格局部轴：Unity 绕 y 轴旋转的逆变换
        return dx * self.cos - dz * self.sin, dx * self.sin + dz * self.cos

    def pos(self, world: list[float]) -> tuple[float, float]:
        """世界坐标 [x, y, z] → 格。"""
        lx, lz = self._rotate(world[0] - self.ox, world[2] - self.oz)
        return lx / self.sx, lz / self.sz

    def vec(self, dx: float, dz: float) -> tuple[float, float]:
        """世界坐标里的位移或速度（x、z 分量）→ 格（或格/秒）。"""
        lx, lz = self._rotate(dx, dz)
        return lx / self.sx, lz / self.sz

    def direction(self, dx: float, dz: float) -> tuple[float, float]:
        """方向向量只旋转、不缩放。"""
        return self._rotate(dx, dz)


class _Context:
    def __init__(self, snapshot: Snapshot):
        self.snapshot = snapshot
        self.warnings: list[str] = []
        self.frame = Frame(snapshot["grids"][0])

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        log.warning(message)

    def code_or_unknown(self, code: int | None, what: str) -> int:
        if code is None:
            self.warn(f"编码表里没有 {what}，编为 1（未知）")
            return codes.UNKNOWN
        return code


@dataclass
class FullRows:
    """拆分之前的完整行，和文档各节的向量逐位对应，便于测试和调试。"""

    global_row: list[float]
    orders: list[list[float]]
    chefs: list[list[float]]
    stations: list[list[float]]
    loose: list[list[float]]
    warnings: list[str]


def encode(snapshot: Snapshot) -> Observation:
    """把一份快照编码成观测（13.1 节的输出形式）。"""
    return pack(encode_rows(snapshot))


def pack(rows: FullRows) -> Observation:
    """把完整行补位、拆分成 13.1 节的输出形式。"""
    order_codes, order_nums, order_mask = _pack(rows.orders, MAX_ORDERS, ORDER_DIM, ORDER_CODE_COLS)
    chef_codes, chef_nums, chef_mask = _pack(rows.chefs, MAX_CHEFS, CHEF_DIM, CHEF_CODE_COLS)
    station_codes, station_nums, station_mask = _pack(rows.stations, MAX_STATIONS, STATION_DIM, STATION_CODE_COLS)
    loose_codes, loose_nums, loose_mask = _pack(rows.loose, MAX_LOOSE, LOOSE_DIM, LOOSE_CODE_COLS)
    return Observation(
        global_nums=np.asarray(rows.global_row, dtype=np.float32),
        order_codes=order_codes, order_nums=order_nums, order_mask=order_mask,
        chef_codes=chef_codes, chef_nums=chef_nums, chef_mask=chef_mask,
        station_codes=station_codes, station_nums=station_nums, station_mask=station_mask,
        loose_codes=loose_codes, loose_nums=loose_nums, loose_mask=loose_mask,
        warnings=list(rows.warnings),
    )


def encode_rows(snapshot: Snapshot) -> FullRows:
    """把一份快照编码成各部分的完整行（还没有补位、拆分）。"""
    ctx = _Context(snapshot)

    # 厨师按玩家编号排序（7.2 节）；item 的“所在厨师”是这个顺序里的下标
    chefs = sorted(snapshot.get("chefs") or [], key=lambda c: c["player"])
    if len(chefs) > MAX_CHEFS:
        ctx.warn(f"厨师有 {len(chefs)} 位，超过上限 {MAX_CHEFS}，多出的丢弃")
        chefs = chefs[:MAX_CHEFS]
    chef_index = {c["player"]: i for i, c in enumerate(chefs)}

    stations = _sorted_stations(snapshot, ctx)
    station_by_id = {s["entityId"]: s for s in stations}
    station_codes = {
        s["entityId"]: ctx.code_or_unknown(
            codes.station_code(s.get("kind"), s.get("dispenses")),
            f"工作台 {s.get('object')}（kind={s.get('kind')}, dispenses={s.get('dispenses')}）",
        )
        for s in stations
    }

    items = _merge_stacks(snapshot.get("items") or [], ctx)

    # 每件物品只出现一次（10.1 节）：手上 → 厨师行，工作台上 → 工作台行，其余 → 散放物品
    held: dict[int, dict] = {}
    placed: dict[int, dict] = {}
    loose: list[dict] = []
    for item in items:
        on_station = (item.get("onStation") or {}).get("entityId")
        if item.get("heldBy") is not None and item["heldBy"] in chef_index:
            held[item["heldBy"]] = item
        elif on_station in station_by_id:
            placed[on_station] = item
        else:
            if item.get("attached"):
                # 吸附在别的东西上，却既不在手上、也不在工作台上：说明有归属关系没处理到
                ctx.warn(f"物品 {item.get('object')}（id {item.get('entityId')}）吸附在未知的东西上，暂按散放物品处理")
            loose.append(item)

    def item_row(item: dict | None, station_id: int | None, player: int | None) -> list[float]:
        if item is None:
            return [0.0] * ITEM_DIM
        return _item_row(item, station_codes.get(station_id, codes.EMPTY), chef_index.get(player), ctx)

    # 水槽里的脏盘子已经不是物体，用水槽的状态合成 item（13.2 节）
    for sink in snapshot.get("washing") or []:
        if sink.get("plateCount", 0) <= 0:
            continue
        sid = sink.get("entityId")
        if sid not in station_by_id:
            ctx.warn(f"水槽 {sink.get('object')} 不在工作台列表里，跳过它的脏盘子")
            continue
        if sid in placed:
            ctx.warn(f"水槽 {sink.get('object')} 上同时有物品和脏盘子，保留物品")
            continue
        placed[sid] = _sink_item(sink, station_by_id[sid])

    if len(loose) > MAX_LOOSE:
        ctx.warn(f"散放物品有 {len(loose)} 件，超过上限 {MAX_LOOSE}，多出的丢弃")
        loose = loose[:MAX_LOOSE]

    station_flags, loose_flags = _target_flags(chefs, stations, placed, held, loose, _stack_of(snapshot), ctx)

    # ---- 厨师 ----
    chef_rows = [_chef_row(c, item_row(held.get(c["player"]), None, c["player"]), ctx) for c in chefs]

    # ---- 工作台 ----
    station_rows = [
        _station_row(s, station_codes[s["entityId"]], flags,
                     item_row(placed.get(s["entityId"]), s["entityId"], None), ctx)
        for s, flags in zip(stations, station_flags)
    ]

    # ---- 散放物品 ----
    loose_rows = [flags + item_row(item, None, None) for item, flags in zip(loose, loose_flags)]

    # ---- 订单 ----
    orders = (snapshot.get("orders") or {}).get("active") or []
    if len(orders) > MAX_ORDERS:
        ctx.warn(f"订单有 {len(orders)} 单，超过上限 {MAX_ORDERS}，多出的丢弃")
        orders = orders[:MAX_ORDERS]
    order_rows = [_order_row(o, i, ctx) for i, o in enumerate(orders)]

    return FullRows(
        global_row=_global_row(snapshot, ctx),
        orders=order_rows,
        chefs=chef_rows,
        stations=station_rows,
        loose=loose_rows,
        warnings=ctx.warnings,
    )


# ---------- 各部分的完整行 ----------


def _item_row(item: dict, station_code: int, chef_idx: int | None, ctx: _Context) -> list[float]:
    """一个 item 的 24 维完整向量（6.1 节）。"""
    row = [0.0] * ITEM_DIM
    row[0], row[1] = ctx.frame.pos(item["pos"])
    vel = item.get("velocity") or [0.0, 0.0, 0.0]
    row[2], row[3] = ctx.frame.vec(vel[0], vel[2])
    row[4] = station_code
    if chef_idx is not None:
        row[5 + chef_idx] = 1.0

    comps = set(item.get("components") or [])
    cooking = item.get("cooking")
    name = item.get("object")
    contents: list[int] = []

    if "ServerPlate" in comps or "ServerCleanPlateStack" in comps:
        # 干净盘子：单张盘子和盘子堆都写成“容器 = 盘子”（6.4 节）
        row[9] = codes.PLATE
        row[10] = float(item.get("stackSize", 1))
        for desc in item.get("contents") or []:
            contents.append(ctx.code_or_unknown(codes.content_code(desc), f"盘子 {name} 的内容 {desc!r}"))
    elif cooking is not None:
        # 炊具：锅、炸篮（6.3 节、13.2 节）
        cooking_type = cooking.get("cookingType")
        row[9] = ctx.code_or_unknown(codes.COOKERS.get(cooking_type or ""), f"炊具 {name}（cookingType={cooking_type}）")
        state = cooking.get("state", "")
        for node in item.get("contents") or []:
            contents.append(ctx.code_or_unknown(
                codes.cooker_content_code(node, state, cooking_type), f"炊具 {name} 的内容 {node!r}（{state}）"))
        cook_time = float(cooking.get("cookingTime", 0.0))
        progress = float(cooking.get("progress", 0.0)) if contents else 0.0  # 空炊具：表示放进食材后要多久
        row[11:14] = T(max(0.0, cook_time - progress))
        row[14:17] = T(max(0.0, 2.0 * cook_time - progress))
    elif "ServerDirtyPlateStack" in comps:
        # 脏盘子不是容器，写在物体 1；水槽里合成的脏盘子还带着洗盘进度（6.4 节、13.2 节）
        row[10] = float(item.get("stackSize", 1))
        row[18] = float(item.get("washProgress", 0.0))
        contents = [codes.DIRTY_PLATE]
    elif "ServerFireExtinguishSpray" in comps:
        contents = [codes.EXTINGUISHER]
    elif item.get("nextPrefab"):
        # 生的、要切的食材：自己没有食材节点，用切好后那个预制体的节点（13.3 节）
        node = item["nextPrefab"].get("ingredient")
        ing = codes.INGREDIENTS.get(node or "")
        contents = [ctx.code_or_unknown(ing.raw if ing else None, f"生食材 {name}（切好后的节点 {node}）")]
        row[18] = float(item.get("chopProgress", 0.0))
    elif item.get("ingredient"):
        node = item["ingredient"]
        ing = codes.INGREDIENTS.get(node)
        contents = [ctx.code_or_unknown(ing.ready if ing else None, f"食材 {name}（节点 {node}）")]
    else:
        contents = [ctx.code_or_unknown(None, f"物品 {name}（组件 {sorted(comps)}）")]

    _put_contents(row, contents, ctx, name)
    return row


def _put_contents(row: list[float], contents: list[int], ctx: _Context, name: str | None) -> None:
    """物体 1–6：按编号从小到大排序，不足补 0，超过 6 个截掉（6.2 节）。"""
    contents = sorted(contents)
    if len(contents) > MAX_CONTENTS:
        ctx.warn(f"{name} 的内容有 {len(contents)} 项，超过 {MAX_CONTENTS} 项，多出的截掉")
        contents = contents[:MAX_CONTENTS]
    contents += [codes.EMPTY] * (MAX_CONTENTS - len(contents))
    row[17] = contents[0]
    row[19:24] = contents[1:]


def _sink_item(sink: dict, station: dict) -> dict:
    """用水槽状态合成水槽里的脏盘子（13.2 节）。返回和快照 item 同样格式的字典。"""
    clean_time = sink.get("cleanPlateTime") or 0.0
    return {
        "object": f"{sink.get('object')}（水槽里的脏盘子）",
        "pos": station["center"],
        "components": ["ServerDirtyPlateStack"],
        "stackSize": sink["plateCount"],
        "washProgress": (sink.get("cleaningTimer", 0.0) / clean_time) if clean_time > 0 else 0.0,
    }


def _chef_row(chef: dict, held_row: list[float], ctx: _Context) -> list[float]:
    """一位厨师的 38 维完整向量（7.1 节）。"""
    f = ctx.frame
    row = [0.0] * CHEF_DIM
    row[0], row[1] = f.pos(chef["pos"])
    facing = chef.get("facing") or [0.0, 0.0]
    row[2], row[3] = f.direction(facing[0], facing[1])
    vel = chef.get("velocity") or [0.0, 0.0, 0.0]
    row[4], row[5] = f.vec(vel[0], vel[2])
    row[6] = 1.0 if chef.get("operating") else 0.0
    row[7] = 1.0 if chef.get("aimingThrow") else 0.0
    # J 键“丢在地上”时 jTarget 为空，按没有目标处理（13.2 节）
    for base, key in ((8, "jTarget"), (11, "kTarget")):
        target = chef.get(key)
        if target:
            row[base], row[base + 1] = f.vec(target["rel"][0], target["rel"][1])
            row[base + 2] = 1.0
    row[14:] = held_row
    return row


def _station_row(station: dict, code: int, flags: list[float], item_row: list[float], ctx: _Context) -> list[float]:
    """一个工作台的 39 维完整向量（9.1 节）。"""
    row = [0.0] * STATION_DIM
    row[0] = code
    row[1], row[2] = ctx.frame.pos(station["center"])
    if "width" not in station:
        ctx.warn(f"工作台 {station.get('object')} 没有占地信息，按 1 × 1 处理")
    row[3] = float(station.get("width", 1))
    row[4] = float(station.get("length", 1))
    row[5] = 1.0 if station.get("onFire") else 0.0
    row[6] = float(station.get("fireStrength") or 0.0)  # 不可燃的工作台没有这个字段
    row[7:STATION_OWN_DIM] = flags
    row[STATION_OWN_DIM:] = item_row
    return row


def _stack_of(snapshot: Snapshot) -> dict:
    """盘子堆成员的 entityId → 盘子堆的 entityId。成员不单独成行（_merge_stacks），指向成员就是指向堆。"""
    return {member: item.get("entityId")
            for item in snapshot.get("items") or []
            for member in item.get("stackItems") or []}


def _target_flags(chefs: list[dict], stations: list[dict], placed: dict[int, dict], held: dict[int, dict],
                  loose: list[dict], stack: dict, ctx: _Context) -> tuple[list[list[float]], list[list[float]]]:
    """J、K 目标标记（7.3 节）：第 k 位厨师的 J 目标在哪一行，那一行的第 k 位置 1；K 目标是第 MAX_CHEFS + k 位。

    目标按 entityId 找行：工作台 → 工作台行；放在工作台上的物品 → 那个工作台的行；散放物品 → 散放物品行；
    盘子堆的成员 → 堆所在的行。目标是厨师手上的东西（拿着灭火器时的 K 目标）不标。
    """
    station_flags = [[0.0] * TARGET_DIM for _ in stations]
    loose_flags = [[0.0] * TARGET_DIM for _ in loose]
    rows: dict = {}
    for i, s in enumerate(stations):
        rows[s["entityId"]] = station_flags[i]
    for sid, item in placed.items():
        # 水槽里合成的脏盘子没有 entityId，不能让 None 指到水槽
        if sid in rows and item.get("entityId") is not None:
            rows.setdefault(item["entityId"], rows[sid])
    for i, item in enumerate(loose):
        if item.get("entityId") is not None:
            rows[item["entityId"]] = loose_flags[i]
    in_hand = {item.get("entityId") for item in held.values()} - {None}

    for k, chef in enumerate(chefs):
        for key, offset in (("jTarget", 0), ("kTarget", MAX_CHEFS)):
            target = chef.get(key)
            if not target:
                continue
            eid = target.get("entityId")
            eid = stack.get(eid, eid)
            if eid in rows:
                rows[eid][offset + k] = 1.0
            elif eid not in in_hand:
                ctx.warn(f"厨师 {chef.get('player')} 的 {key} {target.get('object')}（id {eid}）不在任何一行里，不标记")
    return station_flags, loose_flags


def _order_row(order: dict, index: int, ctx: _Context) -> list[float]:
    """一单的 16 维完整向量（11.1 节）。"""
    row = [0.0] * ORDER_DIM
    needs = [ctx.code_or_unknown(codes.content_code(d), f"订单 {order.get('recipe')} 的需求 {d!r}")
             for d in order.get("contents") or []]
    needs = sorted(needs)[:MAX_CONTENTS]
    row[0:len(needs)] = needs
    row[6:9] = T(order.get("remaining", 0.0))
    row[9] = float(order.get("remainingRatio", 0.0))
    row[10] = float(order.get("baseScore", 0)) / 100.0
    row[11 + index] = 1.0
    return row


def _global_row(snapshot: Snapshot, ctx: _Context) -> list[float]:
    """全局信息的 7 维向量（12.1 节）。"""
    flow = snapshot.get("flow") or {}
    score = snapshot.get("score") or {}
    orders = snapshot.get("orders") or {}
    if not flow:
        ctx.warn("快照里没有 flow，回合剩余时间按无限时处理")
    remaining = flow.get("timeRemaining")
    remaining = UNLIMITED_TIME if remaining is None else remaining
    return (
        T(remaining)
        + [float(score.get("multiplier", 0))]
        + T(max(0.0, orders.get("timerUntilOrder", 0.0)))
    )


# ---------- 工具 ----------


def _merge_stacks(items: list[dict], ctx: _Context) -> list[dict]:
    """盘子堆的成员记在 ServerStack.m_stackItems 里（从下到上）。

    干净盘子堆的每张盘子都是吸附在堆上的可拿起物品：它们不单独成行，放在堆上的食物在最上面
    那张里，所以把那张的内容算到堆上（6.4 节）。脏盘子堆的成员不是可拿起的物品，不在物品列表里。
    """
    by_id = {item.get("entityId"): item for item in items}
    members: set = set()
    merged: list[dict] = []
    for item in items:
        stack_ids = item.get("stackItems")
        if not stack_ids:
            merged.append(item)
            continue
        members.update(stack_ids)
        if "ServerCleanPlateStack" not in (item.get("components") or []):
            # 脏盘子堆：成员不是可拿起的物品（不在物品列表里），也不会有内容
            merged.append(item)
            continue
        top = by_id.get(stack_ids[-1])
        if top is None:
            ctx.warn(f"盘子堆 {item.get('object')} 最上面那张（id {stack_ids[-1]}）不在物品列表里")
            merged.append(item)
        elif top.get("contents"):
            merged.append({**item, "contents": top["contents"]})
        else:
            merged.append(item)
    return [item for item in merged if item.get("entityId") not in members]



def _sorted_stations(snapshot: Snapshot, ctx: _Context) -> list[dict]:
    """工作台按网格、最小 z、最小 x 排序（9.2 节）。"""
    stations = list((snapshot.get("stations") or {}).get("list") or [])

    def key(s: dict) -> tuple:
        cell_min = s.get("cellMin") or [math.inf, math.inf]
        return (s.get("grid", math.inf), cell_min[1], cell_min[0])

    stations.sort(key=key)
    if len(stations) > MAX_STATIONS:
        ctx.warn(f"工作台有 {len(stations)} 个，超过上限 {MAX_STATIONS}，多出的丢弃")
        stations = stations[:MAX_STATIONS]
    return stations


def _pack(rows: list[list[float]], max_rows: int, dim: int, code_cols: tuple[int, ...]):
    """补位到固定行数，拆成编码字段、数值字段两个数组，并生成掩码。"""
    full = np.zeros((max_rows, dim), dtype=np.float64)
    for i, row in enumerate(rows):
        full[i] = row
    num_cols = [c for c in range(dim) if c not in code_cols]
    mask = np.zeros(max_rows, dtype=np.float32)
    mask[: len(rows)] = 1.0
    return (
        full[:, list(code_cols)].astype(np.int64),
        full[:, num_cols].astype(np.float32),
        mask,
    )
