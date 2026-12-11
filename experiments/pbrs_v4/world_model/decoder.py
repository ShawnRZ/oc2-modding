"""Structured prediction heads and discrete, encoder-compatible assembly."""
import torch
from torch import nn
from torch.nn import functional as F

from .entity_encoder import SLOTS, logical_rows, mlp
from .fields import CODES, NUMS


class Heads(nn.Module):
    def __init__(self, **sizes):
        super().__init__()
        self.backbone = mlp(128)
        self.heads = nn.ModuleDict({name: nn.Linear(128, size) for name, size in sizes.items()})

    def forward(self, tokens):
        hidden = self.backbone(tokens)
        return {name: head(hidden) for name, head in self.heads.items()}


class StructuredDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.entity = nn.ModuleDict({
            "global": Heads(numeric=2, multiplier=5),
            "order": Heads(numeric=3, foods=138, exists=1),
            "chef": Heads(numeric=10, binary=4, item_projection=128),
            "station": Heads(numeric=1, binary=9, item_projection=128),
            "loose": Heads(binary=8, item_projection=128),
        })
        self.item = Heads(numeric=8, container=23, foods=138, exists=1)

    def forward(self, features):
        result = {}
        for kind, slots in SLOTS.items():
            heads = self.entity[kind](features[:, slots])
            if "item_projection" in heads:
                item = self.item(heads.pop("item_projection"))
                item["foods"] = item["foods"].unflatten(-1, (6, 23))
                heads["item"] = item
            if kind == "order":
                heads["foods"] = heads["foods"].unflatten(-1, (6, 23))
            result[kind] = heads
        return result


def time_code(seconds):
    scales = seconds.new_tensor((10., 100., 1000.))
    return (seconds.unsqueeze(-1) / scales).clamp(0, 1)


def sorted_foods(ids):
    sorted_ids = ids.masked_fill(ids == 0, 23).sort(dim=-1).values
    return sorted_ids.masked_fill(sorted_ids == 23, 0)


def assemble_item(heads, kind, station_type=None):
    num = heads["numeric"]
    exists = heads["exists"][..., 0] > 0
    row = num.new_zeros((*num.shape[:-1], 24))
    row[..., :4] = num[..., :4]
    if kind == "chef":
        row[..., 5:9] = torch.eye(4, device=num.device, dtype=num.dtype)
    elif kind == "station":
        row[..., 4] = station_type
    allowed = torch.tensor([0, 1, 17, 20, 21], device=num.device)
    container = allowed[heads["container"].index_select(-1, allowed).argmax(-1)]
    ids = sorted_foods(heads["foods"].argmax(-1))
    # A present non-container is represented by exactly one object.
    best_single = heads["foods"][..., 0, 1:].argmax(-1) + 1
    single = torch.zeros_like(ids)
    single[..., 0] = best_single
    ids = torch.where((container == 0).unsqueeze(-1), single, ids)
    row[..., 9] = container
    plate = (container == 17) | ((container == 0) & (ids[..., 0] == 18))
    row[..., 10] = torch.where(plate, num[..., 4].round().clamp_min(1), 0)
    cooker = (container == 20) | (container == 21)
    row[..., 11:14] = time_code(num[..., 5]) * cooker.unsqueeze(-1)
    row[..., 14:17] = time_code(num[..., 6]) * cooker.unsqueeze(-1)
    row[..., 17] = ids[..., 0]
    row[..., 18] = num[..., 7].clamp(0, 1) * (container == 0)
    row[..., 19:24] = ids[..., 1:]
    return row * exists.unsqueeze(-1), exists


def compact(row, mask):
    # Stable compaction restores the reader's prefix masks after slot prediction.
    index = (~mask).long().argsort(dim=1, stable=True)
    return row.gather(1, index[..., None].expand_as(row)), mask.gather(1, index)


@torch.no_grad()
def assemble(pred, current):
    g = pred["global"]
    output = {"global_nums": torch.cat((time_code(g["numeric"][:, 0, 0]),
                                        g["multiplier"][:, 0].argmax(-1, keepdim=True),
                                        time_code(g["numeric"][:, 0, 1])), -1)}
    order = pred["order"]
    num = order["numeric"]
    order_row = torch.cat((sorted_foods(order["foods"].argmax(-1)), time_code(num[..., 0]),
                           num[..., 1:2].clamp(0, 1), num[..., 2:3].clamp_min(0)), -1)
    order_row, order_mask = compact(order_row, order["exists"][..., 0] > 0)
    ranks = torch.eye(5, device=num.device, dtype=num.dtype).expand(num.size(0), -1, -1)
    order_row = torch.cat((order_row, ranks), -1)

    chef = pred["chef"]
    num = chef["numeric"]
    flags = (chef["binary"] > 0).to(num.dtype)
    held, _ = assemble_item(chef["item"], "chef")
    chef_row = torch.cat((logical_rows(current, "chef")[..., :2] + num[..., :2],
                          F.normalize(num[..., 2:4], dim=-1), num[..., 4:6], flags[..., :2],
                          num[..., 6:8] * flags[..., 2:3], flags[..., 2:3],
                          num[..., 8:10] * flags[..., 3:4], flags[..., 3:4], held), -1)

    st = pred["station"]
    static = logical_rows(current, "station")[..., :5]
    attached, _ = assemble_item(st["item"], "station", static[..., 0])
    fire = st["binary"][..., :1] > 0
    active_chefs = current["chef_mask"].repeat(1, 2).unsqueeze(1)
    station_row = torch.cat((static, fire, st["numeric"].clamp_min(0) * fire,
                             (st["binary"][..., 1:] > 0) * active_chefs, attached), -1)
    loose = pred["loose"]
    items, mask = assemble_item(loose["item"], "loose")
    loose_row, loose_mask = compact(torch.cat(((loose["binary"] > 0) * active_chefs, items), -1), mask)
    for kind, row, valid in (("order", order_row, order_mask), ("chef", chef_row, current["chef_mask"]),
                             ("station", station_row, current["station_mask"]), ("loose", loose_row, loose_mask)):
        row = row * valid.unsqueeze(-1)
        output[kind + "_codes"] = row[..., CODES[kind]].long()
        output[kind + "_nums"] = row[..., NUMS[kind]].float()
        output[kind + "_mask"] = valid.float()
    return output
