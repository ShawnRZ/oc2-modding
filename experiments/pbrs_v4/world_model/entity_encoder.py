"""Entity tokens from batched native packed observations."""
import torch
from torch import nn

from .fields import CODES, FIELDS, ITEM_CODES, ITEM_START, NUMS

SLOTS = {"global": slice(0, 1), "order": slice(1, 6), "chef": slice(6, 10),
         "station": slice(10, 58), "loose": slice(58, 122)}
OBJECTS = (17, 19, 20, 21, 22, 23)
ITEM_NUMS = tuple(i for i in range(24) if i not in ITEM_CODES)


def mlp(width):
    return nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 128))


def logical_rows(obs, kind):
    nums = obs[kind + "_nums"]
    row = nums.new_empty((*nums.shape[:-1], len(FIELDS[kind])))
    row[..., CODES[kind]] = obs[kind + "_codes"].to(nums.dtype)
    row[..., NUMS[kind]] = nums
    return row


class EntityEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.objects = nn.Embedding(23, 16, padding_idx=0)
        self.stations = nn.Embedding(19, 16, padding_idx=0)
        self.item_fusion = mlp(144)
        widths = dict(global_=7, order=106, chef=142, station=158, loose=136)
        self.fusion = nn.ModuleDict({k.rstrip("_"): mlp(v) for k,v in widths.items()})
        self.entity_type = nn.Embedding(5, 128)
        self.chef_id = nn.Embedding(4, 128)

    def encode_item(self, item):
        content_ids = item[..., OBJECTS].long()
        container = item[..., 9].long()
        features = torch.cat((self.stations(item[..., 4].long()), self.objects(container),
                              self.objects(content_ids).flatten(-2), item[..., ITEM_NUMS]), -1)
        exists = (container != 0) | content_ids.ne(0).any(-1)
        return self.item_fusion(features) * exists.unsqueeze(-1)

    def forward(self, obs):
        g = obs["global_nums"].unsqueeze(1)
        tokens = [self.fusion["global"](g) + self.entity_type.weight[0]]
        masks = [torch.ones_like(g[..., 0], dtype=torch.bool)]
        for type_id, kind in enumerate(("order", "chef", "station", "loose"), 1):
            valid = obs[kind + "_mask"].bool()
            row = logical_rows(obs, kind).masked_fill(~valid.unsqueeze(-1), 0)
            if kind == "order":
                features = torch.cat((self.objects(row[..., :6].long()).flatten(-2), row[..., 6:]), -1)
            else:
                start = ITEM_START[kind]
                own = row[..., :start]
                if kind == "station":
                    own = torch.cat((self.stations(own[..., 0].long()), own[..., 1:]), -1)
                features = torch.cat((own, self.encode_item(row[..., start:])), -1)
            token = self.fusion[kind](features) + self.entity_type.weight[type_id]
            if kind == "chef":
                token = token + self.chef_id.weight
            tokens.append(token * valid.unsqueeze(-1))
            masks.append(valid)
        return torch.cat(tokens, 1), torch.cat(masks, 1)
