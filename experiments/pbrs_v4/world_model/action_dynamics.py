"""Current-state-only attention masks and dual-chef action conditioning."""
import torch
from torch import nn
from torch.nn import functional as F

from .entity_encoder import SLOTS, mlp


def transformer():
    layer = nn.TransformerEncoderLayer(128, 4, 256, dropout=0., activation="gelu",
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)


class StateTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = transformer()

    def forward(self, tokens, valid):
        features = self.encoder(tokens, src_key_padding_mask=~valid)
        return features.masked_fill(~valid.unsqueeze(-1), 0)


class ActionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(15, 64), nn.GELU(), nn.Linear(64, 128))

    def forward(self, action, prev_action):
        if action.shape != prev_action.shape or action.ndim != 3 or action.shape[1:] != (2, 4):
            raise ValueError("Expected two [B, 2, 4] action tensors")
        if action.dtype != torch.long or prev_action.dtype != torch.long:
            raise ValueError("Expected int64 actions")
        buttons = torch.cat((action[..., 1:], prev_action[..., 1:]), -1)
        if not ((buttons == 0) | (buttons == 1)).all():
            raise ValueError("JKL must be binary")
        direction = F.one_hot(action[..., 0], num_classes=9)
        return self.net(torch.cat((direction, buttons), -1).to(self.net[0].weight.dtype))


class StateActionFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(256)

    def forward(self, state, action, valid):
        chefs = state[:, 6:8]
        delta = self.net(torch.cat((chefs, action), -1))
        return torch.cat((state[:, :6], chefs + delta, state[:, 8:]), 1) * valid.unsqueeze(-1)


class DynamicsTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = transformer()
        self.empty = nn.ModuleDict({"order": nn.Embedding(5, 128), "loose": nn.Embedding(64, 128)})

    def forward(self, fused, valid):
        parts = []
        for kind, slots in SLOTS.items():
            part = fused[:, slots]
            if kind in self.empty:
                part = torch.where(valid[:, slots, None], part, self.empty[kind].weight)
            parts.append(part)
        predicted = self.encoder(torch.cat(parts, 1), src_key_padding_mask=~valid)
        # Only Order/Loose can be born. Other padding has no prediction target.
        keep = valid.clone()
        for kind in self.empty:
            keep[:, SLOTS[kind]] = True
        return predicted.masked_fill(~keep.unsqueeze(-1), 0)
