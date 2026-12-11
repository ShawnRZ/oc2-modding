"""Canonical logical columns and packed-observation views. NumPy only."""
import numpy as np

ITEM = ("x z vx vz station owner0 owner1 owner2 owner3 container plates "
        "to_cooked10 to_cooked100 to_cooked1000 to_burnt10 to_burnt100 to_burnt1000 "
        "obj1 progress obj2 obj3 obj4 obj5 obj6").split()
FLAGS = "j0 j1 j2 j3 k0 k1 k2 k3".split()
GLOBAL = "remaining10 remaining100 remaining1000 multiplier next10 next100 next1000".split()
ITEM_FIELDS = ["item_" + name for name in ITEM]
FIELDS = {
    "order": "obj1 obj2 obj3 obj4 obj5 obj6 remaining10 remaining100 remaining1000 ratio base_score rank0 rank1 rank2 rank3 rank4".split(),
    "chef": "x z facing_x facing_z vx vz operating aiming j_dx j_dz has_j k_dx k_dz has_k".split() + ITEM_FIELDS,
    "station": "type x z width length fire strength".split() + FLAGS + ITEM_FIELDS,
    "loose": FLAGS + ITEM_FIELDS,
}
ITEM_CODES = (4, 9, 17, 19, 20, 21, 22, 23)
ITEM_START = {"chef": 14, "station": 15, "loose": 8}
CODES = {"order": tuple(range(6))}
for kind, offset in ITEM_START.items():
    CODES[kind] = ((0,) if kind == "station" else ()) + tuple(offset + i for i in ITEM_CODES)
NUMS = {k: tuple(i for i in range(len(v)) if i not in CODES[k]) for k, v in FIELDS.items()}


def unpack(kind, codes, nums):
    if codes.shape[:-1] != nums.shape[:-1] or codes.shape[-1] != len(CODES[kind]) or nums.shape[-1] != len(NUMS[kind]):
        raise ValueError(f"Invalid packed shape for {kind}")
    row = np.empty((*nums.shape[:-1], len(FIELDS[kind])), dtype=np.float32)
    row[..., CODES[kind]], row[..., NUMS[kind]] = codes, nums
    return row


def pack(kind, row):
    if row.shape[-1] != len(FIELDS[kind]) or not np.isfinite(row).all():
        raise ValueError(f"Invalid logical row for {kind}")
    codes = row[..., CODES[kind]]
    if not np.equal(codes, np.trunc(codes)).all():
        raise ValueError(f"Fractional category in {kind}")
    return codes.astype(np.int64), row[..., NUMS[kind]].astype(np.float32)


def item_exists(item):
    """Container or at least one content ID, including unknown ID 1."""
    if item.shape[-1] != len(ITEM):
        raise ValueError("Expected a logical 24-column item")
    return (item[..., (9, 17, 19, 20, 21, 22, 23)] != 0).any(axis=-1)
