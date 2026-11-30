"""Shared reward semantics for native receipts, RPC and checkpoints."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

class Contract:
    def __init__(self, mode, weights):
        self.mode=mode
        self.weights=weights
        self.config=dict(mode=mode,weights=weights,version=1)
        payload=json.dumps(self.config,sort_keys=True,separators=(",",":"),allow_nan=False)
        self.digest=hashlib.sha256(payload.encode()).hexdigest()

    @classmethod
    def load(cls, mode):
        if mode=="potential_shaping_v1":
            from potential_shaping_v1.reward import CFG
            if CFG["mode"]!=mode or CFG["alpha"]!=5 or CFG["gamma"]!=.99:
                raise ValueError("PBRS experiment configuration mismatch")
            return cls(mode,dict(CFG))
        if mode not in ("score_delta","stage_shaping_v1"):
            raise ValueError("Unknown reward mode")
        root=Path(__file__).parent
        spec=json.loads((root/(mode+".json")).read_text())
        if spec["mode"]!=mode:raise ValueError("Config mode mismatch")
        weights=json.loads((root/spec["weights_file"]).read_text()) if "weights_file" in spec else {}
        if mode=="stage_shaping_v1":
            keys="pickup chop cook fry partial_assembly complete_dish delivery timeout wrong_delivery".split()
            if set(weights)!=set(keys) or not all(type(v) in (int,float) and math.isfinite(v) for v in weights.values()):
                raise ValueError("Invalid stage weights")
            if weights["timeout"] or weights["wrong_delivery"]:raise ValueError("Unsupported penalties in v1")
        return cls(mode,weights)

    def metrics(self,batch,receipt):
        paid=Counter()
        counts=Counter()
        for a in receipt["audit"]:
            if a["reason"] is None:
                counts[a["stage"]]+=1
                paid[a["stage"]]+=a["reward"]
        return dict(stage_reward=dict(paid),stage_count=dict(counts),
                    wrong_deliveries=sum(e["kind"]=="wrong_delivery" for e in batch["events"]),
                    expired_orders=sum(e["kind"]=="expired" for e in batch["events"]),
                    budget_blocked=sum(a.get("quota_exhausted",False) for a in receipt["audit"]))