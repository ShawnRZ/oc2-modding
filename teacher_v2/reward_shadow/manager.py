"""Episode-local shadow accounting. Inputs are ordered native receipts."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

WEIGHTS = Path(__file__).with_name("weights.json")
PROCESS = {"chop": "chop", "Pot": "cook", "DeepFatFryer": "fry"}


def food(node):
    if (type(node.get("uid")) is not int or node.get("burnt") or
            any(k in node for k in ("parts", "any", "mix"))):
        raise ValueError("Unsupported food definition: " + repr(node))
    steps = tuple(node["steps"])
    if any(s not in PROCESS for s in steps):
        raise ValueError("Unknown process: " + repr(steps))
    return node["uid"], steps


class Order:
    def __init__(self, row):
        if row.get("optional") or not row["needs"]:
            raise ValueError("Unsupported optional or empty recipe")
        self.recipe = Counter(map(food, row["needs"]))
        self.left = Counter()
        self.complete = True
        for (uid, steps), count in self.recipe.items():
            self.left["pickup", (uid, ())] += count
            for i, process in enumerate(steps):
                self.left[PROCESS[process], (uid, steps[:i+1])] += count
            self.left["partial_assembly", (uid, steps)] += count


class Manager:
    def __init__(self, episode, orders, weights=WEIGHTS):
        self.episode = episode
        self.weights = dict(weights) if isinstance(weights, dict) else json.loads(Path(weights).read_text())
        self.active = {}
        self.closed = set()
        self.held = set()
        self.delivered = set()
        self.plate_peak = Counter()
        self.finished = set()
        self.seq = self.step = 0
        self.requests = set()
        self.last = None
        for row in orders:
            self.add(row)

    def add(self, row):
        oid = row["id"]
        if oid in self.closed:
            raise ValueError("Reused closed order ID")
        order = Order(row)
        if oid in self.active and order.recipe != self.active[oid].recipe:
            raise ValueError("Order changed recipe")
        self.active.setdefault(oid, order)

    def apply(self, step, batch, menu):
        digest = sha256(json.dumps([step,batch,menu],sort_keys=True).encode()).digest()
        if self.last and digest == self.last[0]:
            return deepcopy(self.last[1])
        if (batch["episode"] != self.episode or batch["error"] or not batch["request"]
                or step != self.step+1 or batch["start"] != self.seq+1
                or batch["request"] in self.requests):
            raise ValueError("Invalid or stale step receipt")
        # Persist only after every event and the authoritative end menu agree.
        tmp = deepcopy(self)
        rows = {r["id"]:r for r in menu}
        audit = []
        for e in batch["events"]:
            if e["seq"] != tmp.seq+1:
                raise ValueError("Event gap or duplicate")
            tmp.seq = e["seq"]
            tmp.event(e, rows, audit)
        if tmp.seq != batch["end"] or rows.keys() - tmp.active.keys():
            raise ValueError("Incomplete order or event history")
        for oid in tmp.active.keys() - rows.keys():
            tmp.closed.add(oid)
            del tmp.active[oid]
        for row in menu:
            tmp.add(row)
        result = {"training_reward":round(sum(x["reward"] for x in audit),6),"audit":audit}
        tmp.requests.add(batch["request"])
        tmp.step, tmp.last = step, (digest,deepcopy(result),batch["request"])
        self.__dict__.update(tmp.__dict__)
        return result

    def event(self, e, rows, audit):
        p, kind = e["payload"], e["kind"]
        def record(stage,oid=None,reason=None):
            audit.append(dict(seq=e["seq"],stage=stage,order=oid,physical=p.get("physical"),
                              reason=reason,reward=0 if reason else self.weights[stage]))
        def spend(stage,key,candidates):
            for oid in candidates:
                order = self.active[oid]
                if order.left[stage,key] > 0:
                    order.left[stage,key] -= 1
                    record(stage,oid)
                    return
            record(stage,reason="budget_or_recipe")
            audit[-1]["quota_exhausted"]=any((stage,key) in self.active[oid].left for oid in candidates)
        if kind == "order_added":
            self.add(p["row"] if "row" in p else rows[p["order"]])
        elif kind == "delivery":
            oid = p["order"]
            if oid in self.delivered:
                record(kind,oid,"duplicate")
            else:
                self.delivered.add(oid)
                self.closed.add(oid)
                self.active.pop(oid,None)
                record(kind,oid)
        elif kind in ("expired","wrong_delivery"):
            record("timeout" if kind=="expired" else kind,p.get("order"),reason="no_reward")
            if kind=="expired" and p["order"] not in rows:
                self.active.pop(p["order"],None)
                self.closed.add(p["order"])
        elif kind == "pickup":
            key = food(p["food"])
            if p["physical"] in self.held:
                record(kind,reason="duplicate")
            else:
                self.held.add(p["physical"])
                spend(kind,key,self.active)
        elif kind in ("chop","cook","fry"):
            for node in p["foods"]:
                if node.get("burnt"):
                    record(kind,reason="burnt")
                    continue
                key = food(node)
                if not key[1] or PROCESS[key[1][-1]] != kind:
                    record(kind,reason="wrong_process")
                else:
                    spend(kind,key,self.active)
        elif kind=="plate":
            if any(n.get("burnt") for n in p["after"]):
                record("partial_assembly",reason="burnt")
                return
            before, after = (Counter(map(food,p[k])) for k in ("before","after"))
            if not before <= after or before == after:
                return
            plate = p["physical"]
            candidates = [oid for oid,o in self.active.items() if after <= o.recipe]
            for key in after-before:
                prior = max(before[key],self.plate_peak[plate,key])
                for _ in range(max(0,after[key]-prior)):
                    spend("partial_assembly",key,candidates)
                self.plate_peak[plate,key] = max(self.plate_peak[plate,key],after[key])
            signature = (plate,tuple(sorted(after.items())))
            if signature not in self.finished:
                for oid in candidates:
                    o = self.active[oid]
                    if after == o.recipe and o.complete:
                        self.finished.add(signature)
                        o.complete = False
                        record("complete_dish",oid)
                        break
        else:
            raise ValueError("Unknown native reward event: "+kind)