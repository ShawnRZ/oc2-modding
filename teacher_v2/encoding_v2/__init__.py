"""Entity observation following rl_obs_encoding.zh-CN.md, revision 06cbe982."""
import math
import numpy as np
from gymnasium import spaces

FOODS={(29396,()):2,(19296,()):3,(19296,("Pot",)):4,(23600,()):5,(23600,("chop",)):6,
       (21875,()):7,(21875,("chop",)):8,(37422,()):9,(37422,("chop",)):10,
       (15926,()):11,(15926,("chop",)):12,(15926,("chop","DeepFatFryer")):13,
       (28648,()):14,(28648,("chop",)):15,(28648,("chop","DeepFatFryer")):16}
CRATES={19296:11,23600:12,29396:13,21875:14,15926:15,28648:16,37422:17}
STATIONS={"counter":2,"chopping":3,"bin":6,"delivery":7,"plate_return":8,"sink":9,"drying_rack":10}
SHAPES={"global":(7,),"orders":(5,17),"chefs":(4,38),"stations":(48,31),"loose_items":(64,24)}
MASKS={"orders":"order_mask","chefs":"chef_mask","stations":"station_mask","loose_items":"item_mask"}
def feature_space(group, shape):
    low = np.full(shape, -np.inf, np.float32)
    high = np.full(shape, np.inf, np.float32)
    # Station type and the station-owner field inside each shared item.
    for column in {"stations": (0, 11), "chefs": (18,), "loose_items": (4,)}.get(group, ()):
        low[:, column] = 0
        high[:, column] = 17
    return spaces.Box(low, high, dtype=np.float32)

SPACE=spaces.Dict({**{k:feature_space(k,shape) for k,shape in SHAPES.items()},
                   **{m:spaces.MultiBinary(SHAPES[k][0]) for k,m in MASKS.items()}})

def T(t):
    if not math.isfinite(t):raise ValueError("missing or nonfinite time")
    return [min(max(t,0),a)/a for a in (10,100,1000)]

def encode(frame, *, diagnostic=False):
    s=frame["state"];layout=frame["layout"]
    if frame["schema_version"]!=12:raise ValueError("expected schema 12")
    out={k:np.zeros(v.shape,v.dtype) for k,v in SPACE.spaces.items()}
    audit={"snapshot_id":frame["snapshot_id"],"scene":frame["scene"],"unknown":[],"missing":[],"placement":{},"evidence":{}}
    def code(value,raw,where):
        if value==1:audit["unknown"].append([where,raw])
        audit["evidence"].setdefault(str(value),[where,raw])
        return value
    def food(f,where):
        return code(22 if f.get("burnt") else FOODS.get((f.get("uid"),tuple(f["steps"])),1),f,where)
    def foods(lst,where):
        ids=sorted(food(f,where) for f in lst)
        return (ids+[0]*6)[:6]
    g=layout["grids"][0];cs=g["cell_size"]
    center=np.array(s["grids"][0]["origin"])+(np.array(g["min"])+(np.array(g["size"])-1)/2)*cs
    def pos(p):return (np.asarray(p)-center)/cs
    r=s["round"]
    out["global"][:]=T(1000 if r["timer"]=="unlimited" else r["left"])+[s["score"]["multiplier"]]+T(r["next_order_seconds"])
    def row(group,j):
        out[MASKS[group]][j]=1
        return out[group][j]
    for j,o in enumerate(s["orders"]):
        x=row("orders",j);x[:6]=foods(o["needs"],f"order:{o['id']}");x[6:9]=T(o["left"])
        x[9:12]=[o["left"]/o["lifetime"],o["score"]/100,o["combo_target"]];x[12+j]=1
    items={i["id"]:i for i in s["items"]}
    stations={v["id"]:v for v in s["stations"]}
    positions={i:pos(v["pos"]) for i,v in items.items()}
    pending={}
    def assign(i,x,st=0,chef=None,wash=None):
        if i in pending:raise ValueError(f"duplicate ownership {i}")
        pending[i]=(x,st,chef,wash)
    layouts=sorted(layout["stations"],key=lambda t:(t.get("grid",0),min(z for x,z in t["cells"]),min(x for x,z in t["cells"])))
    grids={g["id"]:g for g in s["grids"]}
    for j,t in enumerate(layouts):
        ident=t["id"];v=stations[ident];kind=t["type"];k=STATIONS.get(kind,1)
        if kind=="crate":k=CRATES.get(t["spawns"]["uid"],1)
        if kind=="heater":k={"Hob":4,"DeepFatFryer":5}.get(t["heater"],1)
        code(k,t,f"station:{ident}")
        cells=np.array(t["cells"]);grid=t.get("grid",0)
        midpoint=(cells.max(0)+cells.min(0))/2
        point=pos(np.array(grids[grid]["origin"])+midpoint*layout["grids"][grid]["cell_size"])
        positions[ident]=point
        x=row("stations",j);x[:7]=[k,*point,*(np.ptp(cells,axis=0)+1),v.get("fire",False),v.get("fire_strength",0)]
        held=v.get("holds")
        if held is None:
            matches=[i for i,it in items.items() if it["loc"]=="station" and it.get("grid",0)==grid and it["cell"] in t["cells"] and not any(a.get("holds")==i for a in stations.values())]
            if len(matches)>1:raise ValueError("ambiguous station occupancy")
            if matches:held=matches[0]
        if held is not None:assign(held,x[7:],k,wash=v.get("wash"))
        elif kind=="sink" and v["dirty_plates"]:
            q=x[7:];q[:2]=point;q[4]=9;q[10]=v["dirty_plates"];q[17:19]=[18,v["wash"]]
    for j,c in enumerate(sorted(s["chefs"],key=lambda c:c["player"])):
        x=row("chefs",j);xy=pos(c["pos"]);x[:8]=[*xy,*c["dir"],*(np.array(c["vel"])/cs),c["interacting"],c["aiming"]]
        targets=c["target"]
        for start,target in [(8,targets.get("pickup",targets.get("place"))),(11,targets.get("interact"))]:
            if target is not None:x[start:start+3]=[* (positions[target]-xy),1]
        if c["held"] is not None:assign(c["held"],x[14:],chef=j)
    loose=0
    for i,it in items.items():
        if i not in pending:
            if it["loc"] not in ("floor","air"):raise ValueError(f"unresolved owner {i}")
            assign(i,row("loose_items",loose));loose+=1
        x,st,chef,wash=pending[i]
        x[:2]=pos(it["pos"]);x[4]=st
        if chef is not None:x[5+chef]=1
        if it["loc"]=="air":x[2:4]=np.array(it["vel"])[[0,2]]/cs
        kind=it["kind"];where=f"item:{i}"
        if kind=="cookware":
            x[9]=code({20068:20,17160:21}.get(it["type"]["uid"],1),it,where)
            hid=it["heater_station_id"];speed=1 if hid is None else stations[hid]["cooking_speed"]
            total=it["cook_time"];elapsed=it["cooking_elapsed"] if it["contents"] else 0
            if it["state"]!="Burnt":
                x[11:14]=T(0 if it["state"]=="Cooked" else (total-elapsed)/speed)
                x[14:17]=T((2*total-elapsed)/speed)
        elif kind=="plate":
            x[9]=code(17 if it["type"]["uid"]==17444 else 1,it,where);x[10]=1
        elif kind=="plate_stack":
            x[10]=it["size"]
            if it["dirty"]:x[17]=18;x[18]=wash if st==9 else 0
            else:
                x[9]=17
                if it.get("top_plate_read_status") in ("ok", "empty_stack") and isinstance(it.get("top_plate_contents"), list):
                    ids=foods(it["top_plate_contents"],where);x[17]=ids[0];x[19:]=ids[1:]
                else:
                    audit["missing"].append([where,"top plate contents"])
                    if not diagnostic:raise ValueError(f"{where}: missing top plate contents")
                    x[17]=np.nan;x[19:]=np.nan
        elif kind=="extinguisher":x[17]=19
        elif kind=="ingredient":x[17]=food(it["food"],where);x[18]=it.get("chop",0)
        else:x[17]=code(1,it,where)
        if kind in ("plate","cookware"):
            ids=foods(it["contents"],where);x[17]=ids[0];x[19:]=ids[1:]
        audit["placement"][i]=[it["loc"],int(st),chef,int(x[9]),int(x[17]) if np.isfinite(x[17]) else None]
    if set(pending)!=set(items):raise ValueError("item references do not match")
    if not audit["missing"] and (not SPACE.contains(out) or not all(np.isfinite(v).all() for v in out.values())):raise ValueError("invalid observation")
    return out,audit
