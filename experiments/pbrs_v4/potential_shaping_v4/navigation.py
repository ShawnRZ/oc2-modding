"""Navigation for the recorded static Story 1-2 kitchen, in encoder cell units."""
from collections import Counter, deque
from functools import lru_cache
from math import hypot, exp, floor, ceil

from .recipes import TARGET

SLOTS = (17,19,20,21,22,23)
CRATES = {11:3, 12:5, 13:2}
CARDINAL = ((0,1),(0,-1),(1,0),(-1,0))


def foods(row):
    return tuple(int(row[i]) for i in SLOTS if row[i])


def active(obs, group, mask):
    return [row for row, enabled in zip(obs[group], obs[mask], strict=True) if enabled]


@lru_cache(maxsize=128)
def approaches(x,z,width,height):
    # Interior of the two counter rows in the recorded static layout.
    ground = {(i,j) for i in range(-7,6) for j in range(-3,3)}
    ground -= {(-2,0),(-1,0),(0,0)}
    cells = {(int(x+dx-(width-1)/2),int(z+dz-(height-1)/2))
             for dx in range(width) for dz in range(height)}
    adjacent = {(i+a,j+b) for i,j in cells for a,b in CARDINAL} & ground
    distance = dict.fromkeys(adjacent,0)
    queue = deque(adjacent)
    while queue:
        i,j = queue.popleft()
        for a,b in CARDINAL:
            nxt = i+a,j+b
            if nxt in ground and nxt not in distance:
                distance[nxt] = distance[i,j]+1
                queue.append(nxt)
    return distance


def proximity(chef, station, *, distance_only=False):
    x,z,w,h = station[1:5]
    grid = approaches(float(x),float(z),int(w),int(h))
    cx,cz,fx,fz = map(float,chef[:4])
    if (round(cx),round(cz)) not in grid:
        return None if distance_only else 0.
    # Interpolate through neighboring walkable cell centers. Do not cut diagonally
    # through a blocked corner.
    dx,dz = x-cx,z-cz
    norm = hypot(dx,dz)*hypot(fx,fz)
    facing = max(0.,(dx*fx+dz*fz)/norm) if norm else 0.
    def cost(i,j):
        return abs(cx-i)+abs(cz-j)+grid[i,j]
    d = min(cost(i,j) for i in (floor(cx),ceil(cx)) for j in (floor(cz),ceil(cz))
            if (i,j) in grid and (i==round(cx) or j==round(cz)))
    if distance_only: return d
    kernel = exp(-d/3)
    return kernel*(1-.08*kernel*(1-facing))


def assembly_value(first, second, orders, weights):
    combined = Counter(first) + Counter(second)
    if not second or not any(combined <= Counter(order) for order in orders):
        return 0.
    def bonus(contents):
        if any(Counter(contents)==Counter(order) for order in orders):
            return weights['complete_bonus']
        return weights['pair_bonus'] if len(contents)==2 else 0.
    gain = bonus(first+second)-bonus(first)-bonus(second)
    return weights['assembly_floor']+weights['assembly_scale']*max(0.,gain)

def can_start(orders, rows):
    demand=Counter(x for order in orders for x in order)
    ready=set()
    for row in rows:
        content=foods(row)
        if row[9]==17 and any(Counter(content)<=Counter(o) for o in orders):
            demand.subtract(content)
        elif (row[9]==0 and content in ((4,),(6,))) or (row[9]==20 and content==(4,)):
            ready.add(content[0])
    return any(demand[x]>0 for x in ready)

def targets(chef, stations, orders, missing, weights, opening):
    held = chef[14:]
    items = foods(held)
    container = int(held[9])
    empty = not items and not container
    def allowed(contents):
        return any(Counter(contents)<=Counter(order) for order in orders)
    for idx,s in enumerate(stations):
        kind = int(s[0])
        other = s[7:]
        stuff = foods(other)
        vessel = int(other[9])
        stage = None
        if s[5]:
            continue
        if container==17 and kind==7 and tuple(sorted(items)) in orders:
            yield idx,weights['deliver']*proximity(chef,s)
            continue
        if empty and vessel==17 and tuple(sorted(stuff)) in orders:
            yield idx,weights['pickup_complete']*proximity(chef,s)
            continue
        if not opening and ((vessel==17 and not stuff) or (container==17 and not items)):
            continue
        score=0.
        if container==17 and ((not vessel and stuff in ((6,),(2,))) or (vessel==20 and stuff==(4,)) or (vessel==17 and items and stuff)):
            score=assembly_value(items,stuff,orders,weights)
        elif vessel==17 and ((not container and items in ((2,),(6,),(4,))) or (container==20 and items==(4,))):
            score=assembly_value(stuff,items,orders,weights)
        if score:
            yield idx,score*proximity(chef,s)
            continue
        if empty and vessel==17 and allowed(stuff+(4,)) and any(not t[5] and int(t[16])==20 and foods(t[7:])==(4,) for t in stations):
            yield idx,(.055+.015*len(stuff))*proximity(chef,s)
        elif empty and kind in CRATES and missing[TARGET[CRATES[kind]]]>0:
            stage="crate"
        elif kind==3 and allowed((6,)):
            if items==(5,) and not container and not (stuff or vessel): stage="board"
            elif empty and stuff==(5,): stage="chop"
        elif vessel==20 and not stuff and items==(3,) and not container and allowed((4,)):
            stage="load"
        elif kind==4 and not (stuff or vessel) and container==20 and items==(3,) and allowed((4,)):
            stage="heat"
        elif vessel==20 and stuff==(4,):
            if container==17 and allowed(items+(4,)): stage="direct"
            elif empty and allowed((4,)): stage="lift"
        elif vessel==17 and items in ((2,),(6,),(4,)) and allowed(stuff+items):
            if container==0 or (container==20 and items==(4,)): stage="plate"
        elif kind==7 and container==17 and tuple(sorted(items)) in orders:
            stage="deliver"
        if stage:
            yield idx,(weights[stage]+(.02*len(items) if stage=="direct" else 0))*proximity(chef,s)


def navigation(obs, orders, cfg, *, assignments=False):
    stations = active(obs,"stations","station_mask")
    chefs = active(obs,"chefs","chef_mask")
    if len(chefs)!=2: raise ValueError("Expected two local chefs")
    signature={(int(s[0]),float(s[1]),float(s[2])) for s in stations}
    if not {(11,-2.,0.),(12,-1.,0.),(13,0.,0.),(7,2.5,3.)} <= signature:
        raise ValueError("Navigation geometry supports only recorded Story 1-2")
    missing = Counter(x for order in orders for x in order)
    rows = [s[7:] for s in stations]+[c[14:] for c in chefs]+active(obs,"loose_items","item_mask")
    for row in rows:
        content=foods(row)
        if row[9]==17 and not any(Counter(content)<=Counter(order) for order in orders):
            continue
        for obj in content:
            if obj in TARGET: missing[TARGET[obj]]-=1
    opening=can_start(orders,[s[7:] for s in stations if not s[5]]+[c[14:] for c in chefs]+active(obs,"loose_items","item_mask"))
    a,b = [[(None,0.)]+list(targets(c,stations,orders,missing,cfg["navigation"],opening)) for c in chefs]
    pairs=((x+y,i,j) for i,x in a for j,y in b if i is None or i!=j)
    value,i,j=max(pairs,key=lambda p:p[0])
    return (i,j) if assignments else value

