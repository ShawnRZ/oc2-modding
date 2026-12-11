from collections import Counter, defaultdict
from .recipes import TARGET

def inventory(obs,cfg):
    supply=defaultdict(list)
    plates=[]
    hazards=Counter()
    count=0
    def item(row, station=0, burning=False):
        nonlocal count
        contents=tuple(sorted(int(row[i]) for i in (17,19,20,21,22,23) if row[i]))
        hazards["burnt"]+=contents.count(22)
        container=int(row[9])
        count+=sum(obj in TARGET or obj in (1,22) for obj in contents)
        if container==17:
            if contents: plates.append(contents)
            return
        for obj in contents:
            if obj not in TARGET: continue
            target=TARGET[obj]
            if container in (20,21):
                pot=container==20
                if obj not in ((3,4) if pot else (12,13,15,16)): continue
                attached=station==(4 if pot else 5)
                if attached and (not burning or obj==target):
                    stage="pot_on" if pot else "basket_on"
                elif obj==target:
                    stage="rice_done_off" if pot else "fried_done_off"
                else: stage="pot_loaded" if pot else "basket_loaded"
                group="cooking" if pot else "frying"
                value=cfg[stage]
                if pot:
                    duration=cfg["rice_seconds"]
                    remaining=max(0.,min(duration,float(row[12])*100))
                    safe=max(0.,min(duration,float(row[15])*100))
                    if obj==3:
                        value=cfg["pot_on" if attached else "pot_loaded"]+(cfg["rice_ready"]-cfg["pot_on"])*(1-remaining/duration)
                    else:
                        value=cfg["rice_ready"]*safe/duration if attached else cfg["rice_done_off"]
            elif container: continue
            elif obj in (6,8,10,12,15):
                group,value="chopping",cfg["chopped"]
            elif obj in (5,7,9,11,14):
                progress=float(row[18])
                if not 0<=progress<=1: raise ValueError("Unobservable chopping progress")
                group="chopping" if station==3 or progress else "pickup"
                value=cfg["board" if station==3 else "pickup"]+cfg["chop_increment"]*progress
            else: group,value="pickup",cfg["pickup"]
            supply[target].append((value,group))
    for group,mask,offset in (("stations","station_mask",7),("chefs","chef_mask",14),
                              ("loose_items","item_mask",0)):
        for row,valid in zip(obs[group],obs[mask],strict=True):
            if not valid: continue
            if group=="stations":
                fire=bool(row[5])
                hazards["fire"]+=int(fire)
                item(row[offset:],int(row[0]),fire)
            else: item(row[offset:])
    return supply,plates,count,hazards
