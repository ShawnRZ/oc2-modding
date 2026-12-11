from collections import Counter

def match(orders,supply,plates,count,cfg):
    """DP key preserves remaining ingredient capacities as well as occupied plates."""
    demands=list(map(Counter,orders))
    total=sum(demands,Counter())
    states={(0,()):(0.,0.)}
    for plate,copies in sorted(Counter(plates).items()):
        needs=Counter(plate)
        eligible=[i for i,d in enumerate(demands) if needs<=d]
        base=sum(cfg["seaweed_plated" if x==2 else "rice_plated" if x==4 else "fried_plated" if x in (13,16) else "plated"] for x in plate)
        for _ in range(min(copies,len(eligible))):
            nxt=states.copy()
            for (mask,used),(assembly,bonus) in states.items():
                for i in eligible:
                    if mask & (1<<i): continue
                    key=mask|(1<<i),tuple(sorted(used+plate))
                    candidate=assembly+base,bonus+(cfg["complete"] if needs==demands[i] else cfg["pair"] if len(plate)==2 else 0)
                    if key not in nxt or sum(candidate)>sum(nxt[key]): nxt[key]=candidate
            states=nxt
    best=-1.
    ranked={t:sorted(v,reverse=True) for t,v in supply.items()}
    for (mask,used),(assembly,bonus) in states.items():
        comp=dict.fromkeys(("pickup","chopping","cooking","frying"),0.)
        comp.update(partial_assembly=assembly,complete_assembly=bonus)
        remaining=total-Counter(used)
        credited=Counter()
        for target,n in remaining.items():
            for value,group in ranked.get(target,())[:n]:
                comp[group]+=value
                credited[target]+=1
        score=sum(comp.values())
        if score>best:
            best=score
            matched={i for i in range(len(orders)) if mask & (1<<i)}
            # Spread loose matches to untouched orders first; occupied plate orders
            # already count. Individual credited units remain interchangeable.
            for i,demand in enumerate(demands):
                if i not in matched:
                    key=next((k for k in demand if credited[k]),None)
                    if key is not None:
                        matched.add(i)
                        credited[key]-=1
            matched_units=len(used)+sum(min(n,len(ranked.get(t,()))) for t,n in remaining.items())
            result={k+"_potential":v for k,v in comp.items()}
            result.update(matched_order_count=len(matched),unmatched_resource_count=count-matched_units)
    return result
