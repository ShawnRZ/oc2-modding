from collections import Counter
def plate_events(before,after,step,episode):
    recipe=Counter(['Seaweed','SushiFish','Pot[Cooked](SushiRice)'])
    def plates(s):
        return {i['entityId']:i for i in s['items'] if i.get('isPlate')}
    def availability(s, missing):
        available=Counter()
        for i in s['items']:
            if i.get('isPlate'):
                contents=Counter(i.get('contents',[]))
                if contents and contents<=missing:available.update(contents)
                continue
            if i.get('cooking',{}).get('state') in ('Completed','OverDoing') and 'SushiRice' in i.get('contents',[]):available['Pot[Cooked](SushiRice)']+=1
            if i['object']=='ChoppedSushiFish':available['SushiFish']+=1
            if i['object']=='Seaweed':available['Seaweed']+=1
        return {k:available[k]>=v for k,v in missing.items()}
    a,b=plates(before),plates(after)
    records=[]
    for key in sorted(a.keys()|b.keys()):
        old,new=a.get(key,{}),b.get(key,{})
        left,right=old.get('contents'),new.get('contents')
        pickup=right is not None and Counter(right)==recipe and old.get('heldBy') is None and new.get('heldBy') is not None
        if left==right and not pickup:continue
        records.append(dict(episode=episode,step=step,frame=after['frame'],plate_id=key,before=left,after=right,complete_pickup=pickup,missing_ready_before=availability(before,recipe-Counter(left or [])),missing_ready_after=availability(after,recipe-Counter(right or []))))
    delta=after['score']['deliveries']-before['score']['deliveries']
    if delta:records.append(dict(episode=episode,step=step,frame=after['frame'],native_deliveries=delta,plate_id=None))
    return records
