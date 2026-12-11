"""Six-frame boundary observations. No latent event is inferred from a key press."""
from collections import Counter
from math import dist,hypot
from ..targeted_pilot.evidence import RAW,COOKED,ref,xy,held,sector,classify

FISH='SushiFish'
CUT='ChoppedSushiFish'
SEA='Seaweed'
RECIPE=Counter([COOKED,FISH,SEA])

def owner(i):
    return i.get('heldBy'),ref(i.get('onStation'))

def scan(s,n,act,prev):
    events=[]
    def emit(name,obj=None,c=None,detail=None):
        events.append((name,obj,c,detail))
    si={ref(i):i for i in s['items']};ni={ref(i):i for i in n['items']}
    ss={ref(i):i for i in s['stations']['list']};ns={ref(i):i for i in n['stations']['list']}
    for c,(a,b) in enumerate(zip(s['chefs'],n['chefs'])):
        h,v=held(s,c),held(n,c);j=ref(a['jTarget']);k=ref(a['kTarget'])
        delta=dist(xy(a['pos']),xy(b['pos']))
        if delta>.04:emit('move',None,c)
        if sector(*a['facing'])!=sector(*b['facing']):emit('turn',None,c)
        if act[c][3] and not prev[c][3]:emit('dash_command',None,c)
        if act[c][0] and delta<.04:emit('motion_blocked_candidate',None,c)
        if not h and v:
            emit('acquired',ref(v),c,v['object'])
            if ref(v) not in si and ss.get(j,{}).get('dispenses')==v['object'] and act[c][1]:
                emit('crate_'+v['object'],j,c)
            if ref(v) in si and not si[ref(v)].get('attached'):emit('floor_pickup',ref(v),c)
        if h and ref(h) in ni and owner(ni[ref(h)])!=(c,None):
            moved=ni[ref(h)]
            if moved.get('onStation'):emit('place_station',ref(moved['onStation']),c,h['object'])
            if not moved['attached']:emit('hand_to_loose',ref(h),c)
            if moved.get('heldBy')==1-c:emit('hand_to_hand',ref(h),c)
        if h and j in ss and ss[j]['kind']=='Bin' and act[c][1]:
            if (ref(h) not in ni and not v) or (h.get('contents') and ref(v)==ref(h) and v.get('contents')==[]):
                emit('bin_disposal',j,c,h['object'])
        if not a['aimingThrow'] and b['aimingThrow']:emit('aim_start',None,c)
        if a['aimingThrow'] and not b['aimingThrow']:emit('aim_exit',None,c)
        if a['operating']!=b['operating']:emit('operation_start' if b['operating'] else 'operation_stop',None,c)
        if a['jTarget'] and j==ref(s['chefs'][1-c]['jTarget']) and act[c][1] and act[1-c][1] and c==0:
            emit('same_target_attempt',j)
        for pid,p in si.items():
            if act[c][1] and p.get('cooking') and p.get('onStation'):
                for t in ('insert','plate'):
                    if classify(s,n,c,pid,t,act)=='positive':emit('rice_'+t,pid,c)
    for sid,st in ss.items():
        nxt=ns[sid];p=si.get(ref(st.get('item')),{});q=ni.get(ref(nxt.get('item')), {})
        if st['kind']=='ChoppingBoard':
            if p.get('object')!='SushiFish' and q.get('object')=='SushiFish':emit('board_raw_fish',sid)
            if p.get('object')==FISH and q.get('object')==CUT and ref(p)!=ref(q):
                emit('board_fish_replaced_chopped',sid)
            if p and ref(p)==ref(q) and 'chopProgress' in p and q['chopProgress']>p['chopProgress']:
                emit('chop_progress',sid,None,[p['chopProgress'],q['chopProgress']])
            if p.get('object')==CUT and ref(p) in ni and ni[ref(p)].get('heldBy') is not None:emit('take_cut_fish',sid,ni[ref(p)]['heldBy'])
        if st.get('onFire')!=nxt.get('onFire'):emit('fire_on' if nxt['onFire'] else 'fire_off',sid)
    for iid in si.keys()&ni.keys():
        a,b=si[iid],ni[iid]
        if a.get('cooking'):
            ca,cb=a['cooking'],b['cooking']
            if a.get('onStation') and b.get('heldBy') is not None:emit('take_pot',iid,b['heldBy'],ca['state'])
            if a.get('heldBy') is not None and b.get('onStation'):emit('place_pot',iid,a['heldBy'],cb['state'])
            if b['contents'] and cb['progress']>ca['progress']:
                if ca['progress']==0:emit('heat_start',iid)
                elif ca['state']=='Progressing' and cb['state']=='Progressing':emit('heat_progress',iid)
            if ca['state']=='Progressing' and cb['state'] in ('Completed','OverDoing'):emit('rice_cooked',iid)
            if ca['state']!=cb['state']:emit('cooking_state',iid,None,[ca['state'],cb['state']])
        if a.get('isPlate') and a['contents']!=b['contents']:
            old,new=Counter(a['contents']),Counter(b['contents']);added=new-old
            if not old-new and sum(added.values())==1:
                food=next(iter(added));emit('plate_add_'+food,iid,None,[a['contents'],b['contents']])
                if not new-RECIPE:emit('assembly_prefix',iid,None,[a['contents'],food])
                if new==RECIPE:emit('dish_complete',iid)
        if 'stackSize' in a and a['stackSize']!=b['stackSize']:emit('stack_change',iid,None,[a['stackSize'],b['stackSize']])
    orders=lambda snap:{o['id'] for o in snap['orders']['active']}
    for oid in orders(n)-orders(s):emit('order_added',oid)
    for oid in orders(s)-orders(n):emit('order_removed',oid)
    for key,name in [('deliveries','delivery'),('expireDeductions','timeout_deduction'),('multiplier','multiplier_change')]:
        x,y=s['score'][key],n['score'][key]
        if x!=y:emit(name,None,None,[x,y])
    if s['flow']['inRound'] and not n['flow']['inRound']:emit('natural_end')
    return events
