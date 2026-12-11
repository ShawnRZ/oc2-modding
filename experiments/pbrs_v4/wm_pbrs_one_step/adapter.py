"""Story 1-2 six-frame one-step diagnostic. All scoring uses unmodified PBRS V2."""
import numpy as np
from math import fsum
from world_model.fields import unpack
from potential_shaping_v4.reward import CFG
KINDS={'order':('orders','order_mask',5),'chef':('chefs','chef_mask',4),'station':('stations','station_mask',48),'loose':('loose_items','item_mask',64)}
def legacy_inputs(obs):
    out={}
    for kind,(key,m,n) in KINDS.items():
        row=unpack(kind,obs[kind+'_codes'],obs[kind+'_nums'])
        mask=np.asarray(obs[kind+'_mask'])
        if mask.shape!=(n,) or len(row)!=n or not np.isin(mask,[0,1]).all() or not np.isfinite(row).all() or np.any(row[mask==0]):raise ValueError('invalid '+kind)
        if kind=='station':row=np.concatenate((row[:,:7],row[:,15:]),axis=1)
        if kind=='loose':row=row[:,8:]
        # PBRS reads only the six demand codes. No combo field is fabricated.
        if kind=='order':row=row[:,:6]
        out[key]=row;out[m]=mask
    return out
def progress(current,following,*,boundary):
    if boundary not in ('unknown','continuing','rollout','truncated','terminated'):raise ValueError(boundary)
    cur=np.asarray(current,dtype='d');nxt=np.asarray(following,dtype='d')
    if cur.shape!=(2,) or nxt.shape!=(2,) or not np.isfinite([cur,nxt]).all():raise ValueError('invalid potential')
    effective=np.zeros_like(nxt) if boundary=='terminated' else nxt
    delta=effective-cur;f=CFG['gamma']*effective-cur
    return dict(task_current=float(cur[0]),nav_current=float(cur[1]),task_next=float(effective[0]),nav_next=float(effective[1]),delta_task=float(delta[0]),delta_nav=float(delta[1]),f_task=float(f[0]),f_nav=float(f[1]),shaping=float(CFG['alpha']*f.sum()),boundary=boundary,conditional_on_continuation=boundary=='unknown')
