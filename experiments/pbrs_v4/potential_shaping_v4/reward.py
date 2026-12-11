import json
import math
from pathlib import Path
from .processing import inventory
from .matching import match
from .recipes import menu

CFG=json.loads(Path(__file__).with_name("config.json").read_text())

def evaluate(obs,cfg=CFG):
    supply,plates,count,hazards=inventory(obs,cfg)
    from .navigation import navigation
    orders=menu(obs)
    parts=match(orders,supply,plates,count,cfg)
    parts["navigation_potential"]=navigation(obs,orders,cfg)
    for kind in ("fire","burnt"):
        parts[kind+"_count"]=hazards[kind]
        parts[kind+"_potential"]=cfg[kind]*hazards[kind]
    parts["phi"]=math.fsum(v for k,v in parts.items() if k.endswith("_potential"))
    return parts

def boundary(current,following,native,*,alpha,gamma,terminated=False,truncated=False,valid=True):
    if not valid or terminated and truncated or following is None:
        raise ValueError("Invalid simulation boundary")
    if gamma!=CFG["gamma"] or not all(map(math.isfinite,(native,alpha))) or alpha<0:
        raise ValueError("Invalid PBRS configuration")
    first=current["phi"]
    end=0. if terminated else following["phi"]
    delta=alpha*(gamma*end-first)
    effective={k:(0 if terminated else v) for k,v in following.items()}
    log=dict(effective,native_score_delta=native,phi_current=first,phi_next=end,
             potential_shaping_reward=delta,training_reward=native+delta)
    for kind in ("fire","burnt"):
        key=kind+"_potential"
        log[kind+"_shaping_reward"]=alpha*(gamma*(0 if terminated else following[key])-current[key])
    return log

class Episode:
    def reset(self,episode,snapshot,obs):
        self.episode,self.snapshot,self.step,self.state=episode,snapshot,0,evaluate(obs)
        self.closed=False
    def advance(self,episode,step,before,after,obs,native,**kwargs):
        if self.closed or (episode,step,before)!=(self.episode,self.step+1,self.snapshot) or not after or after==before:
            raise ValueError("Stale or mixed transition")
        following=evaluate(obs)
        log=boundary(self.state,following,native,**kwargs)
        self.step,self.snapshot,self.state=step,after,following
        self.closed=bool(kwargs.get("terminated") or kwargs.get("truncated"))
        return log
