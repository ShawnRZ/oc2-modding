"""Native fire exercise against the real policy observation; writes an independent receipt log."""
import json, uuid
from pathlib import Path
from entity_env.gym_v2 import LocalEnv
from .reward import evaluate, boundary

def main():
    env=LocalEnv(retention="audit")
    execute=env.session.execute
    receipt={}
    def capture(*args,**kwargs):
        nonlocal receipt
        receipt=execute(*args,**kwargs)
        return receipt
    env.session.execute=capture
    out=Path(__file__).with_name("fire_"+uuid.uuid4().hex+".jsonl")
    print(out,flush=True)
    try:
        obs,info=env.reset(options=dict(level="1-2",mode="survival",action_contract="move9-jkl-v1",reward_mode="potential_shaping_v1"))
        current=evaluate(obs)
        def state():return receipt["state"]["state"]
        def chef():return state()["chefs"][1]
        def act(move=0,j=0,k=0):
            nonlocal current,info
            action=[[0]*4,[move,j,k,0],[0]*4,[0]*4]
            obs,r,t,c,n=env.step(action)
            after=evaluate(obs)
            oracle=boundary(current,after,n["score"]-info["score"],alpha=5,gamma=.99,terminated=t,truncated=c)
            if oracle!=n["pbrs"] or r!=oracle["training_reward"] or n["step_id"]!=info["step_id"]+1 or n["episode_id"]!=info["episode_id"] or n["snapshot_id"]==info["snapshot_id"]:raise ValueError("Boundary mismatch")
            current,info=after,n
            burnt=sum(it.get("state")=="Burnt" for it in state()["items"] if it["kind"]=="cookware")
            fire=sum(bool(st.get("fire")) for st in state()["stations"])
            if (burnt,fire)!=(after["burnt_count"],after["fire_count"]):raise ValueError("Native hazard count mismatch")
            print(json.dumps(dict(step=n["step_id"],sid=n["snapshot_id"],episode=n["episode_id"],action=action[1],burnt=burnt,fire=fire,b=after["burnt_potential"],f=after["fire_potential"],score=n["score"],reward=r)),file=log,flush=True)
            if t or c:raise ValueError("Unexpected boundary")
        def move(axis,target):
            for _ in range(40):
                pos=chef()["pos"][axis]
                if abs(pos-target)<.66:return
                act((3 if pos<target else 7) if axis==0 else (1 if pos<target else 5))
            raise ValueError(("blocked",axis,target,chef()))
        def touch(st,direction):
            act()
            for _ in range(10):
                field="pickup" if chef()["held"] is None else "place"
                if chef()["target"].get(field)==st:break
                sx=next(s["pos"][0] for s in state()["stations"] if s["id"]==st)
                dx=sx-chef()["pos"][0]
                act((3 if dx>0 else 7) if abs(dx)>.55 else direction);act()
            else: raise ValueError(("target",st,chef()))
            act(j=1);act()
        with out.open("x") as log:
            move(0,10.8);touch(30,1);move(0,13.2);move(1,2.4);touch(9,5)
            move(0,15.6);move(1,8.4);move(0,6);touch(18,1)
            move(0,15.6);move(1,2.4);move(0,13.2);act(5)
            for _ in range(180):
                if current["fire_count"] and current["burnt_count"]:break
                act()
            else:raise ValueError("Burnt and fire did not both occur")
            for _ in range(80):
                if current["fire_count"]==0 and current["burnt_count"]:break
                act(k=1)
            else:raise ValueError("Fire not extinguished")
            act();move(0,15.6);move(1,8.4);move(0,6);touch(18,1)
            if chef()["held"] is not None:raise ValueError("Extinguisher still held at return station")
            move(0,15.6);move(1,2.4);move(0,13.2);touch(9,5)
            if chef()["held"] is None:raise ValueError("Burnt pot not picked up")
            move(0,10.8);touch(34,5)
            if current["burnt_count"] or current["fire_count"]:raise ValueError("Hazard remains after disposal")
            print("PASS",info["step_id"],flush=True)
    finally:env.close()
if __name__=="__main__":main()
