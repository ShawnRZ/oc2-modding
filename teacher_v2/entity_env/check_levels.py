"""Local Survival acceptance: same-session in-round and settlement transitions."""
import json
from .gym_v2 import LocalEnv

def main():
    env=LocalEnv()
    previous=None
    try:
        for level,complete in [("1-2",False),("1-3",False),("1-2",True),("1-3",True),("2-1",True),("2-1",False)]:
            obs,info=env.reset(options={"level":level,"mode":"survival"})
            identity=(info["episode_id"],info["flow_id"])
            if previous and any(a==b for a,b in zip(identity,previous)):
                raise RuntimeError("Episode or flow reused")
            previous=identity
            assert info["step_id"]==0 and info["paused"] and info["score"]==0
            print(json.dumps(dict(event="reset",level=level,**info)),flush=True)
            total=0
            seen={info["snapshot_id"]}
            for n in range(1,10001):
                obs,reward,term,cut,info=env.step([4,3] if n==1 else [0,0])
                total+=reward
                assert env.observation_space.contains(obs) and info["step_id"]==n
                assert info["episode_id"]==identity[0] and info["flow_id"]==identity[1]
                assert info["snapshot_id"] not in seen and not cut and total==info["score"]
                seen.add(info["snapshot_id"])
                assert term or (info["paused"] and info["actual_game_seconds"]>=.19999)
                if term or not complete:
                    if complete:
                        assert info["termination_reason"]=="round_timer_expired"
                    print(json.dumps(dict(event="boundary",terminated=term,total=total,**info)),flush=True)
                    break
            else:
                raise RuntimeError("Natural termination deadline")
        print("PASS",flush=True)
    finally:
        env.close()
if __name__=="__main__":
    main()
