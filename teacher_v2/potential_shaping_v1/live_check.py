import json,random,uuid
from pathlib import Path
from entity_env.gym_v2 import LocalEnv
from .reward import Episode

def main():
    env=LocalEnv(retention="training")
    ledger=Episode()
    path=Path(__file__).with_name("live_"+uuid.uuid4().hex+".jsonl")
    print(path,flush=True)
    rng=random.Random(42)
    try:
        obs,info=env.reset(options={"level":"1-2","mode":"survival","action_contract":"move9-jkl-v1","reward_mode":"potential_shaping_v1"})
        ep=info["episode_id"]
        ledger.reset(ep,info["snapshot_id"],obs)
        with path.open("x") as out:
            for step in range(1,1501):
                action=[[rng.randrange(9),rng.randrange(2),rng.randrange(2),rng.randrange(2)] for _ in range(2)]+[[0]*4,[0]*4]
                obs,paid,term,cut,info=env.step(action)
                native=info["native_score_delta"]
                log=ledger.advance(info["episode_id"],info["step_id"],ledger.snapshot,info["snapshot_id"],obs,native,
                                   terminated=term,truncated=cut,gamma=.99,alpha=5)
                if paid!=log["training_reward"]:raise ValueError("Gym reward differs from oracle")
                print(json.dumps(dict(log,step=step,terminated=term,truncated=cut,snapshot=ledger.snapshot)),file=out,flush=True)
                if term or cut:
                    print(step,term,cut,flush=True)
                    return
            raise RuntimeError("No episode end")
    finally: env.close()
if __name__=="__main__": main()
