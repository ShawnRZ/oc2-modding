"""V2-only retention policy for the single-owner file bridge."""
import json
import time
import uuid
from pathlib import Path

class TrainingReceipts:
    def __init__(self, session):
        self.base=session
        self.transport=session.transport
        self.prefix=uuid.uuid4().int >> 64
        self.sequence=0
        self.highwater=0
        self.summary=self.transport.root/(self.transport.session+"-"+self.transport.owner+".episodes.jsonl")
        self.current=None

    def key(self):
        self.sequence+=1
        return uuid.UUID(int=(self.prefix<<64)|self.sequence).hex

    def execute(self,op,key,**fields):
        value=uuid.UUID(key).int
        if value>>64!=self.prefix or (value & ((1<<64)-1))!=self.highwater+1:
            raise ValueError("Stale or foreign training request")
        self.highwater+=1
        self.base.receipts.clear()
        return self.base.execute(op,key,**fields)

    def record(self,event,**fields):
        with self.summary.open("a",encoding="utf8") as f:
            f.write(json.dumps(dict(event=event,wall_time=time.time(),**fields),allow_nan=False)+"\n")

    def finish(self,reason):
        if self.current:
            self.record(reason,**self.current)
            self.current=None

    def accepted(self,op,info,reward,terminal,cut):
        if op=="restart":
            self.finish("replaced_by_reset")
            self.current=dict(episode_id=info["episode_id"],scene=info["scene"],steps=0,
                              score=info["score"],reward=0.,native_score_delta=0.,reward_mode=info.get("reward_mode","score_delta"),reward_hash=info.get("reward_hash"),game_seconds=0.)
        else:
            self.current.update(steps=info["step_id"],score=info["score"])
            self.current["reward"]+=info.get("training_reward",reward)
            self.current["native_score_delta"]+=reward
            self.current["game_seconds"]+=info["actual_game_seconds"]
        if terminal or cut:
            self.finish("terminated" if terminal else "truncated")
        sid=uuid.UUID(info["snapshot_id"]).hex
        path=self.transport.root/(self.transport.session+"-"+sid+".json")
        # Only this exact validated reply, never scan or remove another session's files.
        path.unlink()
        self.base.receipts.clear()

    def close(self):
        try:self.base.close()
        finally:self.finish("closed")