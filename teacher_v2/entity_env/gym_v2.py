"""Synchronous entity observations, compatibility joint actions and native score deltas."""
import base64
import os
import uuid
from pathlib import Path

import numpy as np
import gymnasium as gym
from encoding_v2 import SPACE, encode
from .transport import RemoteGymEnv

SCHEMA = "oc2.entity.v2.cucumber17"
ACTIONS = gym.spaces.MultiDiscrete([8, 8])

def pack(obs):
    if not SPACE.contains(obs):
        raise ValueError("Invalid observation")
    return {k: dict(shape=list(a.shape), dtype=a.dtype.name,
                    data=base64.b64encode(a.tobytes()).decode("ascii")) for k,a in obs.items()}

class RemoteEnv(RemoteGymEnv):
    def __init__(self, port=18765, *, combo=False):
        super().__init__(port=port, mode="state", schema=SCHEMA)
        self.observation_space = SPACE
        self.combo=combo
        if combo:self.action_space=gym.spaces.MultiDiscrete([[9,2,2,2]]*4)

    def reset(self,*,seed=None,options=None):
        opts=dict(options or {})
        if self.combo:opts["action_contract"]="move9-jkl-v1"
        return super().reset(seed=seed,options=opts)

    def _observation(self, msg):
        if self.combo and msg["info"].get("action_contract")!="move9-jkl-v1":
            raise ValueError("Server did not confirm combo action contract")
        fields = msg["observation"]
        if set(fields) != set(SPACE.spaces) or msg["info"]["schema"] != SCHEMA:
            raise ValueError("Incorrect entity schema")
        obs = {}
        for k, space in SPACE.spaces.items():
            field = fields[k]
            if field["shape"] != list(space.shape) or field["dtype"] != space.dtype.name:
                raise ValueError("Incorrect tensor " + k)
            obs[k] = np.frombuffer(base64.b64decode(field["data"], validate=True),
                                   dtype=space.dtype).reshape(space.shape).copy()
        if not SPACE.contains(obs) or not all(np.isfinite(a).all() for a in obs.values()):
            raise ValueError("Invalid entity observation")
        return obs

class LocalEnv(gym.Env):
    mode = "state"
    observation_space = SPACE
    action_space = ACTIONS

    def __init__(self, session=None, *, retention=None):
        retention=retention or os.environ.get("OC2_V2_RETENTION","audit")
        if retention not in ("training","audit"):raise ValueError("Unknown retention mode")
        if session is None:
            from .session import EpisodeSession
            from .file_session import RestartSession
            class TargetTransport(RestartSession):
                target = None
                def request(self, op, timeout, **fields):
                    if getattr(self,"combo",False) and op in ("step","restart"):fields["action_contract"]="move9-jkl-v1"
                    if self.target and op=="restart":
                        fields.update(target_level=self.target,mode="survival")
                    return super().request(op,timeout,**fields)
            session = EpisodeSession(TargetTransport(Path(os.environ["LOCALAPPDATA"])/"OC2EntityV2"),native=True)
        self.training=None
        if retention=="training":
            from .retention import TrainingReceipts
            self.training=TrainingReceipts(session)
            session=self.training
        self.session = session
        self.active = False
        self.flow = self.episode = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        opts=options or {}
        contract=opts.get("action_contract","joint-fixed-200ms-v1")
        if contract not in ("move9-jkl-v1","joint-fixed-200ms-v1"):raise ValueError("Unknown action contract")
        self.combo=contract=="move9-jkl-v1"
        self.action_space=gym.spaces.MultiDiscrete([[9,2,2,2]]*4) if self.combo else ACTIONS
        if hasattr(self.session,"transport"):self.session.transport.combo=self.combo
        from reward_shadow.contract import Contract
        self.reward_contract=Contract.load(opts.get("reward_mode","score_delta"))
        if opts.get("reward_hash", self.reward_contract.digest)!=self.reward_contract.digest:
            raise ValueError("Reward contract mismatch")
        self.target=opts.get("level")
        if self.target is not None:
            if self.target not in ("1-2","1-3","2-1") or opts.get("mode")!="survival":
                raise ValueError("Expected a supported level and survival mode")
        elif "mode" in opts:
            raise ValueError("Specify level with mode")
        if hasattr(self.session,"transport"):
            self.session.transport.target=self.target
        self.limit = (options or {}).get("max_episode_steps")
        if self.limit is not None and (type(self.limit) != int or self.limit < 1):
            raise ValueError("Invalid episode limit")
        return self._boundary("restart", [0,0])

    def step(self, action):
        a = np.asarray(action)
        if not self.active or a.dtype.kind not in "iu" or not self.action_space.contains(a):
            raise ValueError("Active episode and two integer actions required")
        return self._boundary("step", a.tolist())

    def _boundary(self, op, action):
        try:
            key=self.training.key() if self.training else uuid.uuid4().hex
            result = self.session.execute(op, key, action=action)
            frame = result["state"]
            if self.combo and result.get("action_contract")!="move9-jkl-v1":raise ValueError("Native action contract mismatch")
            sid, ep = result["snapshot_id"], result["episode_id"]
            terminal = result["terminated"]
            if (sid != frame["snapshot_id"] or ep != frame["round_instance_id"] or
                terminal != frame["terminated"] or frame["flow_id"] != result["flow_id"]):
                raise ValueError("Mixed simulation boundaries")
            flow = (frame["game_instance_id"],frame["flow_id"])
            if self.target and (frame["scene"],frame["level_id"])!={"1-2":("s_sushi_1_2",2),"1-3":("s_sushi_1_3",3),"2-1":("s_rapids_2_1",7)}[self.target]:
                raise ValueError("Wrong target identity")
            score = frame["state"]["score"]["total"]
            obs, audit = encode(frame)
            if op == "restart":
                if score != 0 or terminal or not result["paused"] or self.episode == ep or self.flow == flow:
                    raise ValueError("Invalid new episode")
                self.episode,self.flow,self.seen,self.index = ep,flow,set(),0
            else:
                if self.episode != ep or self.flow != flow or sid in self.seen or score-self.score != result["reward"]:
                    raise ValueError("Duplicate, foreign or unaccounted step")
                if terminal and result["final_score"] != score:
                    raise ValueError("Terminal score mismatch")
                self.index += 1
            self.seen.add(sid)
            self.score = score
            cut = not terminal and self.limit is not None and self.index >= self.limit
            self.active = not (terminal or cut)
            info = dict(episode_id=ep,step_id=self.index,snapshot_id=sid,schema=SCHEMA,
                        flow_id=frame["flow_id"],scene=frame["scene"],score=score,
                        actual_game_seconds=result["actual_game_seconds"],paused=result["paused"],
                        requested_game_seconds=result["requested_game_seconds"],
                        termination_reason="external_step_limit" if cut else result["termination_reason"],
                        unknown=audit["unknown"],action_contract=result.get("action_contract"),deliveries=frame["state"]["score"].get("deliveries"),native_inputs=result.get("native_inputs"))
            contract=self.reward_contract
            info.update(reward_mode=contract.mode,reward_hash=contract.digest,native_score_delta=result["reward"])
            training_reward=result["reward"]
            if contract.mode=="stage_shaping_v1":
                menu=frame["state"]["orders"]
                if op=="restart":
                    from reward_shadow.manager import Manager
                    self.ledger=Manager(ep,menu,weights=contract.weights)
                else:
                    batch=result["shadow_events"]
                    if batch["request"]!=sid:raise ValueError("Mixed reward boundary")
                    receipt=self.ledger.apply(self.index,batch,menu)
                    training_reward=receipt["training_reward"]
                    info.update(contract.metrics(batch,receipt))
            if contract.mode=="potential_shaping_v1":
                from time import perf_counter
                from potential_shaping_v1 import Episode
                started=perf_counter()
                if op=="restart":
                    self.pbrs=Episode()
                    self.pbrs.reset(ep,sid,obs)
                    info["initial_phi"]=self.pbrs.state["phi"]
                else:
                    values=self.pbrs.advance(ep,self.index,self.pbrs.snapshot,sid,obs,result["reward"],
                        terminated=terminal,truncated=cut,alpha=contract.weights["alpha"],gamma=contract.weights["gamma"])
                    training_reward=values["training_reward"]
                    info["pbrs"]=values
                info["potential_seconds"]=perf_counter()-started
            info["training_reward"]=training_reward
            if self.training:
                self.training.accepted(op,info,result["reward"],terminal,cut)
            if op == "restart":
                return obs,info
            return obs,float(training_reward),terminal,cut,info
        except BaseException as exc:
            try:
                if self.training:
                    self.training.record("error",op=op,episode_id=self.episode,error=repr(exc),
                                         snapshot_id=locals().get("sid"),action=action)
            finally:self.close()
            raise

    def close(self):
        self.active = False
        self.session.close()