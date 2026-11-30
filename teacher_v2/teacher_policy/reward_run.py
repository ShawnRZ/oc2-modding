"""Remote state-only teacher driver. Preflight and inference never call optimizer.step."""
import argparse
import collections
import json
import os
import random
import threading
import time
from pathlib import Path
import numpy as np
import torch
from .model import Teacher,joint
from .ppo import advantages,update,save,restore
from entity_env.gym_v2 import RemoteEnv,SCHEMA

OPTIONS=dict(level="1-2",mode="survival")
class KeepAlive:
    def __init__(self,env):
        self.env=env;self.stop=threading.Event();self.error=None
    def __enter__(self):
        def run():
            try:
                while not self.stop.wait(4):self.env.ping()
            except Exception as e:self.error=e
        self.thread=threading.Thread(target=run,daemon=True);self.thread.start()
        return self
    def __exit__(self,*args):
        self.stop.set();self.thread.join()
        if self.error:raise self.error

def tensors(x,device):
    return {k:torch.as_tensor(v,device=device).unsqueeze(0) for k,v in x.items()}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("preflight","train","infer","evaluate"))
    p.add_argument("--embedding-type",choices=("id","compositional"),default="compositional")
    p.add_argument("--port",type=int,default=18766);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--out",required=True,type=Path);p.add_argument("--checkpoint",type=Path)
    p.add_argument("--preflight-report",type=Path)
    p.add_argument("--rollouts",type=int,default=1)
    p.add_argument("--reward-mode",choices=["stage_shaping_v1","score_delta","potential_shaping_v1"],required=True)
    p.add_argument("--fine-tune",type=Path)
    args=p.parse_args()
    from reward_shadow.contract import Contract
    contract=Contract.load(args.reward_mode)
    if args.checkpoint and args.fine_tune:raise ValueError("Choose resume or fine-tuning")
    if args.mode=="train":
        if args.rollouts!=1:raise ValueError("One rollout per worker")
        gate=json.loads(args.preflight_report.read_text())
        if not (gate["reward_hash"]==contract.digest and gate["passed"] and gate["schema"]==SCHEMA and gate["mode"]=="preflight" and gate["embedding_type"]==args.embedding_type):
            raise ValueError("Matching real preflight required")
    if args.mode in ("evaluate","infer") and not args.checkpoint:raise ValueError("Checkpoint required")
    args.out.mkdir(parents=True,exist_ok=False)
    config=dict(level="1-2",game_mode="survival",schema=SCHEMA,action="move9-jkl-v1",embedding_type=args.embedding_type,
                seed=args.seed,gamma=.99,gae_lambda=.95,clip_range=.2,n_steps=2048,batch_size=256,n_epochs=10,
                learning_rate=.0003,ent_coef=.01,vf_coef=.5,max_grad_norm=.5,adam_eps=1e-5,
                decision_seconds=.2,d_model=128,heads=4,layers=2,ff=256,dropout=0)
    if contract.mode=="potential_shaping_v1" and config["gamma"]!=contract.weights["gamma"]:
        raise ValueError("PPO gamma differs from shaping gamma")
    config.update(reward_config=contract.config,reward_hash=contract.digest)
    (args.out/"config.json").write_text(json.dumps(config,indent=2))
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    props=torch.cuda.get_device_properties(0)
    free,total=torch.cuda.mem_get_info()
    if free<10*1024**3:raise RuntimeError("Less than 10 GiB free; stopping before rollout")
    torch.cuda.set_per_process_memory_fraction(.20)
    device="cuda";model=Teacher(args.embedding_type).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=config["learning_rate"],eps=config["adam_eps"])
    start_step=updates=0
    from .reward_checkpoint import initialize
    start_step,updates=initialize(model,opt,config,resume=args.checkpoint,fine_tune=args.fine_tune)
    if args.fine_tune:
        (args.out/"source_checkpoint.txt").write_text(str(args.fine_tune.resolve()))
    env=RemoteEnv(port=args.port,combo=True)
    log=(args.out/"events.jsonl").open("x",buffering=1)
    def event(name,**kw):
        print(json.dumps(dict(event=name,time=time.time(),**kw),allow_nan=False),file=log)
    tb=None
    if args.mode=="train":
        from torch.utils.tensorboard import SummaryWriter
        tb=SummaryWriter(str(args.out/"tb"))
    report=dict(reward_hash=contract.digest,mode=args.mode,schema=SCHEMA,embedding_type=args.embedding_type,passed=False)
    try:
        def reset():
            o,i=env.reset(options=dict(OPTIONS,reward_mode=contract.mode,reward_hash=contract.digest))
            if i["reward_hash"]!=contract.digest:raise ValueError("Reset reward contract mismatch")
            if i["scene"]!="s_sushi_1_2" or i["score"]!=0 or not i["paused"] or i["step_id"]!=0:raise ValueError("Bad reset")
            event("reset",episode=i["episode_id"],snapshot=i["snapshot_id"])
            return o,i
        obs,info=reset()
        if args.mode=="preflight":
            with KeepAlive(env):time.sleep(17)
        records=[];episodes=[];seen={info["snapshot_id"]};points=0;hist=collections.Counter()
        totals=collections.Counter();windows=[];game_seconds=0.
        started=time.perf_counter()
        limit=2048 if args.mode=="train" else 2500 if args.mode in ("preflight","evaluate") else 8
        for n in range(1,limit+1):
            with torch.no_grad():
                x=tensors(obs,device);logits,v=model(x)
                action,lp,_=joint(logits,x["chef_mask"],deterministic=args.mode in ("infer","evaluate"))
                if not all(torch.isfinite(t).all() for t in (logits,v,lp)):raise FloatingPointError("Nonfinite policy")
            a=action[0].cpu().numpy()
            nx,r,t,c,i=env.step(a)
            if (i.get("exclude_from_training") or i.get("transition_valid") is False or i["episode_id"]!=info["episode_id"]
                or i["snapshot_id"] in seen or i["step_id"]!=info["step_id"]+1 or i["native_score_delta"]!=i["score"]-info["score"] or i["reward_hash"]!=contract.digest or r!=i["training_reward"]
                or i["deliveries"] is None or (not t and not i["paused"])):
                raise ValueError("Invalid transition; rollout discarded")
            if contract.mode=="stage_shaping_v1":
                if not np.isclose(sum(i["stage_reward"].values()),r):raise ValueError("Stage sum mismatch")
                for group in ("stage_reward","stage_count"):
                    for stage in contract.weights:totals[group+"/"+stage]+=i[group].get(stage,0)
                for key in ("wrong_deliveries","expired_orders","budget_blocked"):totals["game/"+key]+=i[key]
            elif contract.mode=="potential_shaping_v1":
                from potential_shaping_v1 import evaluate, boundary
                ref=boundary(evaluate(obs),evaluate(nx),i["native_score_delta"],alpha=contract.weights["alpha"],
                             gamma=config["gamma"],terminated=t,truncated=c)
                if ref.keys()!=i["pbrs"].keys() or any(not np.isclose(v,i["pbrs"][k],rtol=0,atol=1e-7) for k,v in ref.items()):
                    raise ValueError("Remote PBRS does not match policy observations")
                if not np.isclose(r,ref["training_reward"],rtol=0,atol=1e-7):raise ValueError("Remote reward mismatch")
                if tb:
                    for key,value in ref.items():tb.add_scalar("pbrs/"+key,value,start_step+n)
                    tb.add_scalar("env/potential_seconds",i["potential_seconds"],start_step+n)
            elif r!=i["native_score_delta"]:raise ValueError("Score reward mismatch")
            if i["requested_game_seconds"]!=.2 or not np.isfinite(i["actual_game_seconds"]) or i["actual_game_seconds"]<0:raise ValueError("Invalid game time window")
            if not t:windows.append(i["actual_game_seconds"])
            game_seconds+=i["actual_game_seconds"]
            seen.add(i["snapshot_id"]);hist[r]+=1;points+=r
            if n==1 or n%128==0:event("progress",steps=n,score=i["score"],deliveries=i["deliveries"],wall=time.perf_counter()-started)
            if args.mode=="train":
                nextvalue=0.
                if not t and (c or n==limit):
                    with torch.no_grad():nextvalue=float(model(tensors(nx,device))[1].item())
                records.append((obs,a,float(lp.item()),float(v.item()),r,t,c,nextvalue))
            if t or c:
                if contract.mode=="score_delta" and points!=i["score"]:raise ValueError("Score mismatch")
                episodes.append(dict(score=i["score"],reward=points,orders=i["deliveries"],steps=i["step_id"],terminated=t,truncated=c))
                event("episode",**episodes[-1]);points=0
                obs,info=reset();seen={info["snapshot_id"]}
                if args.mode in ("preflight","evaluate"):break
            else:obs,info=nx,i
        elapsed=time.perf_counter()-started
        if args.mode=="preflight" and not any(z["terminated"] for z in episodes):raise ValueError("No natural termination")
        report["nonterminal_window_percentiles"]=np.percentile(windows,[0,50,95,99,100]).tolist()
        report.update(actual_game_seconds=game_seconds,requested_game_seconds=n*.2,reward_metrics=dict(totals),steps=n,steps_s=n/elapsed,sampling_seconds=elapsed,episodes=episodes,reward_histogram=hist)
        if args.mode=="train":
            with KeepAlive(env):
                data={k:torch.as_tensor(np.stack([row[0][k] for row in records]),device=device) for k in obs}
                a,lp,v,r,t,c,nv=[torch.as_tensor(np.asarray(col),device=device) for col in list(zip(*records))[1:]]
                v=v.float();nv=nv.float()
                nv[:-1]=torch.where(t[:-1]|c[:-1],nv[:-1],v[1:])
                adv,ret=advantages(r.float(),v,nv,t,c)
                for name,values in (("advantage",adv),("return",ret)):
                    if not torch.isfinite(values).all():raise ValueError("Nonfinite "+name)
                    report[name+"_mean"]=values.mean().item()
                    report[name+"_std"]=values.std().item()
                    report[name+"_min"]=values.min().item()
                    report[name+"_max"]=values.max().item()
                before=[z.detach().clone() for z in model.parameters()]
                sync=time.perf_counter()
                metrics=update(model,opt,data,a,lp.float(),adv,ret)
                change=sum((x-y).square().sum().item() for x,y in zip(model.parameters(),before))**.5
                if not change>0:raise RuntimeError("No parameter change")
                ev=float(1-(ret-v).var()/ret.var()) if ret.var()>0 else None
                d=dict(zip(("policy_loss","value_loss","entropy","approx_kl","clip_fraction","grad_norm"),map(float,metrics)))
                report.update(d,parameter_l2_delta=change,explained_variance=ev,optimizer_steps=80,update_seconds=time.perf_counter()-sync)
                path=args.out/"teacher.pt";save(path,model,opt,config,start_step+n,updates+1)
                again=Teacher(args.embedding_type).to(device)
                restore(path,again,torch.optim.Adam(again.parameters()))
                with torch.no_grad():
                    x=tensors(obs,device);out=again(x)
                    torch.testing.assert_close(out[0],model(x)[0])
                    act=joint(out[0],x["chef_mask"])[0][0].cpu().numpy()
            _,post_reward,post_term,post_cut,post_info=env.step(act)
            if post_cut or info["episode_id"]!=post_info["episode_id"] or post_info["step_id"]!=info["step_id"]+1:
                raise RuntimeError("Checkpoint inference receipt mismatch")
            report["reloaded_inference"]=dict(action=act.tolist(),reward=post_reward,terminated=post_term,
                actual_game_seconds=post_info["actual_game_seconds"],snapshot_id=post_info["snapshot_id"])

            for k,v in report.items():
                if type(v) in (int,float):tb.add_scalar(k,v,start_step+n)
            for k,v in totals.items():tb.add_scalar(k,v,start_step+n)
            for j,ep in enumerate(episodes):
                for k in ("score","reward","orders"):tb.add_scalar("episode/"+k,ep[k],j)
        import resource
        report["linux_peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["run_artifact_bytes"]=sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file())
        report.update(peak_gpu_bytes=torch.cuda.max_memory_allocated(),gpu=props.name)
        env.close()
        report["passed"]=True
    except BaseException as exc:
        event("aborted",reason=repr(exc));raise
    finally:
        try:env.close()
        finally:
            if tb:tb.close()
            log.close()
            (args.out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
            print(json.dumps(report),flush=True)
if __name__=="__main__":main()