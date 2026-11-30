"""Run complete 2048-step updates with reward-bound experiment identity."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from reward_shadow.contract import Contract

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--reward-mode",choices=["score_delta","stage_shaping_v1","potential_shaping_v1"],required=True)
    parser.add_argument("--preflight-report",type=Path,required=True)
    parser.add_argument("--port",type=int,default=18767)
    parser.add_argument("--total-timesteps",type=int,default=2048)
    source=parser.add_mutually_exclusive_group()
    source.add_argument("--resume",action="store_true")
    source.add_argument("--fine-tune",type=Path)
    parser.add_argument("--embedding-type",choices=["id","compositional"],default="compositional")
    args=parser.parse_args()
    if args.total_timesteps<=0:parser.error("Need a positive cumulative target")
    root=args.out.resolve()
    root.mkdir(parents=True,exist_ok=args.resume)
    contract=Contract.load(args.reward_mode)
    gate=json.loads(args.preflight_report.read_text())
    if not gate["passed"] or gate["reward_hash"]!=contract.digest:raise ValueError("Incorrect real preflight")
    lock=(root/".lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    index=root/"state.json"
    identity=dict(config=contract.config,hash=contract.digest,embedding_type=args.embedding_type)
    def commit(state):
        temp=index.with_suffix(".tmp")
        temp.write_text(json.dumps(state,indent=2))
        os.replace(temp,index)
    if args.resume:
        state=json.loads(index.read_text())
        if state["identity"]!=identity:raise ValueError("Reward contract changed; start fine-tuning in a new directory")
    else:
        state=dict(identity=identity,steps=0,checkpoint=None,
                   source=str(args.fine_tune.resolve()) if args.fine_tune else None)
        commit(state)
    while state["steps"]<args.total_timesteps:
        out=root/("update_%d_%d"%(state["steps"]//2048+1,time.time_ns()))
        cmd=[sys.executable,"-B","-m","teacher_policy.reward_run","train","--out",str(out),
             "--embedding-type",args.embedding_type,"--reward-mode",args.reward_mode,"--preflight-report",str(args.preflight_report.resolve()),
             "--port",str(args.port)]
        if state["checkpoint"]:cmd+=["--checkpoint",state["checkpoint"]]
        elif state["source"]:cmd+=["--fine-tune",state["source"]]
        subprocess.run(cmd,check=True)
        report=json.loads((out/"report.json").read_text())
        if not report["passed"] or report["reward_hash"]!=contract.digest:
            raise RuntimeError("Incomplete update")
        if report["steps"]!=2048 or report["optimizer_steps"]!=80 or not report.get("reloaded_inference"):
            raise RuntimeError("Checkpoint verification incomplete")
        state.update(steps=state["steps"]+report["steps"],checkpoint=str(out/"teacher.pt"))
        commit(state)
        checkpoint=Path(state["checkpoint"])
        pending=root/".latest.pending"
        pending.unlink(missing_ok=True)
        os.link(checkpoint,pending)
        os.replace(pending,root/"latest.pt")
        if state["steps"]%10240==0:
            history=root/"checkpoints"
            history.mkdir(exist_ok=True)
            os.link(checkpoint,history/("step_%06d.pt"%state["steps"]))
        if state["steps"]%20480==0:
            for game in range(1,6):
                subprocess.run([sys.executable,"-B","-m","teacher_policy.reward_run","evaluate",
                    "--out",str(root/("eval_%06d_%d"%(state["steps"],game))),
                    "--embedding-type",args.embedding_type,"--reward-mode",args.reward_mode,"--checkpoint",str(checkpoint),
                    "--port",str(args.port)],check=True)

if __name__=="__main__":main()
