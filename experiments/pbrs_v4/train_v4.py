import argparse, hashlib, json, os, pickle, random, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
from teacher_policy.model import joint
from teacher_policy.ppo import advantages, save, restore
from world_model.model import WorldModel
from policy import Policy

ROOT=Path(__file__).resolve().parent
def fingerprint(m):
    h=hashlib.sha256()
    for v in m.state_dict().values(): h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def tensor(o):
    return {k:torch.as_tensor(v,device='cuda')[None] for k,v in o.items()}
def log(path,row):
    with path.open('a') as f: f.write(json.dumps(row,allow_nan=False)+'\n')

def update(p,opt,cache):
    xs,acts,lps,values,nexts,rewards,terms,truncs,z=zip(*cache)
    obs={k:torch.cat([x[k] for x in xs]) for k in xs[0]}
    acts=torch.cat(acts);old=torch.cat(lps);z=torch.tensor(z,device='cuda',dtype=torch.float32)
    adv,ret=advantages(torch.tensor(rewards,device='cuda',dtype=torch.float32),torch.cat(values),torch.cat(nexts),torch.tensor(terms,device='cuda'),torch.tensor(truncs,device='cuda'))
    metrics=[]
    for _ in range(10):
        for idx in torch.randperm(len(adv)).split(256):
            b={k:v[idx] for k,v in obs.items()}
            logits,v,q=p(b,z[idx]);_,lp,ent=joint(logits,b['chef_mask'],acts[idx])
            lr=lp-old[idx];ratio=lr.exp();a=adv[idx];a=(a-a.mean())/(a.std(unbiased=False)+1e-8)
            policy=-torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a).mean()
            vf=(v-ret[idx]).square().mean();aux=(q-ret[idx]).square().mean()
            loss=policy+.5*vf+.1*aux-.01*ent.mean()
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(p.parameters(),.5,error_if_nonfinite=True);opt.step()
            metrics.append([float(t.detach()) for t in (policy,vf,aux,ent.mean(),(ratio-1-lr).mean(),((ratio-1).abs()>.2).float().mean())])
    assert len(metrics)==10*((len(cache)+255)//256)
    return dict(zip(('actor','critic','aux','entropy','kl','clip_fraction'),np.mean(metrics,0)))

def run(args):
    d=args.output
    if not args.check_only:
        d.mkdir(exist_ok=args.resume,parents=True)
    torch.set_num_threads(2);torch.manual_seed(42);random.seed(42);np.random.seed(42)
    ck=args.wm_checkpoint;sha=hashlib.sha256(ck.read_bytes()).hexdigest()
    assert sha=='c89ccab55c253e3763e1e0528778b77dc6c798ed1168aa1fc0f19d18419f58ad'
    w=WorldModel();data=torch.load(ck,map_location='cpu',weights_only=False);assert data['epoch']==17 and data['scales']
    w.load_state_dict(data['model']);del data
    w.eval().requires_grad_(False);w.cuda();p=Policy(w).cuda();opt=p.optimizer();frozen=fingerprint(w)
    assert not {v.data_ptr() for v in w.parameters()} & {v.data_ptr() for v in p.parameters()}
    cfg=dict(source_sha=sha,aux_coef=.1,seed=42,reward='V4',anchor_step=234180);start=0
    if args.resume or args.from_round20:
        source=d/'latest.pt' if args.resume else ROOT/'round_20.pt'
        last=restore(source,p,opt);assert last['config']==cfg;start=last['updates']
        if args.from_round20:
            assert start==20 and last['step']==286220 and opt.state
        if args.check_only:
            print('Verified checkpoint:',source,'round',start,'step',last['step']);return
        if last['step']>=args.target_steps: raise ValueError('target already reached')
    if not (args.resume or args.from_round20):
        initial=torch.load(args.v3_checkpoint,map_location='cpu',weights_only=False)
        assert (initial['updates'],initial['step'])==(10,234180)
        p.load_state_dict(initial['model'],strict=True)
        assert not opt.state
    worker=subprocess.Popen([args.game_python,'-u',str(ROOT/'game_worker.py'),str(args.port),str(d.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    def ask(cmd,arg=None):
        pickle.dump((cmd,arg),worker.stdin,protocol=4);worker.stdin.flush();return pickle.load(worker.stdout)
    try:
        s=ask('reset');begin=s['time']
        step=last["step"] if args.resume or args.from_round20 else 234180
        rnd=start
        while step<args.target_steps:
            rnd+=1
            episode_count=0
            committed=step
            simulated=0.
            from collections import Counter
            counts=Counter();cache=[];stats=[];tt=time.perf_counter();ms=0
            modules=[p.state,p.actor,p.critic,p.q];before=list(map(fingerprint,modules))
            while episode_count<2:
                x=tensor(s['obs'])
                with torch.no_grad():
                    logits,v=p(x);a,lp,_=joint(logits,x['chef_mask']);cmd=a[:,:2]
                    tick=time.perf_counter();out=w.predict(x,action=cmd,prev_action=torch.tensor(s['prev'],device='cuda')[None])
                    ms+=time.perf_counter()-tick
                    n=ask('step',(cmd[0].cpu().numpy(),{k:t[0].cpu().numpy() for k,t in out.items()}))
                    _,nv=p(tensor(n['obs']))
                for event,detail in n['events']:
                    counts[event]+=1
                    if event=='take_pot' and detail in ('Completed','OverDoing'):counts['safe_lift']+=1
                    if event=='cooking_state' and detail[1]=='Ruined':counts['burnt']+=1
                    if event=='assembly_prefix' and len(detail[0])==1:counts['two_food_plate']+=1
                pr=n['forecast'];real=n['real'];z=[pr['delta_task'],pr['delta_nav']]
                cache.append((x,a,lp,v,nv,n['reward'],n['term'],n['trunc'],z))
                stats.append([n['native'],5*real['f_task'],5*real['f_nav'],*z,abs(z[0]-real['delta_task']),abs(z[1]-real['delta_nav'])])
                step+=1
                simulated+=n["time"]-s["time"]
                if n['deliveries']>s['deliveries'] and not (d/'first_delivery.pt').exists():
                    save(d/'first_delivery.pt',p,opt,cfg,committed,rnd-1);log(d/'deliveries.jsonl',dict(first_step=step,new_steps=step-234180))
                s=n
                if s['term'] or s['trunc']:
                    log(d/'episodes.jsonl',dict(step=step,score=s['score'],deliveries=s['deliveries'],per_minute=60*s['deliveries']/(s['time']-begin),terminated=s['term'],truncated=s['trunc']))
                    episode_count+=int(s['term'])
                    if episode_count<2:
                        s=ask('reset');begin=s['time']
                if step==committed+1 or step%128==0:print('sample',step,flush=True)
            if episode_count<2:
                print("budget reached; incomplete pair excluded",step,flush=True);break
            speed=simulated/(time.perf_counter()-tt)
            row=update(p,opt,cache);assert fingerprint(w)==frozen and all(fingerprint(m)!=h for m,h in zip(modules,before))
            save(d/'latest.pt',p,opt,cfg,step,rnd)
            if rnd%10==0:save(d/f'round_{rnd}.pt',p,opt,cfg,step,rnd)
            if rnd==1:
                check=Policy(w).cuda();check.load_state_dict(torch.load(d/'latest.pt')['model'])
                with torch.no_grad():assert torch.equal(check(x)[0],p(x)[0])
            row.update(events=dict(counts))
            row.update(round=rnd,step=step,fps=len(cache)/(time.perf_counter()-tt),wm_ms=1000*ms/len(cache),rollout_steps=len(cache),natural_episodes=episode_count,sampling_sim_per_wall=speed)
            row.update(zip(('native','task_reward','nav_reward','pred_task','pred_nav','task_error','nav_error'),np.mean(stats,0)))
            log(d/'rounds.jsonl',row);print(row,flush=True)
            records=[json.loads(line) for line in (d/'rounds.jsonl').read_text().splitlines()]
            table='<tr>'+''.join('<th>'+k+'</th>' for k in row)+'</tr>'+''.join('<tr>'+''.join('<td>'+(json.dumps(v,sort_keys=True) if isinstance(v,dict) else format(v,'.5g'))+'</td>' for v in [r.get(k,float('nan')) for k in row])+'</tr>' for r in records)
            (d/'report.html').write_text('<meta charset=utf-8><style>body{background:#faf9f6;color:#354443;font:14px system-ui}td,th{padding:5px}</style><h1>WM-guided PPO V4</h1><table>'+table+'</table>')
            if step<args.target_steps:
                s=ask('reset');begin=s['time']
    finally:
        worker.stdin.close();worker.wait(timeout=30)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--wm-checkpoint',type=Path,default=ROOT/'epoch_17.pt');parser.add_argument('--v3-checkpoint',type=Path);parser.add_argument('--output',type=Path,required=True);group=parser.add_mutually_exclusive_group();group.add_argument('--resume',action='store_true');group.add_argument('--from-round20',action='store_true');parser.add_argument('--target-steps',type=int,default=286220);parser.add_argument('--port',type=int,default=15777);parser.add_argument('--check-only',action='store_true');parser.add_argument('--game-python',default=sys.executable)
    run(parser.parse_args())

