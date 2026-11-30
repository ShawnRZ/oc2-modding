"""PPO math for joint team transitions. next_values use final observations."""
import os
import random
from pathlib import Path
import numpy as np
import torch
from .model import joint

def advantages(rewards,values,next_values,terminated,truncated,gamma=.99,lam=.95):
    running=0
    out=torch.empty_like(values)
    for i in reversed(range(len(values))):
        delta=rewards[i]+gamma*(~terminated[i])*next_values[i]-values[i]
        running=delta+gamma*lam*(~(terminated[i]|truncated[i]))*running
        out[i]=running
    return out,out+values

def update(model,opt,obs,actions,old_logp,adv,returns,*,batch_size=256,epochs=10,
           clip=.2,ent_coef=.01,vf_coef=.5,max_grad_norm=.5):
    metrics=[]
    for _ in range(epochs):
        for idx in torch.randperm(len(adv),device=adv.device).split(batch_size):
            x={k:v[idx] for k,v in obs.items()}
            logits,value=model(x)
            _,lp,ent=joint(logits,x["chef_mask"],actions[idx])
            logratio=lp-old_logp[idx]
            ratio=logratio.exp()
            a=adv[idx]
            a=(a-a.mean())/(a.std(unbiased=False)+1e-8)
            policy=-torch.minimum(ratio*a,ratio.clamp(1-clip,1+clip)*a).mean()
            vf=(value-returns[idx]).square().mean()
            loss=policy+vf_coef*vf-ent_coef*ent.mean()
            if not loss.isfinite():raise FloatingPointError("nonfinite PPO loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),max_grad_norm,error_if_nonfinite=True)
            opt.step()
            metrics.append([float(v.detach()) for v in (policy,vf,ent.mean(),(ratio-1-logratio).mean(),((ratio-1).abs()>clip).float().mean(),norm)])
    if not all(torch.isfinite(p).all() for p in model.parameters()):raise FloatingPointError("nonfinite parameter")
    return np.array(metrics).mean(0)

def save(path,model,opt,config,step,updates):
    path=Path(path)
    tmp=path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),config=config,step=step,updates=updates,
                    python_rng=random.getstate(),np_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None),tmp)
    os.replace(tmp,path)

def restore(path,model,opt):
    # Only local checkpoints produced by this training run.
    d=torch.load(path,map_location="cpu",weights_only=False)
    model.load_state_dict(d["model"]);opt.load_state_dict(d["optimizer"])
    random.setstate(d["python_rng"]);np.random.set_state(d["np_rng"]);torch.set_rng_state(d["torch_rng"])
    if d["cuda_rng"] is not None:torch.cuda.set_rng_state(d["cuda_rng"])
    return d
