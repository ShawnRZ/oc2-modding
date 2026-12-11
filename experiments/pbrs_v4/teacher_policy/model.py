"""Entity transformer for the fixed OC2 V2 vocabulary."""
import torch
from torch import nn
from torch.distributions import Categorical

def mlp(a,b,c):
    return nn.Sequential(nn.Linear(a,b),nn.GELU(),nn.Linear(b,c))

class ObjectFeatures(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=="id":
            self.ids=nn.Embedding(23,64,padding_idx=0)
            return
        if kind!="compositional":
            raise ValueError(kind)
        # Rows follow fixed object IDs 2..16. Process IDs: PAD, Raw, Chop, Cook, Fry.
        rows=[(1,1,0),(2,1,0),(2,3,0),(3,1,0),(3,2,0),(4,1,0),(4,2,0),
              (5,1,0),(5,2,0),(6,1,0),(6,2,0),(6,2,4),(7,1,0),(7,2,0),(7,2,4)]
        self.register_buffer("recipe",torch.tensor([(0,0,0)]*2+rows+[(0,0,0)]*6))
        self.register_buffer("special_index",torch.tensor([0,1]+[0]*15+list(range(2,8))))
        self.ingredient=nn.Embedding(8,32,padding_idx=0)
        self.process=nn.Embedding(5,16,padding_idx=0)
        self.special=nn.Embedding(8,64,padding_idx=0)
        self.fusion=mlp(64,64,64)

    def table(self):
        if self.kind=="id":
            return self.ids(torch.arange(23,device=self.ids.weight.device))
        i,p,q=self.recipe.unbind(-1)
        regular=self.fusion(torch.cat([self.ingredient(i),self.process(p),self.process(q)],-1))
        return torch.where((i!=0)[:,None],regular,self.special(self.special_index))

class Teacher(nn.Module):
    def __init__(self,embedding_type="compositional"):
        super().__init__()
        self.objects=ObjectFeatures(embedding_type)
        self.stations=nn.Embedding(18,16,padding_idx=0)
        self.item=mlp(224,128,128)
        self.proj=nn.ModuleList(nn.Linear(n,128) for n in (7,75,142,150))
        self.types=nn.Embedding(5,128)
        self.identity=nn.Embedding(4,128)
        # Independent initialization per layer.
        self.blocks=nn.ModuleList(nn.TransformerEncoderLayer(128,4,256,0,"gelu",batch_first=True,norm_first=True) for _ in range(2))
        self.actor=mlp(128,64,15)
        self.critic=mlp(128,64,1)

    def item_features(self,x,table):
        raw=x[..., [0,1,2,3,5,6,7,8,10,11,12,13,14,15,16,18]]
        v=torch.cat((raw,self.stations(x[...,4].long()),table[x[...,9].long()],
                     table[x[...,17].long()],table[x[...,19:24].long()].sum(-2)),-1)
        return self.item(v)*x.ne(0).any(-1,keepdim=True)

    def forward(self,obs):
        masks=[obs[k].bool() for k in ("order_mask","chef_mask","station_mask","item_mask")]
        order,chef,station,loose=[obs[k].masked_fill(~m.unsqueeze(-1),0) for k,m in
                                  zip(("orders","chefs","stations","loose_items"),masks)]
        table=self.objects.table()
        tokens=[self.proj[0](obs["global"]).unsqueeze(1),
                self.proj[1](torch.cat((table[order[...,:6].long()].sum(-2),order[...,6:]),-1)),
                self.proj[2](torch.cat((chef[...,:14],self.item_features(chef[...,14:],table)),-1))+self.identity.weight,
                self.proj[3](torch.cat((self.stations(station[...,0].long()),station[...,1:7],
                                        self.item_features(station[...,7:],table)),-1)),
                self.item_features(loose,table)]
        valid=torch.cat([torch.ones_like(masks[0][:,:1])]+masks,1)
        x=torch.cat([t+self.types.weight[i] for i,t in enumerate(tokens)],1)
        for block in self.blocks:
            x=block(x,src_key_padding_mask=~valid)
        return self.actor(x[:,6:10]).masked_fill(~masks[1][...,None],0), self.critic(x[:,0]).squeeze(-1)

def joint(logits,mask,action=None,deterministic=False):
    valid=mask.bool()
    choices=[]; logps=[]; entropies=[]
    for i,part in enumerate(logits.split((9,2,2,2),-1)):
        dist=Categorical(logits=part[valid])
        a=action[...,i][valid] if action is not None else (dist.probs.argmax(-1) if deterministic else dist.sample())
        choices.append(torch.zeros_like(mask,dtype=torch.long).masked_scatter(valid,a))
        logps.append(torch.zeros_like(part[...,0]).masked_scatter(valid,dist.log_prob(a)).sum(-1))
        entropies.append(torch.zeros_like(part[...,0]).masked_scatter(valid,dist.entropy()).sum(-1))
    return torch.stack(choices,-1),sum(logps),sum(entropies)

