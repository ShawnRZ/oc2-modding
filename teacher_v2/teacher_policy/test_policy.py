import json,tempfile,unittest
from pathlib import Path
import torch
from encoding_v2 import encode
from .model import Teacher,joint
from .ppo import advantages,update,save,restore

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        from encoding_v2 import SPACE
        cls.obs={k:torch.zeros((2,*space.shape),dtype=torch.float32) for k,space in SPACE.spaces.items()}
        cls.obs["chef_mask"][:,:2]=1
        cls.obs["global"][1,0]=0.5
    def test_gae(self):
        a,r=advantages(torch.tensor([2.,1.,3.]),torch.zeros(3),torch.tensor([7.,9.,5.]),
                       torch.tensor([False,True,False]),torch.tensor([True,False,False]),1.,1.)
        torch.testing.assert_close(a,torch.tensor([9.,1.,8.]))

    def test_both(self):
        for kind,count in [("id",379120),("compositional",386816)]:
            with self.subTest(kind=kind):
                m=Teacher(kind)
                self.assertEqual(sum(p.numel() for p in m.parameters()),count)
                tab=m.objects.table()
                self.assertTrue((tab[0]==0).all())
                if kind=="compositional":
                    self.assertEqual(m.objects.recipe[13].tolist(),[6,2,4])
                    self.assertEqual(m.objects.recipe[16].tolist(),[7,2,4])
                    self.assertEqual(m.objects.recipe[4].tolist(),[2,3,0])
                x=self.obs; logits,v=m(x)
                self.assertEqual(logits.shape,(2,4,15));self.assertEqual(v.shape,(2,))
                with torch.no_grad():
                    act,lp,en=joint(logits,x["chef_mask"])
                    self.assertTrue((act[:,2:]==0).all())
                    dirty={k:t.clone() for k,t in x.items()}
                    dirty["chefs"][:,2:]=999
                    for k in ("stations","station_mask","loose_items","item_mask"):dirty[k]=dirty[k].flip([1])
                    z,w=m(dirty)
                    torch.testing.assert_close(logits,z,atol=1e-5,rtol=1e-5);torch.testing.assert_close(v,w)
                z=logits.detach().clone().requires_grad_()
                _,prob,entropy=joint(z,x["chef_mask"],act)
                (prob+entropy).sum().backward()
                self.assertTrue((z.grad[:,2:]==0).all());self.assertTrue(z.grad[:,:2].abs().sum()>0)
                opt=torch.optim.Adam(m.parameters(),lr=3e-4,eps=1e-5)
                old=m.actor[-1].weight.detach().clone()
                update(m,opt,x,act,lp,torch.tensor([1.,-1.]),torch.tensor([1.,2.]),batch_size=2,epochs=1)
                self.assertFalse(torch.equal(old,m.actor[-1].weight))
                with tempfile.TemporaryDirectory() as t:
                    path=Path(t)/"cpu.pt";save(path,m,opt,dict(embedding_type=kind),2,1)
                    copy=Teacher(kind);o=torch.optim.Adam(copy.parameters());d=restore(path,copy,o)
                    self.assertEqual(d["updates"],1);torch.testing.assert_close(m(x)[0],copy(x)[0])
                    self.assertTrue(o.state)
