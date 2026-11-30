import itertools, math, random, unittest
from collections import Counter
from copy import deepcopy
import numpy as np
from encoding_v2 import SPACE
from .matching import match
from .reward import CFG, Episode, boundary, evaluate

def scene(orders):
    o={k:np.zeros(v.shape,dtype=v.dtype) for k,v in SPACE.spaces.items()}
    for i,recipe in enumerate(orders):
        o["order_mask"][i]=1
        o["orders"][i,:len(recipe)]=recipe
    return o

def put(o,group,i,items,container=0,station=0,fire=False,progress=0):
    mask,offset={"chefs":("chef_mask",14),"stations":("station_mask",7),"loose_items":("item_mask",0)}[group]
    o[mask][i]=1
    row=o[group][i];row[:]=0
    if group=="stations":row[0]=station;row[5]=fire
    item=row[offset:];item[9]=container;item[18]=progress
    for j,x in zip((17,19,20,21,22,23),items):item[j]=x

def oracle(orders,plates,supply):
    # Enumerate assignments of both plates and individual resources independently.
    best=0
    loose=[(t,v) for t,seq in supply.items() for v,_ in seq]
    def allocate(i,left,score):
        nonlocal best
        if i==len(loose):best=max(best,score);return
        t,v=loose[i]
        allocate(i+1,left,score)
        for d in left:
            if d[t]:
                d[t]-=1;allocate(i+1,left,score+v);d[t]+=1
    for owners in itertools.product(range(-1,len(orders)),repeat=len(plates)):
        assigned=[o for o in owners if o>=0]
        if len(assigned)!=len(set(assigned)):continue
        left=list(map(Counter,orders));score=0
        for i,p in zip(owners,plates):
            if i<0:continue
            d=Counter(p)
            if not d<=left[i]:break
            score+=sum(1.3 if x in (13,16) else .3 if x==2 else .8 for x in p)+(left[i]==d)
            left[i]-=d
        else: allocate(0,left,score)
    return best

class Tests(unittest.TestCase):
    def test_oracle(self):
        rng=random.Random(42)
        for _ in range(350):
            signatures=[(13,),(16,),(13,16),(13,13)]
            orders=rng.choices(signatures,k=rng.randrange(1,4))
            plates=rng.choices(signatures,k=rng.randrange(4))
            supply={t:[(.6,"chopping")]*rng.randrange(3) for t in (13,16)}
            got=match(orders,supply,plates,12,CFG)
            self.assertAlmostEqual(sum(v for k,v in got.items() if k.endswith("_potential")),oracle(orders,plates,supply))
    def test_two_chefs_menu(self):
        o=scene([(8,),(2,4,10)])
        put(o,"chefs",0,[8]);put(o,"chefs",1,[10])
        self.assertAlmostEqual(evaluate(o)["phi"],1.2)
        put(o,"loose_items",0,[8])
        self.assertEqual(evaluate(o)["unmatched_resource_count"],1)
        o["orders"][2,0]=8;o["order_mask"][2]=1
        self.assertAlmostEqual(evaluate(o)["phi"],1.8)
        o["order_mask"][2]=0
        self.assertAlmostEqual(evaluate(o)["phi"],1.2)
    def test_progress(self):
        o=scene([(8,)])
        for progress,station,expected in [(0,0,.1),(0,3,.2),(.5,3,.3),(.5,0,.2),(.25,3,.25)]:
            put(o,"stations",0,[7],station=station,progress=progress)
            self.assertAlmostEqual(evaluate(o)["phi"],expected)
        put(o,"stations",0,[8]);self.assertEqual(evaluate(o)["phi"],.6)
        o["station_mask"][0]=0;self.assertEqual(evaluate(o)["phi"],0)
        put(o,"chefs",0,[8]);self.assertEqual(evaluate(o)["phi"],.6)
    def test_heat_cycles(self):
        o=scene([(2,4,6)])
        for _ in range(2):
            for obj,st,exp in [(3,2,.2),(3,4,.3),(4,4,.3),(4,2,.6),(4,4,.3),(22,4,-.3)]:
                put(o,"stations",0,[obj],20,st);self.assertAlmostEqual(evaluate(o)["phi"],exp)
    def test_fire_cleanup(self):
        o=scene([])
        put(o,"stations",0,[22],20,4,True);put(o,"stations",1,[],station=2,fire=True)
        a=evaluate(o);self.assertEqual((a["burnt_count"],a["fire_count"],a["phi"]),(1,2,-1.3))
        o["stations"][:2,5]=0
        b=evaluate(o);self.assertEqual(b["phi"],-.3)
        o["station_mask"][0]=0;put(o,"chefs",0,[22],20)
        self.assertEqual(evaluate(o)["phi"],-.3)
        o["chef_mask"][0]=0;self.assertEqual(evaluate(o)["phi"],0)
        states=[a,b,a,b,a]
        ds=[boundary(x,y,0,alpha=5,gamma=.99)["potential_shaping_reward"] for x,y in zip(states,states[1:])]
        self.assertAlmostEqual(sum(.99**i*d for i,d in enumerate(ds)),5*(.99**4-1)*a["phi"])
    def test_boundaries(self):
        o=scene([(8,)]);put(o,"chefs",0,[8])
        ledger=Episode();ledger.reset("a","x",o)
        returns=[]
        for i,n in enumerate([0,-10,45],1):
            r=ledger.advance("a",i,ledger.snapshot,str(i),o,n,alpha=5,gamma=.99,terminated=i==3)
            returns.append(r["training_reward"]-n)
        self.assertAlmostEqual(sum(.99**i*d for i,d in enumerate(returns)),-5*.6)
        with self.assertRaises(ValueError):ledger.advance("a",4,"3","4",o,0,alpha=5,gamma=.99)
        ledger.reset("b","0",o)
        with self.assertRaises(ValueError):ledger.advance("a",1,"0","1",o,0,alpha=5,gamma=.99)
        with self.assertRaises(ValueError):ledger.advance("b",1,"0","1",o,0,valid=False,alpha=5,gamma=.99)
        r=ledger.advance("b",1,"0","1",o,0,truncated=True,alpha=5,gamma=.99)
        self.assertEqual(r["phi_next"],.6)
