import unittest
from manager import Manager


def f(uid,*steps):
    return {"uid":uid,"steps":list(steps)}


def order(oid,*needs):
    return {"id":oid,"needs":list(needs)}


rice, fish, cucumber = f(1,"Pot"), f(2,"chop"), f(3,"chop")


class ShadowTests(unittest.TestCase):
    def setUp(self):
        self.rows=[order(11,rice,fish),order(12,rice,cucumber),order(13,rice,fish)]
        self.m=Manager("a",self.rows)

    def apply(self,*events):
        seq=self.m.seq
        step=self.m.step+1
        self.batch=dict(episode="a",request=str(step),start=seq+1,end=seq+len(events),error=None,
                        events=[dict(seq=seq+i+1,kind=k,payload=p) for i,(k,p) in enumerate(events)])
        return self.m.apply(step,self.batch,self.rows)

    def test_pooled_quota(self):
        result=self.apply(*[("pickup",dict(physical=i,food=f(1))) for i in [4,4,5,6,7]])
        self.assertEqual(result["training_reward"],.3)
        self.assertEqual([x["reason"] for x in result["audit"]],[None,"duplicate",None,None,"budget_or_recipe"])
        self.assertEqual(self.apply(("cook",dict(foods=[rice]*4)))["training_reward"],1.5)
        for i in range(4):
            self.assertEqual(self.apply(("plate",dict(physical=i,before=[],after=[rice])))["training_reward"],.2 if i<3 else 0)

    def test_match_and_dedup(self):
        def plate(i,*contents):
            return "plate",dict(physical=i,before=[],after=contents)
        self.assertEqual(self.apply(plate(20,fish,cucumber))["training_reward"],0)
        result=self.apply(plate(21,rice,cucumber),plate(22,rice,fish),plate(22,rice,fish),plate(23,rice,fish))
        self.assertEqual([x["order"] for x in result["audit"] if x["stage"]=="complete_dish"],[12,11,13])
        self.assertAlmostEqual(result["training_reward"],4.2)

    def test_delivery_and_menu(self):
        self.rows.pop(1)
        res=self.apply(("delivery",dict(order=12)),("delivery",dict(order=12)))
        self.assertEqual(res["training_reward"],10)
        self.assertEqual(self.m.apply(self.m.step,self.batch,self.rows),res)
        self.apply(("expired",dict(order=11)))
        self.assertIn(11,self.m.active)
        self.rows.pop(0)
        self.apply(("expired",dict(order=11)))
        self.assertNotIn(11,self.m.active)
        self.rows.append(order(14,rice))
        self.apply(("order_added",dict(order=14)))
        self.assertIn(14,self.m.active)
        self.assertEqual(Manager("b",self.rows).seq,0)

    def test_wrong_processing_and_atomicity(self):
        self.assertEqual(self.apply(("cook",dict(foods=[fish])))["training_reward"],0)
        with self.assertRaises(ValueError):
            self.apply(("delivery",dict(order=13)),("unknown",{}))
        self.assertFalse(self.m.delivered)
        self.assertEqual(self.m.step,1)

    def test_fryer_and_repeated_recipe_parts(self):
        fry=f(8,"chop","DeepFatFryer")
        self.rows=[order(22,fry,fry)]
        self.m=Manager("a",self.rows)
        r=self.apply(("fry",dict(foods=[fry,fry,fry])),
                     ("plate",dict(physical=99,before=[],after=[fry,fry])))
        self.assertEqual(r["training_reward"],2.4)
        self.assertEqual(self.apply(("plate",dict(physical=99,before=[],after=[fry,fry])))["training_reward"],0)

    def test_old_request_at_new_step(self):
        self.apply()
        self.apply()
        with self.assertRaises(ValueError):
            self.m.apply(3,dict(self.batch,request="1"),self.rows)
        self.assertEqual(self.m.step,2)

    def test_expired_but_active_budget(self):
        self.apply(("cook",dict(foods=[rice]*3)))
        self.apply(("expired",dict(order=11)))
        self.assertEqual(self.apply(("cook",dict(foods=[rice])))["training_reward"],0)
        self.rows.append(order(99,rice))
        self.assertEqual(self.apply(("order_added",dict(order=99)),("cook",dict(foods=[rice,rice])))["training_reward"],.5)

    def test_burn_and_disassembly_do_not_refund(self):
        burnt=dict(rice,burnt=True)
        r=self.apply(("cook",dict(foods=[burnt])),("plate",dict(physical=4,before=[],after=[burnt])))
        self.assertEqual(r["training_reward"],0)
        r=self.apply(("plate",dict(physical=10,before=[],after=[rice,fish])))
        self.assertEqual(r["training_reward"],1.4)
        self.apply(("plate",dict(physical=10,before=[rice,fish],after=[])))
        r=self.apply(("plate",dict(physical=10,before=[],after=[rice,fish])))
        self.assertEqual(r["training_reward"],0)

if __name__=="__main__":
    unittest.main()