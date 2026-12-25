import unittest
from dataclasses import FrozenInstanceError

from experiments.locality_eval import ContractScope,contract_key,tasks,choose,Routed
from experiments.locality_confirm import metrics


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.sample=tasks()["calibration"][0]
        self.prompt=self.sample.prompt
        self.ids=dict(model="1"*64,adapter="2"*64,scope="public-synthetic")
        self.scope=ContractScope.from_prompts(**self.ids,prompts=[self.prompt])

    def test_only_the_name_can_change(self):
        other=tasks()["rename"][0].prompt
        self.assertNotEqual(self.prompt,other)
        self.assertTrue(self.scope.supports(other,**self.ids))
        for p in (tasks()["arguments"][0].prompt,tasks()["rename"][1].prompt,
                  self.prompt.replace(self.sample.left,"new"),
                  self.prompt.replace("return","return "),
                  self.prompt.replace('"""','"""not ',1),
                  self.prompt+"\n", " "+self.prompt):
            self.assertFalse(self.scope.supports(p,**self.ids))
        for key in self.ids:
            self.assertFalse(self.scope.supports(other,**{**self.ids,key:"3"*64}))
        with self.assertRaises(FrozenInstanceError):
            self.scope.scope="other"

    def test_reject_invalid_contracts(self):
        for p in (None,42,"x"*1501,self.prompt.replace(self.sample.left,self.sample.right),
                  self.prompt.replace(self.sample.left,"class"),
                  self.prompt.replace('"""','"""\\',1),self.prompt+"\x00",
                  self.prompt.replace('"""','"""\n',1)):
            self.assertIsNone(contract_key(p))
            with self.assertRaises(ValueError):
                ContractScope.from_prompts(**self.ids,prompts=[p])
        with self.assertRaises(ValueError):
            ContractScope.from_prompts(**self.ids,prompts=[self.prompt,tasks()["rename"][0].prompt])
        with self.assertRaises(ValueError):
            ContractScope(**self.ids,keys=frozenset(i.to_bytes(32,"big") for i in range(4097)))

    def test_all_three_and_a_gain_on_every_backend(self):
        batch=tasks()["calibration"][:3]
        names={t.name for t in batch}
        subset={batch[0].name}
        gain=(subset,names)
        self.assertEqual(choose(batch,[gain,gain]),[0,1,2])
        self.assertEqual(choose(batch,[gain,(names,names)]),[])
        self.assertEqual(choose(batch,[gain,(set(),subset)]),[])
        with self.assertRaises(ValueError):
            choose(batch,[gain])
        with self.assertRaises(ValueError):
            choose(batch[:-1],[gain,gain])

    def test_mixed_slots(self):
        class Engine:
            def _submit(self,slot,prompt,limit):
                return slot
        r=Routed(Engine(),self.scope,self.ids)
        self.assertEqual(r._submit(4,self.prompt,24),4)
        self.assertEqual(r._submit(4,self.prompt+"x",24),0)
        with self.assertRaises(ValueError):
            metrics(dict(rows={},traces={}),[self.sample])
