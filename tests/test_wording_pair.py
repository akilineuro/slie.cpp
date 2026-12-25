import unittest
from experiments import wording_pair as pair
from experiments.wording_decision import classify,losses


class WordingPairTests(unittest.TestCase):
    def test_fixed_signature(self):
        probes=pair.probes()
        self.assertEqual(len({t.prompt for t in probes}),48)
        self.assertEqual(len({t.prompt.splitlines()[0] for t in probes}),1)
        self.assertEqual({(t.left,t.right,t.target) for t in probes},{("upper_mask","lower_mask","-")})
        fresh=pair.panels()
        pair.validate_split(pair.prev.panels(),fresh)
        with self.assertRaises(ValueError):
            pair.validate_split({"old":fresh["same"]},fresh)

    def test_exact_stop_and_first_eligible(self):
        original=[14,*range(13),30,481,271]
        changed=[14,*range(13),31,481,271]
        control=[original]*31
        training=pair.select(control,["a","b"],[changed,original])
        self.assertEqual(training,[original,changed]+control[2:])
        for invalid in (changed[:-1]+[198],original,changed[:-2]+[32,271]):
            with self.assertRaises(ValueError):
                pair.select(control,["a"],[invalid])

    def test_error_types(self):
        t=pair.probes()[0]
        x,y=t.left,t.right
        for line,reason in [(f"{x}-{y}","correct"),(f"{y}-{x}","reversed"),
                            (f"abs({x}-{y})","absolute"),(f"{x}^{y}","xor"),
                            (f"{x}&{y}","other_operator"),("run()","unsupported")]:
            self.assertEqual(classify(t,dict(line=line,ended=True)),reason)
        self.assertEqual(classify(t,dict(line="",ended=False)),"unfinished")

    def test_prior_union(self):
        def records(a,b):
            return {"test":dict(rows={"a":dict(ok=a),"b":dict(ok=b)})}
        self.assertEqual(losses(records(False,False),[records(True,False)],{"test":["b"]}),
                         {"test":["a","b"]})
