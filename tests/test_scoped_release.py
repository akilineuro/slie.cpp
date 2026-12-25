import copy
import unittest

from experiments.scoped_release import banks, outcomes, read_losses, continuation
from slie_cpp.locality import contract_key


class ScopedTrialTests(unittest.TestCase):
    def test_disjoint_banks_same_contracts(self):
        groups = banks()
        keys = {contract_key(t.prompt) for t in groups["fit"]}
        self.assertEqual(len(keys),3)
        self.assertNotIn(None,keys)
        names = set()
        for bank in ("fit","primary","confirmation"):
            self.assertEqual(keys,{contract_key(t.prompt) for t in groups[bank]})
            controls = groups[bank+"_controls"]
            self.assertFalse(keys.intersection(contract_key(t.prompt) for t in controls))
            signatures = {t.prompt.splitlines()[0] for t in groups[bank]}
            self.assertEqual(signatures,{t.prompt.splitlines()[0] for t in controls})
            self.assertEqual(len(signatures),4)
            self.assertFalse(names.intersection(signatures))
            names.update(signatures)

    def test_native_score_coverage(self):
        rows = {"case":[1,100,200,300]}
        raw = ("row\tposition\tadapter\ttarget\tnll\n"
               "0\t1\tbase\t200\t3\n0\t1\tx\t200\t1\n"
               "0\t2\tbase\t300\t1\n0\t2\tx\t300\t2\n")
        self.assertEqual(read_losses(raw,rows,"x"),{"case":.5})
        for broken in (raw[:raw.rindex("0\t2")],raw+raw,raw.replace("300","301"),
                       raw.replace("\tx\t","\ty\t"),raw.replace("\t3\n","\tnan\n"),
                       raw.replace("\t1\n","\t-1\n"),raw.replace("0\t2","1\t2")):
            with self.assertRaises(ValueError):
                read_losses(broken,rows,"x")

    def test_proof_and_control_traces(self):
        tasks = banks()["primary_controls"]
        base = {"rows":{}, "traces":{}}
        for t in tasks:
            text = continuation(t)
            base["rows"][t.name] = dict(line=text[:-1],ended=True,tokens=1,ok=True)
            base["traces"][t.name] = [[10,text.encode().hex(),None]]
        expected = outcomes(tasks,base,copy.deepcopy(base),{},True)
        self.assertEqual(expected["scoped"],12)
        self.assertEqual(expected["mean_nll_gain"],0)
        changed = copy.deepcopy(base)
        changed["traces"][tasks[0].name][0][0] += 1
        with self.assertRaisesRegex(ValueError,"fallback"):
            outcomes(tasks,base,changed,{},True)
        changed = copy.deepcopy(base)
        name = tasks[0].name
        changed["rows"][name]["line"] = " invalid"
        changed["traces"][name][0][1] = b" invalid\n".hex()
        with self.assertRaisesRegex(ValueError,"incorrect result"):
            outcomes(tasks,base,changed,{},True)
