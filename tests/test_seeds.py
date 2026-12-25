import unittest

from experiments.operator_seeds import CASES, JOBS, SEEDS, EPOCHS, decisions, parse_table, protocol


class PairedSeeds(unittest.TestCase):
    def setUp(self):
        self.labels = ["base","candidate"]
        self.ids = [[1,2] for c in CASES]
        self.lines = ["row\tadapter\ttarget\tpredicted\tnll\tpiece_hex"]
        for i,c in enumerate(CASES):
            old = "+" if c.target=="^" else c.target
            self.lines += [f"{i}\tbase\t2\t1\t1\t{old.encode().hex()}",
                           f"{i}\tcandidate\t2\t2\t0.5\t{c.target.encode().hex()}"]

    def test_paired(self):
        self.assertEqual(set(JOBS.values()),{(s,e) for s in SEEDS for e in EPOCHS})
        self.assertEqual(len(protocol()["jobs"]),len(SEEDS)*len(EPOCHS))
        records = parse_table("\n".join(self.lines),self.ids,self.labels)
        self.assertTrue(decisions(records,{"run":"candidate"})["run"]["passed"])
        records["candidate"]["union_masks"].update(prediction="^",ok=False)
        result = decisions(records,{"run":"candidate"})["run"]
        self.assertFalse(result["passed"])
        self.assertEqual(result["banks"]["new"]["summary"]["retention"]["losses"],1)

    def test_bad_measurements(self):
        for last in ("",self.lines[-2], self.lines[-1].replace("0.5","nan"),
                     self.lines[-1].replace("candidate","other")):
            with self.assertRaises(ValueError):
                parse_table("\n".join(self.lines[:-1]+[last]),self.ids,self.labels)
        with self.assertRaises(ValueError):
            parse_table("\n".join(self.lines),self.ids,["base","base"])
