import unittest

from experiments.operator_margin import ALL, CASES, TRAIN, REPLAY, TRANSFER, assess, protocol


class MarginTrial(unittest.TestCase):
    def test_disjoint_groups(self):
        config = protocol()
        self.assertEqual(len(CASES), 194)
        self.assertEqual(len(TRANSFER), 2)
        seen = set(TRAIN+REPLAY)
        for bank in ALL.values():
            self.assertEqual(bank["train"], TRAIN)
            for key in ("held_out","retention"):
                self.assertTrue(seen.isdisjoint(bank[key]))
                seen.update(bank[key])
        self.assertEqual(len(seen),len(config["cases"]))

    def test_old_loss_blocks_new_gains(self):
        def row(c,correct):
            return dict(prediction=c.target if correct else "", ok=correct, nll=.1 if correct else 2.)
        base = {c.name:row(c,c.target!="^") for c in CASES}
        after = {c.name:row(c,True) for c in CASES}
        self.assertTrue(assess(base,after)["passed"])
        old = ALL["original"]["held_out"][0]
        base[old.name] = row(old,True)
        after[old.name] = row(old,False)
        result = assess(base,after)
        self.assertFalse(result["passed"])
        self.assertEqual(result["banks"]["original"]["lost"],[old.name])
        self.assertTrue(all(not result["banks"][b]["failures"] for b in TRANSFER))
        after[old.name]["ok"] = True
        with self.assertRaises(ValueError):
            assess(base,after)
