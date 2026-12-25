import unittest

from experiments.region_margins import cases, parse, compare_slot
from experiments.scoped_release import FRESH, banks, SCOPE, BASE, ContractScope


class MarginDiagnostics(unittest.TestCase):
    def test_disjoint_renames(self):
        dev = cases()
        old,fresh = banks(),banks(FRESH)
        self.assertEqual(len({t.prompt for t in dev}),24)
        for k in ("fit","fit_controls"):
            self.assertEqual(old[k],fresh[k])
        names = {t.name.split("__")[0] for t in dev}
        for groups in (old,fresh):
            for k,v in groups.items():
                if groups is fresh and k.startswith("fit"):
                    continue
                current = {t.name.split("__")[0] for t in v}
                self.assertEqual(len(current),4)
                if not k.endswith("_controls"):
                    self.assertFalse(names & current)
                    names.update(current)

    def test_route_fails_closed_on_scope_mismatch(self):
        model,digest = "a"*64,"b"*64
        groups = banks(FRESH)
        prompts = [t.prompt for t in groups["fit"][:3]]
        table = ContractScope.from_prompts(model,digest,SCOPE,prompts)
        other = ContractScope.from_prompts(model,digest,"other",prompts)
        for k in ("primary","confirmation","primary_controls","confirmation_controls"):
            self.assertEqual(compare_slot(None,model,BASE,0,k,groups[k]),0)
            self.assertEqual(compare_slot(table,model,digest,7,k,groups[k]),
                             0 if k.endswith("_controls") else 7)
        for invalid in (None,other):
            with self.assertRaises(ValueError):
                compare_slot(invalid,model,digest,7,"primary",groups["primary"])
        with self.assertRaises(ValueError):
            compare_slot(table,model,digest,7,"primary",groups["primary"]+groups["primary_controls"])

    def test_operator_deficit(self):
        raw = ("row position adapter target predicted base_top target_before base_top_before "
               "target_after predicted_after\n"
               "0 4 base 23 27 27 2 4 2 4\n"
               "0 4 a 23 29 27 2 4 4.5 5\n").replace(" ","\t")
        expected = [(cases()[0],4,23)]
        row, = parse(raw,expected,"a")
        self.assertEqual((row["before"],row["after"]),(-2.,-.5))
        self.assertFalse(row["adapted_correct"])
        for data in (raw+raw, raw.splitlines()[0],raw.replace("4.5","6"),
                     raw.replace("4.5","nan"),raw.replace("29\t27","29\t28"),
                     raw.replace("23\t29","22\t29")):
            with self.assertRaises(ValueError):
                parse(data,expected,"a")
