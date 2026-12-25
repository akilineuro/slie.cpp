from pathlib import Path
import sys
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments"),str(ROOT/"python")]
try:
    from slie_cpp.paired_checks import compare_pairs
    from contrast_transfer import fit,cross,pair_ids
    from contrast_review import select,summarize
finally:
    del sys.path[:3]


class PairChecks(TestCase):
    pairs = ((1,2),(3,4))
    parent = {1:"pass",2:"wrong",3:"unsupported",4:"pass"}

    def test_individual_veto(self):
        child = {**self.parent,2:"pass",4:"unsupported"}
        result = compare_pairs(self.pairs,self.parent,child)
        self.assertEqual((result.gained,result.lost,result.individual_losses),(1,0,1))
        self.assertFalse(result.improved)
        child[4] = "pass"
        self.assertTrue(compare_pairs(self.pairs,self.parent,child).improved)

    def test_completeness(self):
        for pairs in ((),((1,2),),((1,2),(2,3)),((1,2),(3,True)),((1,2),(3,4,5))):
            with self.assertRaises(ValueError):
                compare_pairs(pairs,self.parent,self.parent)
        for child in ({},dict(self.parent,extra="wrong"),{**self.parent,1:"unknown"},
                      {True:"pass",2:"pass",3:"pass",4:"pass"}):
            with self.assertRaises(ValueError):
                compare_pairs(self.pairs,self.parent,child)

    def test_full_cross(self):
        primary = list(fit.held())
        extra = list(cross(primary))
        self.assertEqual(list(cross(extra)),primary)
        self.assertEqual(len({t[-1] for t in primary+extra}),128)
        for bank in (primary,extra):
            for i,name in enumerate(fit.NAMES):
                start = i*16
                self.assertTrue(all(t[-1].startswith(f"def {name}(") for t in bank[start:start+16]))
                self.assertEqual(len(pair_ids(bank,start)),8)
        extra[8][-1] += " "
        with self.assertRaises(ValueError):
            pair_ids(extra,0)

    def test_alignment(self):
        pieces = dict(enumerate([b" samples",b"[:",b"num",b":",b"3",b"]\n"]))
        vocab = {k:(False,v) for k,v in pieces.items()}
        labels = [8,9,*pieces]
        self.assertEqual(fit.targets([8,9],labels,"head",3,vocab),
                         [["fit",1,8,9,0],["fit",3,8,9,0,1,2],["fit",4,8,9,0,1,2,3]])
        for bad in (labels[:-1],labels[1:],labels+[0]):
            with self.assertRaises(ValueError):
                fit.targets([8,9],bad,"head",3,vocab)

    def test_verified_selection(self):
        before = ["pass","wrong","unsupported","opposite","wrong"]
        child = ["wrong","pass","pass","pass","unsupported"]
        self.assertEqual(select(before,child),["pass","pass","unsupported","pass","wrong"])
        with self.assertRaises(ValueError):
            select(before,child[:-1])

    def test_rename_intersection(self):
        tasks = list(fit.held())+list(cross(fit.held()))
        states = ["pass"]*128
        states[0] = states[8] = "wrong"
        states[64+1] = "unsupported"
        scores = summarize(tasks,states)
        self.assertEqual(scores["pairs"],62)
        self.assertEqual(scores["both_parameters"],30)
        self.assertEqual(scores["all_names"]["series"],[2,4,5,6,7,8,9])
        self.assertEqual(scores["all_cells"],list(range(4,10)))
        with self.assertRaises(ValueError):
            summarize(tasks[:-1],states)
