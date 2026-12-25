import unittest
from slie_cpp.paired_transfer import review


class PairedTransfer(unittest.TestCase):
    def test_swaps_and_partial_losses(self):
        pairs = {9:(0,1),5:(2,3),7:(4,5)}
        parent = dict(enumerate(["pass","wrong","pass","pass","wrong","pass"]))
        child = dict(enumerate(["unsupported","pass","wrong","pass","pass","pass"]))
        report = review(pairs,parent,child)
        self.assertEqual((report.before_both,report.after_both),(1,1))
        self.assertEqual(report.gained_both,(7,))
        self.assertEqual(report.lost_both,(5,))
        self.assertEqual(report.switched,(9,))
        self.assertEqual(report.lost_cases,(0,2))
        self.assertEqual(report.gained_cases,(1,4))
        self.assertFalse(report.retained)
        self.assertTrue(review(pairs,parent,parent).retained)

    def test_invalid_manifest(self):
        bank = {0:"pass",1:"pass"}
        for pairs in ({},None,{0:(0,0)},{0:[0,1]},{0:(0,1),1:(1,2)},
                      {0:(False,1)},{True:(0,1)},{0:(1,)},{0:(0,2**63)}):
            with self.assertRaises(ValueError):
                review(pairs,bank,bank)

    def test_invalid_verdicts(self):
        bank = {0:"pass",1:"pass"}
        for other in ({0:"pass"},{0:"pass",1:"unchecked"},{False:"pass",1:"pass"},{**bank,2:"wrong"}):
            with self.assertRaises(ValueError):
                review({4:(0,1)},bank,other)
