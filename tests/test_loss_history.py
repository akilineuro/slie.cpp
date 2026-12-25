import unittest
from slie_cpp.loss_history import attribute_losses
from slie_cpp.retention import compare_history


class Attribution(unittest.TestCase):
    def setUp(self):
        def bank(*ids):
            return {i:"pass" if i in ids else "wrong" for i in range(6)}
        banks = [bank(0,1,2,3),bank(1),bank(2)]
        now = bank(3,4)
        self.history = compare_history(((b,()) for b in banks),now)
        self.pairs = [([0,1,2],[4]),([1],[3,4]),([2],[3,4])]

    def test_last_success_after_recovery(self):
        result = attribute_losses(iter(self.pairs),self.history)
        self.assertEqual(result.by_transition,((0,),(1,),(2,)))
        self.assertEqual(result.recovered,(3,))
        self.assertEqual(result.novel,(4,))

    def test_bad_reports(self):
        for pairs in (self.pairs[:2],self.pairs*2):
            with self.assertRaises(ValueError):
                attribute_losses(pairs,self.history)
        for item in (([2,2],[3,4]),([True],[3,4]),([2],[4]),([2],[0,3,4]),([2,5],[3,4])):
            with self.assertRaises(ValueError):
                attribute_losses(self.pairs[:2]+[item],self.history)
