from unittest import TestCase
from unittest.mock import Mock

from slie_cpp.slice_precision import screen


class PrecisionTest(TestCase):
    good = b" a[:k]\n"
    wrong = b" a[k:]\n"

    def decide(self, current, other, repair=None):
        self.retry = Mock(return_value=other)
        return screen("a","k",current,self.good if repair is None else repair,
                      lambda n,k: tuple(range(k)), lambda n,k: tuple(range(n))[:k],self.retry)

    def test_no_retry(self):
        for line,repair,status in [(self.good,None,"keep"),(self.wrong,self.wrong,"abstain"),
                                   (b" a[k:]",None,"abstain"),(b" bad()\n",None,"abstain"),
                                   (self.wrong+b" more\n",None,"abstain")]:
            self.assertEqual(self.decide(line,self.good,repair).status,status)
            self.retry.assert_not_called()

    def test_reference(self):
        for line,status in [(self.good,"resolved"),(None,"unconfirmed"),
                            (b" a[:k", "unconfirmed"),(b" a[:k]\nmore","unconfirmed")]:
            result = self.decide(self.wrong,line)
            self.assertEqual(result.status,status)
            self.assertIsNone(result.witness)
            self.retry.assert_called_once_with()

    def test_witness_required(self):
        self.assertEqual(self.decide(b" a[:0]\n",b" a[:]\n").status,"unconfirmed")
        self.assertEqual(self.decide(b" a[::0]\n",b" a[::0]\n").status,"unconfirmed")
        result = self.decide(self.wrong,b" a[k:len(a)]\n")
        self.assertEqual(result.status,"candidate")
        self.assertEqual(result.witness,(1,0,(),(0,)))

    def test_disagreement(self):
        with self.assertRaises(ValueError):
            screen("a","k",self.wrong,self.good,lambda n,k:(),lambda n,k:(1,),Mock())

    def test_engine_failure(self):
        with self.assertRaises(RuntimeError):
            screen("a","k",self.wrong,self.good,lambda n,k:tuple(range(k)),
                   lambda n,k:tuple(range(k)),Mock(side_effect=RuntimeError))
