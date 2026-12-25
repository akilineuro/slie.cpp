import unittest
from experiments.bit_witness import check
from experiments import down_centered as trial


class Witness(unittest.TestCase):
    def check(self,expression,op="^"):
        return check((op,"sample","a","b"),expression.encode())

    def test_equivalence(self):
        for value in ("(a | b) & ~(a & b)","(a ^ b) & ~0","(a ^ b) | (a & 0)","b ^ a"):
            self.assertEqual(self.check(value+"\n").status,"equivalent")
        self.assertEqual(self.check("~(~a | ~b)\n","&").status,"equivalent")
        self.assertEqual(self.check("~(~a & ~b)\n","|").status,"equivalent")

    def test_constants(self):
        for n in (1,32,64,128,256):
            result = self.check(f"(a ^ b) & {2**n-1}\n")
            self.assertEqual(result.status,"wrong")
            self.assertEqual(result.witness,(2**n,0,2**n,0))
        self.assertEqual(self.check("a ^ b | 8\n").witness,(0,0,0,8))

    def test_unsupported(self):
        for line in ("a ^ b","a ^ c\n","True\n","(a & b) << 1\n","a()\n","a + b\n",
                     "a.b\n","a[0]\n","~"*20+"a\n",str(2**257)+"\n","0"*513+"\n"):
            self.assertEqual(self.check(line).status,"unsupported")

    def test_all_repeated_fixtures(self):
        for task in trial.MATCHED:
            v = check(task,trial.BASELINE[task])
            self.assertEqual(v.status,"wrong" if task in trial.REPAIRS else "equivalent")
            self.assertEqual(check(task,trial.q.canonical(task).encode()).status,"equivalent")
