import unittest
from slie_cpp.arithmetic_check import grade


class ArithmeticTests(unittest.TestCase):
    def test_all_operations(self):
        for k in (2,5,9):
            forms = [f"y*{k}+x*{k}",f"-{k}*y+{k}*x",f"y+x*{k}",f"x-{k}*y",
                     f"{k}+y*x",f"y*x-{k}",f"x*y+y*{k}",f"x*y-x*{k}"]
            for op,form in enumerate(forms):
                for i in range(8):
                    self.assertEqual(grade(f" {form}\n".encode(),i,k,"x","y"),
                                     "pass" if i==op else "wrong")

    def test_cancellation_and_order(self):
        self.assertEqual(grade(b" (x+x)*y-x*y+y*2\n",6,2,"x","y"),"pass")
        self.assertEqual(grade(b" x*x+2*y\n",6,2,"x","y"),"wrong")
        self.assertEqual(grade(b" x*y-2*x\n",6,2,"x","y"),"wrong")

    def test_closed_grammar(self):
        for v in (b"x+y\n",b" x+y",b" x+y\n\n",b" x\ry\n",b" x+x; pass\n",b" f(x)\n",
                  b" x+y+False\n",b" x.y\n",b" z\n",b" x**2\n",b" x*y*x\n",b" 1001\n",
                  b" x/2\n",b" \xff\n",b" \0\n",b" x"*150+b"\n",b" "+"x+".encode()*24+b"y\n"):
            self.assertEqual(grade(v,0,2,"x","y"),"unsupported",v)

    def test_invalid_spec(self):
        for task in ((True,2,"x","y"),(8,2,"x","y"),(6,0,"x","y"),(3,2,"x","x")):
            with self.assertRaises(ValueError):
                grade(b" x\n",*task)
