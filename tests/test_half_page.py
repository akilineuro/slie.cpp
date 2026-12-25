import unittest
from experiments.half_page import validate


def run(cap=0, rate=4):
    return dict(config=dict(decode_prefill_budget=cap,rate=rate,mixed=True,trace_ticks=True,
                            backend="metal",trace_delivery=True,prefill_budget=0,gap_ms=100))


class HalfPageTests(unittest.TestCase):
    def test_balanced_controls(self):
        panel = [run(i) for i in (0,32,32,0)]
        validate(run(rate=3),panel)
        for bad in ([],panel[:2],panel[::-1][:3],panel[1:]+panel[:1],
                    [run(rate=5),*panel[1:]],[run(False),*panel[1:]]):
            with self.assertRaises(ValueError):
                validate(run(),bad)

    def test_reference_requires_trace_and_no_caps(self):
        panel = [run(i) for i in (0,32,32,0)]
        for key,value in (("trace_ticks",False),("trace_delivery",False),("prefill_budget",64),
                          ("decode_prefill_budget",32),("gap_ms",None),("mixed",False)):
            ref = run()
            ref["config"][key] = value
            with self.assertRaises(ValueError):
                validate(ref,panel)
