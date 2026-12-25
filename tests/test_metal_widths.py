from types import SimpleNamespace
import unittest

from experiments.metal_widths import audit, compare, measure


class FakeEngine:
    def __init__(self):
        self.jobs = []
        self.step = 0
        self.missing = 0
        self.reverse = False

    def submit(self,prompt,limit):
        self.jobs.append(limit)
        return len(self.jobs)

    def tick(self):
        self.step += 1
        items = [SimpleNamespace(id=i, token=i*10, generated=self.step, cached_tokens=64,
                                 finish="length" if self.step==limit else None)
                 for i,limit in enumerate(self.jobs,1)]
        return items[::-1] if self.reverse else items

    def metal_profile(self,enabled):
        return (self.step, self.step*1000, 0 if enabled else self.missing)

    def stats(self):
        return dict(active=0,queued=0,reserved=64,resident=64)


class FixedDecodeTests(unittest.TestCase):
    def test_output_change_and_width_isolation(self):
        row = dict(measure(FakeEngine(),4,2),library="a",trial=1)
        other = dict(row,library="b")
        large = dict(measure(FakeEngine(),5,2),library="a",trial=1)
        self.assertEqual(row["gpu_ms"],.001)
        self.assertEqual(len(compare([row,other,large])),3)
        other["digest"] = "wrong"
        with self.assertRaisesRegex(ValueError,"generation changed"):
            compare([row,other])

    def test_reject_incomplete_trace(self):
        engine=FakeEngine()
        engine.missing=1
        with self.assertRaisesRegex(RuntimeError,"incomplete timing"):
            measure(engine,4,2)
        engine=FakeEngine()
        engine.reverse=True
        with self.assertRaisesRegex(RuntimeError,"changed at step"):
            measure(engine,4,2)

    def test_saved_grid(self):
        row=dict(measure(FakeEngine(),4,2),library="a",trial=1)
        rows=[row,dict(row,library="b"),dict(row,library="b",trial=2),dict(row,trial=2)]
        records=[*rows,dict(medians=compare(rows))]
        check=lambda data:audit(data,["a","b"],[4],2,2)
        self.assertEqual(check(records),records[-1]["medians"])
        for bad in (records[1:],[*rows[::-1],records[-1]],[*rows,dict(medians=[])]):
            with self.assertRaises(ValueError):
                check(bad)
        for key,value in (("gpu_ms",float("nan")),("ms",-1),("tps",row["tps"]*2),("steps",3)):
            with self.assertRaises(ValueError):
                check([{**row,key:value},*records[1:]])
