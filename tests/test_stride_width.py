from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments")]
try:
    import stride_confirm_width as confirm
    import stride_width as width
    import stride_goodput as quality
finally:
    sys.path.remove(str(ROOT/"experiments"))


class Width(unittest.TestCase):
    def test_scope(self):
        t = width.trial
        initial = t.CAP,t.CYCLES,t.r.c.Engine,t.retries.first_lines
        for active,limit in width.GRID:
            with width.settings(active,limit):
                self.assertEqual(t.CAP,limit)
                self.assertEqual(len(list(t.arrivals())),800)
            self.assertEqual((t.CAP,t.CYCLES,t.r.c.Engine,t.retries.first_lines),initial)
        for args in ((4,8),(16,32),(16,8,0)):
            with self.assertRaises(ValueError),width.settings(*args):
                self.fail("invalid profile admitted")

    def test_resident_bounds(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"samples"
            path.write_text("2 24 0 1536 1408 2048 2048\n")
            self.assertEqual(width.audit.snapshots(path,1,24)[1],2048)
            with self.assertRaises(ValueError):
                width.audit.snapshots(path,1,16)

    def test_offered_denominator_and_deadline(self):
        schedule = [(0,0,40)]*4
        answers = {i:"01" for i in range(96)}
        def measure(rows):
            return quality.quality(rows,0,schedule,answers,{0,37,74})
        def row(i,stamp):
            return i,0,stamp,dict(i=i*37%96,line="01")
        records = [row(3,10),row(0,10**9),row(1,10**9+1)]
        self.assertEqual(measure(records),dict(reference_correct=3,correct=2,
                         correct_timely=1,correct_late=1,correct_refused=1))
        for bad in [row(0,12),row(4,12),row(2,-1),(2,0,12,dict(i=74,line="02"))]:
            with self.assertRaises(ValueError):
                measure(records+[bad])

    def test_selection(self):
        rows = [dict(width=w,cap=q,total=dict(completed=700,timely=500)) for w,q in width.GRID]
        self.assertEqual(confirm.choose(rows),width.GRID[0])
        rows[3]["total"]["completed"] = 750
        self.assertEqual(confirm.choose(rows),width.GRID[3])
        rows[2]["total"] = dict(completed=600,timely=501)
        self.assertEqual(confirm.choose(rows),width.GRID[2])
        with self.assertRaises(ValueError):
            confirm.choose(rows[:-1])
