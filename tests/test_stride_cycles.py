from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments")]
try:
    import audit_stride_cycles as audit
    import stride_cycles as trial
finally:
    sys.path.remove(str(ROOT/"experiments"))


class Cycles(unittest.TestCase):
    def test_schedule(self):
        schedule = list(trial.arrivals())
        self.assertEqual(len(schedule),2400)
        for i in range(3):
            for offset,rate,seconds in [(0,20,12),(12,40,10),(22,16,10)]:
                stamps = [t for t,c,r in schedule if c==i and r==rate]
                self.assertEqual(len(stamps),rate*seconds)
                self.assertEqual(stamps[0],(i*32+offset)*10**9)
                self.assertTrue(stamps[-1]<(i*32+offset+seconds)*10**9)

    def test_queue_full_then_recover(self):
        q = trial.Inbox(2)
        for i in range(3):
            q.offer(i,str(i))
        self.assertEqual(q.get_nowait(),"0")
        q.task_done()
        q.offer(3,"3")
        for i in (1,3):
            self.assertEqual(q.get_nowait(),str(i))
            q.task_done()
        q.put(None)
        self.assertIsNone(q.get_nowait())
        q.task_done()
        self.assertEqual(q.unfinished_tasks,0)
        self.assertEqual(q.ids,[0,1,3])
        fixture = [(0,0,1)]*4
        accepted,taken,rejected,peak = audit.admission(q.events,fixture,0,2)
        self.assertEqual((list(accepted),list(taken),rejected,peak),([0,1,3],[0,1,3],{2},2))
        for i,op,index in [(1,"reject",1),(2,"admit",2),(3,"take",1),(4,"admit",2)]:
            events = q.events.copy()
            events[i] = (events[i][0],op,index)
            with self.assertRaises(ValueError):
                audit.admission(events,fixture,0,2)
        with self.assertRaises(ValueError):
            audit.admission(q.events[:-1],fixture,0,2)

    def test_samples(self):
        with TemporaryDirectory() as d:
            path = Path(d)/"samples"
            path.write_text("200 16 0 1024 960 2000 2100\n")
            self.assertEqual(audit.snapshots(path,100),([(200,960,2000)],2100))
            for invalid in ["", "100 17 0 512 128 800 800", "100 1 0 64 128 800 800",
                            "100 1 0 2049 64 800 800","100 1 0 64 64 0 800"]:
                path.write_text(invalid)
                with self.assertRaises(ValueError):
                    audit.snapshots(path,100)

    def test_recovery(self):
        schedule = list(trial.arrivals())
        start = 50
        transition = start+22*trial.SECOND
        done = {0:transition-100,639:transition+500000000,640:transition+2000000000}
        self.assertEqual(audit.recovery(schedule,done,start,0),500)
        del done[639]
        self.assertEqual(audit.recovery(schedule,done,start,0),0)
        with self.assertRaises(ValueError):
            audit.recovery(schedule,done,start,1)
