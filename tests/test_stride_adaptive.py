from pathlib import Path
import sys
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments")]
try:
    import audit_stride_adaptive as audit
finally:
    sys.path.remove(str(ROOT/"experiments"))


class FeedbackAudit(TestCase):
    def test_width_and_depth(self):
        # The first sample has a waiting item. The remaining samples
        # have no backlog until the next admission.
        events = []
        rows = []
        observations = []
        for i in range(16):
            t = 100*i
            events.append((t,"admit",i))
            events.append((t+1,"take",i))
            if i==0:
                events.append((t+2,"admit",16))
            if i==1:
                events.append((t+2,"take",16))
            rows.append((i,t+3,t+9,None))
            observations.append((t+8,i,4,int(i==0),9 if i==15 else 8))
        rows.append((16,105,1700,None))
        observations.append((1699,16,1590,0,9))
        result = audit.decisions(observations,rows,events,"adaptive")
        self.assertEqual(result["widths"],{8:15,9:2})
        for change in [(8,0,4,0,8),(8,0,4,1,9),(8,0,99,1,8)]:
            with self.assertRaises(ValueError):
                audit.decisions([change,*observations[1:]],rows,events,"adaptive")

    def test_reject_overadmission(self):
        events = [(i,"take",i) for i in range(9)]
        rows = [(i,i,100+i,None) for i in range(9)]
        with self.assertRaisesRegex(ValueError,"above width"):
            audit.decisions([],rows,events,8)
        self.assertEqual(audit.decisions([],rows,events,10)["peak"],9)
