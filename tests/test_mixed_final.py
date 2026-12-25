from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from audit_mixed_final_http import profile
from mixed_final_shapes import audit, WATCH


class MixedProfile(unittest.TestCase):
    def fixture(self):
        return dict(private=[],requests=list(range(6)),build=1,
                    ticks=[[1,11,[[i] for i in range(4)],{}],
                           [12,32,[[i] for i in range(6)],{}]],
                    samples=[[1,7,0,4,4],[1,17,0,2,6]])

    def test_command_count(self):
        data=self.fixture()
        self.assertEqual(profile(data)["eligible"],1)
        data["build"]=0
        with self.assertRaises(RuntimeError):
            profile(data)
        data["samples"][1][0]=2
        self.assertEqual(profile(data)["commands"],3)

    def test_broken_counters(self):
        for i,x in enumerate((0,0,1,3,5)):
            data=self.fixture()
            data["samples"][1][i]=x
            with self.assertRaises(RuntimeError):
                profile(data)
        data=self.fixture()
        data["private"].append([1,100])
        with self.assertRaises(RuntimeError):
            profile(data)

    def test_changed_scores(self):
        def sample(n):
            return dict(scores=[[99]+[1.0]*len(WATCH) for _ in range(5)],wall=12,profile=[n,10,0])
        rows=[[sample(n) for _ in range(4)] for n in (2,1,1,2)]
        for j,x in ((0,101),(1,float("nan")),(2,1.1)):
            altered=deepcopy(rows)
            altered[1][1]["scores"][0][j]=x
            with self.assertRaises(RuntimeError):
                audit(altered,4,1)


class MixedDeadlines(unittest.TestCase):
    def test_boundary_and_first_crossing(self):
        from mixed_deadlines import breakdown, due
        start = due(0, 16)
        limit = start + 500_000_000
        for i, expected in enumerate(("client", "admission", "native", "delivery", "on_time")):
            send, admit, ready, receive = [limit + int(j >= i) for j in range(4)]
            data = dict(requests=[[0, admit]], clients=[dict(sent=send, chunks=[[receive]])],
                        ticks=[[0, ready, [[0]], {}], [0, ready+1, [[0]], {}]])
            self.assertEqual(breakdown(data, 16), {expected: 1})
        data["requests"][0][1] += 1
        with self.assertRaises(RuntimeError):
            breakdown(data, 16)
        data["ticks"].clear()
        with self.assertRaises(RuntimeError):
            breakdown(data, 16)
