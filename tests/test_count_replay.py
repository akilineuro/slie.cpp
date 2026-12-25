import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from count_replay import ARMS, serialize, transform
from count_replay_eval import decisions_for


class CountReplay(unittest.TestCase):
    def setUp(self):
        self.p = [[5,i] for i in range(16)]
        self.a = [list(range(6 if i%2 else 8)) for i in range(16)]
        rows = [b"guard\n"]*19
        rows.extend(serialize(["keep-at-int4",2,2,*p,0]) for p in self.p)
        rows.extend(serialize(["keep-at-int4",2,6,*p,*range(7)]) for p in self.p[::2])
        rows.extend(serialize(["span-at",2,4,*p,*range(6 if i%2 else 4)]) for i,p in enumerate(self.p))
        self.source = b"".join(rows)
        self.bodies = {a:transform(self.source,a) for a in ARMS}

    def test_matched_targets(self):
        rows = decisions_for(self.bodies,self.p,self.a)
        self.assertEqual(len(rows),112)
        self.assertEqual(sum(d[2] for d in rows),40)
        self.assertEqual([j for i,j,t,_ in rows if i==1 and t],[3,4,5])
        self.assertEqual([j for i,j,t,_ in rows if i==0 and t],[2,3])
        x,y = [self.bodies[a].splitlines() for a in ARMS]
        self.assertEqual([i for i in range(59) if x[i]!=y[i]],list(range(20,35,2)))

    def test_contamination(self):
        for k in (19,20,35,43,44,58):
            for arm in ARMS:
                with self.subTest(k=k,arm=arm):
                    lines = self.bodies[arm].splitlines(keepends=True)
                    lines[k] = lines[k][:-1]+b" 7\n"
                    with self.assertRaises(ValueError):
                        decisions_for({**self.bodies,arm:b"".join(lines)},self.p,self.a)

    def test_bad_source(self):
        for body in (self.source.split(b"\n",1)[1],self.source.replace(b"span-at 2 4",b"span-at 2 5")):
            with self.assertRaises(ValueError):
                transform(body,"protected")


class IndependentScoring(unittest.TestCase):
    def test_validation(self):
        import tempfile
        from count_replay_eval import score_rows
        with tempfile.TemporaryDirectory() as d:
            adapter = Path(d)/"child.slie"
            adapter.write_bytes(bytes(32))
            path = Path(d)/"test.tsv"
            header = "row adapter position target reference predicted rank nll reference_gap\n".replace(" ","\t")
            record = [0,"00"*32,2,42,15,42,1,.3,1.1]
            def read(row):
                path.write_text(header+"\t".join(map(str,row))+"\n")
                return score_rows(path,[(0,0,False,[2,10,11,42,15])],{"parent":adapter},
                                  {"parent":[[[42]]]},False)
            self.assertEqual(read(record)["parent"][0],(1,.3,1.1))
            for k,v in ((0,1),(2,3),(3,15),(4,42),(5,17),(6,2),(7,"nan"),(8,"inf")):
                with self.subTest(k=k):
                    altered = record.copy()
                    altered[k] = v
                    with self.assertRaises(ValueError):
                        read(altered)
