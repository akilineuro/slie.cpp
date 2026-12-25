from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.analyze_stability import route,read,latency,TASKS,MODES,q,code_task,template,ORDERS
from experiments.check_stability import expected
from experiments.intent_stability import payload
from experiments.intent_batch import layout
from slie_cpp.deployment import Deployment,LearningWorker,_shared_work


class Stability(unittest.TestCase):
    def test_decisions(self):
        for votes in product("^&|",repeat=6):
            trace,op = expected("".join(votes))
            self.assertEqual(op,votes[0] if len(set(votes))==1 else None)
            self.assertEqual(route("stable_fit",trace),op)
            self.assertEqual(route("stable_base",trace),op)
            if len(trace)<6:
                with self.assertRaises(ValueError):
                    route("stable_base",trace+"^")
        for mode,text in (("stable_base","&&"),("stable_fit","^"),("stable_fit","&&&&&&&"),
                          ("direct","&"),("fit",""),("base","!"),("base","^^")):
            with self.assertRaises(ValueError):
                route(mode,text)

    def test_blind_rows(self):
        rows = payload().splitlines()
        for line,t in zip(rows,TASKS,strict=True):
            self.assertEqual(line.split("\t"),list(t[1:]))
        self.assertEqual(len(set(rows)),60)

    def test_timing_and_validation(self):
        task = TASKS[0]
        sizes = {q.prompt(task):3,q.prompt(code_task(task[1:4],"&")):4}
        sizes.update({template(o)(task[4]):5 for o in ORDERS})
        lines = ["digest"]
        for repeat in (0,1):
            for mode in (MODES if not repeat else reversed(MODES)):
                seq,work = ("",3) if mode=="direct" else ("&|",13) if mode.startswith("stable") else ("&",9)
                lines.append(f"{repeat}\t0\t{mode}\t{seq}\t{work}\t0.5\t1\t11\t61")
        with tempfile.TemporaryDirectory() as tmp,patch("experiments.analyze_stability.TASKS",[task]):
            path = Path(tmp)/"trace"
            def verify(records):
                path.write_text("\n".join(records))
                return read(path,dict(digest="digest"),sizes)
            valid = verify(lines)
            self.assertEqual(latency(list(valid.values()))["completion_p95_ms"],1.)
            for bad in (lines[:-1],lines+["x"],["wrong"]+lines[1:],
                        [s.replace("\t3\t","\t2\t") for s in lines],
                        [s.replace("0.5","nan") for s in lines],
                        [s.replace("&|","&^") if s.startswith("1") else s for s in lines]):
                with self.assertRaises(ValueError):
                    verify(bad)


class SuffixPacking(unittest.TestCase):
    def test_work(self):
        for sizes in ([1]*9,[32,32,1],[2,63,1,3],[14,22,16,19,14],[64,64]):
            body = "".join("fit 11 7 8"+" 9"*n+"\n" for n in sizes).encode()
            # All prefixes identical up to the shortest selected predecessor.
            common = min(sizes)+1
            self.assertEqual(_shared_work(body,batch_suffixes=True),
                             (common,sum(sizes)+2*len(sizes)-(len(sizes)-1)*common,
                              layout(body,common)["suffix_batches"],layout(body,common)["peak_forks"]))
        body = b"keep 2 7"+b" 9"*129+b"\nfit 4 7 11\n"
        self.assertEqual(_shared_work(body,batch_suffixes=True),(1,131,3,2))

    def test_controller_options(self):
        d = Deployment(object(),"fixture",mode="manual")
        for value in (1,True,"yes"):
            with self.assertRaises(ValueError):
                d.fit_final_down("tool","model",".",[],replay_keys=[],batch_suffixes=value)
            with self.assertRaises(ValueError):
                LearningWorker(d,"tool","model",".",lambda _:None,final_down_seed=42,
                               replay_keys=["x"],batch_suffixes=value)
