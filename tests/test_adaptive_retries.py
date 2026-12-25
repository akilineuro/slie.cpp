from contextlib import closing
from queue import Queue,Empty
from unittest import TestCase

from slie_cpp.adaptive_retries import AdaptiveWidth,adaptive_first_lines,_Admission
from test_rolling_retries import Engine,verdict


def source(*prompts):
    q = Queue()
    for prompt in (*prompts,None):
        q.put(prompt)
    return q


class Adapt(TestCase):
    def test_bounds_and_thresholds(self):
        for invalid in ((0,1,2,3),(3,2,4,5),(1,2,False,3),(1,3,4,0),(1,2.0,3,4)):
            a,b,c,d = invalid
            with self.assertRaises(ValueError):
                AdaptiveWidth(a,b,service_ms=c,window=d)
        rule = AdaptiveWidth(8,11,service_ms=1,window=2)
        for bad in ((1,-1),(-1,1),(True,0),(0,None)):
            with self.assertRaises(ValueError):
                rule.observe(*bad)
        for latency,waiting,expected in [(1,0,8),(800000,1,9),(800001,1,9),
                                         (1,3,10),(1,1,11),(1,1,11),(1000000,1,11),
                                         (1000001,1,9),(1000001,1,8),(2000000,1,8)]:
            before = rule.width
            self.assertEqual(rule.observe(latency,waiting),before)
            self.assertEqual(rule.observe(1,0),expected)

    def test_shrink_preserves_inflight(self):
        rule = AdaptiveWidth(1,2,service_ms=1,window=1)
        q = source("a","b","c")
        view = _Admission(q,rule)
        rule.observe(1,2)
        self.assertEqual((view.get(),view.get()),("a","b"))
        rule.observe(2000000,1)
        view.task_done()
        with self.assertRaises(Empty):
            view.get_nowait()
        self.assertEqual(q.qsize(),2)
        view.task_done()
        self.assertEqual(view.get(),"c")
        view.task_done()
        self.assertIsNone(view.get())
        view.task_done()
        self.assertEqual(q.unfinished_tasks,0)

    def test_retry_service_and_cleanup(self):
        q = source("a\n","b\n","a\n","b\n","a\n")
        e = Engine()
        samples = []
        rows = list(adaptive_first_lines(e,q,AdaptiveWidth(1,3,service_ms=1000,window=1),
                      verify=verdict,alternative=lambda i:(3,"b\n"),
                      observe=lambda *args:samples.append(args)))
        self.assertEqual(sorted(row.index for row in rows),list(range(5)))
        self.assertTrue(all(row.line==b"b\n" for row in rows))
        self.assertEqual(sum(len(row.attempts) for row in rows),8)
        for record,row in zip(samples,rows,strict=True):
            self.assertEqual(record[:2],(row.index,row.ready_ns-row.initial.submitted_ns))
        self.assertEqual(samples[0][-1],2)
        self.assertEqual(max(s[-1] for s in samples),3)
        self.assertFalse(e.pending)
        self.assertEqual(q.unfinished_tasks,0)

    def test_early_exit_and_callback_error(self):
        def fail(*args):
            raise RuntimeError("observer")
        for observer in (None,fail):
            q = source("b\n","long running\n","unconsumed")
            e = Engine()
            with closing(adaptive_first_lines(e,q,AdaptiveWidth(2,3,service_ms=100),observe=observer)) as stream:
                if observer:
                    with self.assertRaisesRegex(RuntimeError,"observer"):
                        next(stream)
                else:
                    next(stream)
            self.assertFalse(e.pending)
            self.assertEqual(q.unfinished_tasks,2)
            self.assertEqual(q.get_nowait(),"unconsumed")
