from pathlib import Path
from queue import Queue
import sys
from unittest import TestCase
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments"),str(ROOT/"python")]
try:
    from slie_cpp.retries import first_lines,Retry,RetryPlan
    from slie_cpp.adaptive_retries import adaptive_first_lines,AdaptiveWidth
    from test_rolling_retries import SamplingEngine,verdict
    from selective_retry import proceed,tasks
    from audit_selective import decode,validate
finally:
    del sys.path[:3]


def choices(*texts):
    return lambda _: RetryPlan(tuple(Retry(i,text) for i,text in enumerate(texts,1)))


class SelectiveRetry(TestCase):
    def test_stop_preserves_original(self):
        engine = SamplingEngine()
        decision = Mock(return_value=False)
        result, = first_lines(engine,["a\n"],width=1,verify=verdict,
                              alternative=choices("?\n","reject"),continue_retry=decision)
        decision.assert_called_once_with(0,result.initial,result.retry,"unknown")
        self.assertFalse(result.accepted)
        self.assertEqual(result.line,b"a\n")
        self.assertEqual(len(result.attempts),2)
        self.assertFalse(engine.pending)

    def test_pass_is_terminal(self):
        engine = SamplingEngine()
        decision = Mock(return_value=True)
        row, = first_lines(engine,["a\n"],width=1,verify=verdict,
                           alternative=choices("a\n","?\n","b\n","reject"),continue_retry=decision)
        self.assertTrue(row.accepted)
        self.assertEqual(row.line,b"b\n")
        self.assertEqual(len(row.attempts),4)
        self.assertEqual([c.args for c in decision.call_args_list],
                         [(0,row.initial,row.attempts[1],"fail"),(0,row.initial,row.attempts[2],"unknown")])

    def test_no_initial_authorization_or_exhausted_choice(self):
        decision = Mock(side_effect=AssertionError)
        results = list(first_lines(SamplingEngine(),["?\n","a\n","b\n"],width=2,
                    alternative=choices("?\n"),verify=verdict,continue_retry=decision))
        decision.assert_not_called()
        self.assertEqual(sorted(len(x.attempts) for x in results),[1,1,2])

    def test_rejection_and_exception_cleanup(self):
        for decision in (lambda *args:1,Mock(side_effect=ValueError("hook"))):
            engine = SamplingEngine()
            inbox = Queue()
            for text in ("a\n","still active\n"):
                inbox.put(text)
            with self.assertRaises(ValueError):
                list(first_lines(engine,inbox,width=2,verify=verdict,
                     alternative=choices("a\n","b\n"),continue_retry=decision))
            self.assertFalse(engine.pending)
            self.assertEqual(inbox.unfinished_tasks,0)
        for kwargs in (dict(continue_retry=lambda *args:True),
                       dict(verify=verdict,alternative=choices("a\n"),continue_retry=True)):
            with self.assertRaises(ValueError):
                list(first_lines(SamplingEngine(),[],width=1,**kwargs))

    def test_adaptive_queue(self):
        inbox = Queue()
        inbox.put("a\n")
        inbox.put(None)
        row, = adaptive_first_lines(SamplingEngine(),inbox,AdaptiveWidth(1,2,service_ms=500),
                    verify=verdict,alternative=choices("truncated","reject"),max_tokens=3,
                    continue_retry=lambda i,a,b,s:s!="unknown")
        self.assertFalse(row.accepted)
        self.assertEqual(row.retry.raw,b"tru")
        self.assertEqual(inbox.unfinished_tasks,0)

    def test_probe(self):
        self.assertEqual(len(set(t[-1] for t in tasks())),64)
        self.assertFalse(proceed([1],[1]))
        self.assertFalse(proceed([1],[2]*16))
        self.assertTrue(proceed([1],[2]*15))
        pieces = {0:(False,b"a"),1:(False,b"\n"),2:(True,b"")}
        self.assertEqual(decode([0,1],pieces),b"a\n")
        for ids in ([0],[1,2],[2,0],[True],[]):
            with self.assertRaises(ValueError):
                decode(ids,pieces)
        row = dict(ids=[[0,1],[0,1]],line="610a",accepted=False)
        lines = [b"a\n"]*2
        self.assertFalse(validate(row,"selective",lines,["wrong"]*2))
        with self.assertRaises(ValueError):
            validate(row,"full",lines,["wrong"]*2)
        with self.assertRaises(ValueError):
            validate(dict(row,accepted=True),"selective",lines,["wrong"]*2)
