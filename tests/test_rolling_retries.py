from contextlib import closing
from types import SimpleNamespace
from unittest import TestCase

from experiments.audit_rolling import clocks
from slie_cpp.retries import first_lines


class Engine:
    def __init__(self):
        self.pending = {}
        self.submitted = []
        self.ticks = 0

    def stats(self):
        return {"active":len(self.pending),"queued":0}

    def _submit(self,slot,text,limit):
        if text=="reject":
            raise ValueError("submission failed")
        self.submitted.append((self.ticks,slot,text))
        key = len(self.submitted)
        self.pending[key] = [text.encode(),0,limit]
        return key

    def tick(self):
        self.ticks += 1
        events = []
        for key,(data,i,limit) in list(self.pending.items()):
            piece = data[i:i+1]
            finish = "length" if i+1==limit else "stop" if not piece else None
            if finish:
                del self.pending[key]
            else:
                self.pending[key][1] += 1
            events.append(SimpleNamespace(id=key,piece=piece,token=i,generated=i+1,finish=finish,
                                          prompt_tokens=len(data),cached_tokens=0))
        return events

    def cancel(self,key):
        return self.pending.pop(key,None) is not None


def verdict(index,line):
    return {b"a\n":"fail",b"b\n":"pass"}.get(line,"unknown")


class Rolling(TestCase):
    def test_initial_version(self):
        e = Engine()
        row, = first_lines(e,["a\n"],width=1,initial_version=3,verify=verdict,
                           alternative=lambda i:(5,"b\n"))
        self.assertEqual([x[1] for x in e.submitted],[3,5])
        self.assertTrue(row.accepted)
        for bad in (True,-1,2**64,1.0,None):
            with self.assertRaises(ValueError):
                list(first_lines(e,[],width=1,initial_version=bad))


    def test_retry_overtakes_slow_sibling(self):
        engine = Engine()
        rows = list(first_lines(engine,["long input\n","a\n","b\n"],width=2,verify=verdict,
                                alternative=lambda _: (9,"b\n")))
        self.assertEqual([r.index for r in rows],[1,2,0])
        self.assertTrue(rows[0].accepted)
        self.assertEqual(rows[0].line,b"b\n")
        self.assertEqual(rows[0].initial.raw,b"a\n")
        self.assertEqual(engine.submitted[2:],[(2,9,"b\n"),(4,0,"b\n")])
        self.assertFalse(engine.pending)

    def test_refill_threshold(self):
        for refill,when in ((1,2),(2,3),(3,6)):
            engine = Engine()
            rows = list(first_lines(engine,["a\n","aa\n","aaaaa\n","b\n"],width=3,refill=refill))
            self.assertEqual(engine.submitted[-1][0],when)
            self.assertEqual(rows[0].index,0)
            self.assertEqual(len(rows),4)
        for invalid in (True,0,-1,None,4):
            with self.assertRaises(ValueError):
                list(first_lines(Engine(),[],width=3,refill=invalid))

    def test_one_retry_limit_and_duplicates(self):
        engine = Engine()
        rows = list(first_lines(engine,["a\n"]*4,width=2,verify=verdict,
                    alternative=lambda i: [None,(3,"a\n"),(3,"?\n"),(3,"b")][i]))
        self.assertEqual(sorted(r.index for r in rows),list(range(4)))
        self.assertTrue(all(r.line==b"a\n" and not r.accepted for r in rows))
        self.assertEqual(len(engine.submitted),7)

    def test_early_close_is_bounded(self):
        engine = Engine()
        with closing(first_lines(engine,("b\n" if i==0 else "slow\n" for i in range(10000)),width=2)) as rows:
            self.assertEqual(next(rows).index,0)
            self.assertEqual(len(engine.submitted),2)
            self.assertEqual(len(engine.pending),1)
        self.assertFalse(engine.pending)

    def test_failures_drain_owned_requests(self):
        for fn in (lambda _: (0,"reject"),lambda _: 1/0):
            engine = Engine()
            with self.assertRaises((ValueError,ZeroDivisionError)):
                list(first_lines(engine,["slow\n","a\n"],width=2,verify=verdict,alternative=fn))
            self.assertFalse(engine.pending)
        with self.assertRaises(ValueError):
            list(first_lines(engine,["slow\n","reject"],width=2))
        self.assertFalse(engine.pending)
        with self.assertRaises(ValueError):
            list(first_lines(engine,["a\n","slow\n"],width=2,verify=lambda i,b:"typo",alternative=lambda _:None))
        self.assertFalse(engine.pending)

    def test_foreign_work(self):
        engine = Engine()
        key = engine._submit(0,"foreign",2)
        with self.assertRaises(ValueError):
            list(first_lines(engine,["b\n"],width=1))
        self.assertTrue(engine.cancel(key))
        for options in (dict(width=0),dict(width=True),dict(width=1,max_tokens=0),dict(width=1,verify=verdict)):
            with self.assertRaises(ValueError):
                list(first_lines(engine,[],**options))

    def test_refill_does_not_delay_retry(self):
        engine = Engine()
        rows = list(first_lines(engine,["a\n","aaaaa\n","b\n"],width=2,refill=2,
                                verify=verdict,alternative=lambda _: (1,"b\n")))
        self.assertEqual(engine.submitted[2:],[(2,1,"b\n"),(6,0,"b\n")])
        self.assertTrue(rows[0].accepted)

    def test_reject_early_admission(self):
        def row(a,b):
            return dict(admitted=a,ready=b,initial=dict(start=a,end=b),retry=None)
        rows = {"a":row(1,2),"b":row(1,4),"c":row(3,5)}
        clocks(rows,list(rows),2,6,"rolling")
        with self.assertRaises(ValueError):
            clocks(rows,list(rows),2,6,"pair")

    def test_width_and_clock_checks(self):
        row = dict(admitted=1,ready=2,initial=dict(start=1,end=2),retry=None)
        with self.assertRaises(ValueError):
            clocks({"a":row,"b":row},["a","b"],1,3,"rolling")
        with self.assertRaises(ValueError):
            clocks({"a":dict(row,retry=dict(start=1,end=2))},["a"],1,3,"rolling")
        with self.assertRaises(ValueError):
            clocks({"a":row,"b":dict(row,ready=3)},["a","b"],2,3,"barrier")


class LiveQueue(TestCase):
    def test_empty_input_does_not_block_active(self):
        from queue import Queue
        class TrackedQueue(Queue):
            def get(self,block=True,timeout=None):
                if block and self.empty():
                    raise AssertionError("must tick before waiting for input")
                return super().get(block,timeout)
        inbox = TrackedQueue(2)
        inbox.put("a\n")
        engine = Engine()
        with closing(first_lines(engine,inbox,width=4)) as it:
            self.assertEqual(next(it).line,b"a\n")
            self.assertEqual(inbox.unfinished_tasks,0)
            inbox.put("b\n")
            inbox.put(None)
            self.assertEqual(next(it).index,1)
            self.assertEqual(list(it),[])
        self.assertEqual(inbox.unfinished_tasks,0)

    def test_cancel_keeps_unread(self):
        from queue import Queue
        inbox = Queue()
        for text in ("a\n","slow\n","unread\n",None):
            inbox.put(text)
        engine = Engine()
        with closing(first_lines(engine,inbox,width=2)) as it:
            self.assertEqual(next(it).index,0)
        self.assertFalse(engine.pending)
        self.assertEqual(inbox.unfinished_tasks,2)
        rows = list(first_lines(engine,inbox,width=3))
        self.assertEqual([r.line for r in rows],[b"unread\n"])
        self.assertEqual(inbox.unfinished_tasks,0)

    def test_simultaneous_completions_and_retries(self):
        from queue import Queue
        for refill in (1,2):
            inbox = Queue()
            for text in ("a\n","b\n","a\n",None):
                inbox.put(text)
            output = list(first_lines(Engine(),inbox,width=2,refill=refill,
                                       verify=verdict,alternative=lambda i:(1,"b\n")))
            self.assertEqual(sorted(r.index for r in output if r.accepted),[0,2])
            self.assertEqual(inbox.unfinished_tasks,0)

    def test_exception_during_delivery(self):
        from queue import Queue
        for text in ("reject","b\n"):
            inbox = Queue()
            for p in ("a\n",text):
                inbox.put(p)
            def check(i,line):
                if i==1:
                    raise ValueError("fixture error")
                return "pass"
            engine = Engine()
            with self.assertRaises(ValueError):
                list(first_lines(engine,inbox,width=2,verify=check,alternative=lambda i:None))
            self.assertEqual(inbox.unfinished_tasks,0)
            self.assertFalse(engine.pending)

    def test_clock_validation(self):
        from experiments.audit_retry_arrivals import timings
        e = dict(ms=300,rate=10,rows=dict(
            a=dict(arrival=1,depth=1,admitted=120,ready=140),
            b=dict(arrival=101,depth=2,admitted=140,ready=180)))
        values = timings(e,["a","b"])
        self.assertEqual(values[1],dict(lag=1,depth=2,wait=39,service=40,total=79,scheduled=80))
        for key,value in (("arrival",99),("arrival",145),("depth",3),("ready",400)):
            with self.assertRaises(ValueError):
                timings(dict(e,rows=dict(e["rows"],b=dict(e["rows"]["b"],**{key:value}))),["a","b"])

    def test_temporary_expansion_and_return(self):
        from queue import Queue
        inbox = Queue(10)
        engine = Engine()
        # The first wave exceeds the normal window by two. A later wave
        # exceeds it by only one, so it stays at the normal width.
        for _ in range(6):
            inbox.put("a\n")
        with closing(first_lines(engine,inbox,width=4,burst_width=6)) as it:
            self.assertEqual(next(it).index,0)
            self.assertEqual(len(engine.submitted),6)
            for _ in range(5):
                next(it)
            for _ in range(5):
                inbox.put("b\n")
            self.assertEqual(next(it).index,6)
            self.assertEqual(len(engine.submitted),10)
            inbox.put(None)
            self.assertEqual(len(list(it)),4)
        self.assertEqual(inbox.unfinished_tasks,0)

    def test_invalid_expansion(self):
        from queue import Queue
        for prompts,burst,refill in (([],8,1),(Queue(),4,1),(Queue(),False,1),(Queue(),8,4)):
            with self.assertRaises(ValueError):
                list(first_lines(Engine(),prompts,width=4,refill=refill,burst_width=burst))


class SamplingEngine(Engine):
    def __init__(self):
        super().__init__()
        self.options=[]

    def _submit(self,slot,text,limit,**options):
        self.options.append(options)
        return super()._submit(slot,text,limit)


class Plans(TestCase):
    def test_first_pass_stops_and_records_attempts(self):
        from slie_cpp.retries import Retry,RetryPlan
        e=SamplingEngine()
        plan=RetryPlan((Retry(0,"?\n"),Retry(8,"b\n",.75,43),Retry(9,"reject")))
        row,=first_lines(e,["a\n"],width=1,verify=verdict,alternative=lambda i:plan)
        self.assertTrue(row.accepted)
        self.assertEqual(row.line,b"b\n")
        self.assertEqual([a.raw for a in row.attempts],[b"a\n",b"?\n",b"b\n"])
        self.assertEqual(e.options,[{},dict(temperature=0,seed=42),dict(temperature=.75,seed=43)])
        self.assertEqual([slot for _,slot,_ in e.submitted],[0,0,8])
        self.assertFalse(e.pending)

    def test_exhaustion_and_abstention(self):
        from slie_cpp.retries import Retry,RetryPlan
        calls=[]
        def plan(i):
            calls.append(i)
            return RetryPlan((Retry(2,"?\n"),Retry(0,"b")) if i==0 else ())
        rows=sorted(first_lines(SamplingEngine(),["a\n","b\n","?\n","a","a\n"],
                                width=3,verify=verdict,alternative=plan),key=lambda x:x.index)
        self.assertEqual(sorted(calls),[0,4])
        self.assertEqual([r.line for r in rows],[b"a\n",b"b\n",b"?\n",b"a",b"a\n"])
        self.assertEqual([len(r.attempts) for r in rows],[3,1,1,1,1])
        self.assertFalse(any(r.accepted for r in rows))

    def test_failure_during_second_retry_drains_queue(self):
        from slie_cpp.retries import Retry,RetryPlan
        from queue import Queue
        e=SamplingEngine()
        inbox=Queue()
        for text in ("a\n","a very long sibling\n"):
            inbox.put(text)
        plan=RetryPlan((Retry(0,"a\n"),Retry(1,"reject")))
        with self.assertRaisesRegex(ValueError,"submission failed"):
            list(first_lines(e,inbox,width=2,verify=verdict,alternative=lambda i:plan))
        self.assertFalse(e.pending)
        self.assertEqual(inbox.unfinished_tasks,0)

    def test_invalid_plans(self):
        from slie_cpp.retries import Retry,RetryPlan
        for args in ((True,"x"),(-1,"x"),(0,""),(0,None),(0,"x",True),(0,"x",float("nan")),
                     (0,"x",float("inf")),(0,"x",-1),(0,"x",1,True),(0,"x",1,2**64)):
            with self.assertRaises(ValueError):
                Retry(*args)
        for options in ([Retry(0,"x")],(None,),iter(())):
            with self.assertRaises(ValueError):
                RetryPlan(options)


class PrivateReuse(TestCase):
    def test_opt_in_and_fallback(self):
        class Resident(Engine):
            calls = 0
            def _retry_prompt(self,key,slot):
                self.calls += 1
                if slot!=9:
                    return False
                self.pending[key] = [b"b\n",0,16]
                return True
        for prompt,slot,enabled,calls,submits,accepted in (
                ("a\n",9,True,1,1,True),("a\n",8,True,1,2,False),
                ("b\n",9,True,0,2,True),("a\n",9,False,0,2,False)):
            e = Resident()
            row, = first_lines(e,["a\n"],width=1,verify=verdict,
                    alternative=lambda i:(slot,prompt),reuse_prompt=enabled)
            self.assertEqual((e.calls,len(e.submitted),row.accepted),(calls,submits,accepted))
            self.assertFalse(e.pending)

    def test_callback_error_cancels_retained_request(self):
        e = Engine()
        def fail(i):
            raise LookupError("stop")
        with self.assertRaises(LookupError):
            list(first_lines(e,["a\n","long\n"],width=2,verify=verdict,
                             alternative=fail,reuse_prompt=True))
        self.assertFalse(e.pending)
        with self.assertRaises(ValueError):
            list(first_lines(e,[],width=1,reuse_prompt=1))

    def test_page_fallback_without_native_support(self):
        from threading import Lock
        engine = Engine()
        engine._lock = Lock()
        engine._lib = object()
        row, = first_lines(engine,["a\n"],width=1,verify=verdict,initial_version=1,
                           alternative=lambda i:(2,"a\n"),reuse_prompt=True,replay_final_page=True)
        self.assertFalse(row.accepted)
        self.assertEqual([s[1] for s in engine.submitted],[1,2])
        for flags in (dict(replay_final_page=True),dict(reuse_prompt=True,replay_final_page=1)):
            with self.assertRaises(ValueError):
                list(first_lines(engine,[],width=1,**flags))
