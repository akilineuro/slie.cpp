import unittest

from experiments.audit_chat_rollout import audit


def record():
    base = [[1,2,3] for _ in range(24)]
    adapted = [[4,5,6] for _ in range(24)]
    rows = []
    for i in range(27):
        trial = i%2==0 if i<24 else i!=26
        task = i if i<24 else i%2
        count = 1 if i==24 else 8
        rows.append(dict(task=task,key=i,count=count,head="adapted" if trial else "base",
                         submitted_tick=0 if i<24 else 1 if i==24 else 2,
                         tokens=(adapted if trial else base)[task][:count]))
    trace = []
    for i,(events,active,queued) in enumerate([(range(24),24,0),(range(25),24,0),
                                               ([*range(24),25],1,1),([25,26],2,0),
                                               ([25,26],1,0),([26],0,0)]):
        slots = 512+64*active
        trace.append(dict(since_start=i+1,seconds=0.5,events=len(events),emitted=list(events),active=active,queued=queued,
                          version=("a" if i==1 else "0")*64,resident=slots,reserved=slots))
    return dict(length=512,submission_s=0.1,all_first_s=1,total_s=6,matched=27,hits=27*512,base=base,adapted=adapted,requests=rows,
                adapter="a"*64,trace=trace,capacity=2112,peak_slots=2048)


class ChatAudit(unittest.TestCase):
    def test_valid(self):
        audit(record())

    def test_detect_invalid_traces(self):
        for corrupt in (
            lambda r: r["requests"][25].update(tokens=[1,2,3]),
            lambda r: r["requests"][26].update(submitted_tick=1),
            lambda r: r["trace"][0]["emitted"].__setitem__(1,0),
            lambda r: r["trace"][1].update(version="0"*64),
            lambda r: r["trace"][2].update(queued=0),
            lambda r: r["trace"][-1].update(reserved=576),
            lambda r: r.update(hits=0),
            lambda r: r.update(all_first_s=2),
            lambda r: r["trace"][1].update(seconds=2),
            lambda r: r["trace"][2].update(since_start=float("nan")),
            lambda r: r["trace"][0].update(emitted=list(range(23)),events=23),
            lambda r: r["trace"][-1].update(active=1,queued=-1),
        ):
            data = record()
            corrupt(data)
            with self.assertRaises(ValueError):
                audit(data)
