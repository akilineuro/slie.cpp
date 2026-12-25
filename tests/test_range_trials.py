import json
import unittest

from experiments import chat_mixed as chat, range_repair as first, range_sequence as second
from experiments.audit_ranges import audit_stream, score
from experiments.audit_range_sequence import results, judge


def example(c, ok):
    i,n,h = c
    return dict(start=i,length=n,hit=h,finish="stop",ok=ok,
                text=str(list(range(i,i+n))) if ok else "[]")


def fixture():
    def record(i,h):
        count = 9 if i in first.TRAIN else 8
        return dict(case=i,hit=h,text=str(list(range(i,i+count))),correct=count==8,finish="stop",
                    tokens=30,prompt=81,lag=.01,first=.02,done=.5,gap=.07)
    refs = [record(i,h) for i in range(16) for h in (True,False)]
    rows = [dict(record(i,h),changed=False,gain=False,loss=False) for i,h in chat.workload(64)]
    report = dict(rows=rows,elapsed=8.,responses_s=8.,stats=chat.summarize(rows),
                  hits=chat.summarize([r for r in rows if r["hit"]]),
                  misses=chat.summarize([r for r in rows if not r["hit"]]),
                  windows=[chat.summarize(rows[:32]),chat.summarize(rows[32:])])
    return [dict(requests=64,group=4,rate=8,reference=refs),
            *(dict(report,tiled=t) for t in (False,True,True,False))]


class RangeTrial(unittest.TestCase):
    def test_strict_oracle(self):
        self.assertTrue(chat.correct(0,"[0,1,2,3,4,5,6,7]"))
        for text in ("[false,1,2,3,4,5,6,7]", "[0.0,1,2,3,4,5,6,7]",
                     "[0,1,2,3,4,5,6,7,8]", "[0,1,2,3,4,5,6]", "list(range(8))", "[] extra"):
            self.assertFalse(chat.correct(0,text))
        self.assertTrue(chat.correct(3,"[3,4]",2))

    def test_rotation_and_split(self):
        schedule = chat.workload(64)
        self.assertEqual(len(schedule),64)
        for i in range(16):
            self.assertEqual(schedule.count((i,True)),3)
            self.assertEqual(schedule.count((i,False)),1)
        cases = first.cases()+second.fresh()
        self.assertEqual(len({first.prompt(*c) for c in cases}),128)
        self.assertEqual(len(first.cases()),80)

    def test_reject_incomplete_or_changed_measurements(self):
        raw = json.dumps(fixture())
        audit_stream(json.loads(raw))
        for edit in (lambda r:r["rows"].pop(),lambda r:r["rows"][0].update(correct=False),
                     lambda r:r["rows"][3].update(hit=True),lambda r:r["rows"][2].update(gap=1.),
                     lambda r:r["stats"].update(correct=64),lambda r:r.update(tiled=True),
                     lambda r:r["rows"][1].update(changed=True),lambda r:r.update(elapsed=.5),
                     lambda r:r["windows"][0].update(lost=7)):
            lines = json.loads(raw)
            edit(lines[1])
            with self.assertRaises(ValueError):
                audit_stream(lines)

    def test_repairs_do_not_offset_regressions(self):
        fixtures = first.cases()
        base = [example(c,c[0] not in first.TRAIN and c[0]<16 and c[1]!=9) for c in fixtures]
        candidate = [example(c,True) for c in fixtures]
        self.assertTrue(score(base,candidate)["passed"])
        candidate[0] = example(fixtures[0],False)
        self.assertFalse(score(base,candidate)["passed"])
        with self.assertRaises(ValueError):
            score(base,candidate[:-1])
        candidate[0]["ok"] = True
        with self.assertRaises(ValueError):
            results(candidate,fixtures)

    def test_union_and_transfer(self):
        train = {(i,8,True) for i in first.TRAIN}
        prior = {(7,9,True)}
        other = {(8,9,True)}
        history = train|prior|other
        fresh = {(4,6,True)}
        new = {(32,8,True),(3,10,True)}
        self.assertTrue(judge(prior,other,history,fresh,fresh|new)["passed"])
        for lost in history:
            self.assertFalse(judge(prior,other,history-{lost},fresh,fresh|new)["passed"])
        for lost in fresh|new:
            self.assertFalse(judge(prior,other,history,fresh,(fresh|new)-{lost})["passed"])
