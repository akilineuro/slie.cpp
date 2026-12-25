from types import SimpleNamespace
import unittest

from experiments import live_down as trial


class Simulated:
    def __init__(self):
        self.admitted = 0
        self.step = 0
        self.reserved = 64
        self.duplicate = False

    def submit(self,text,count):
        self.admitted += 1
        return self.admitted

    def tick(self):
        self.step += 1
        events = [SimpleNamespace(id=i, token=self.step, piece=b"x",
                                  finish="length" if self.step==8 else None)
                  for i in range(1,self.admitted+1)]
        if self.duplicate and self.step==8:
            events.append(events[0])
        return events

    def stats(self):
        return dict(active=self.admitted if self.step<8 else 0,queued=0,
                    reserved=self.reserved,resident=64,version=trial.q.BASE,canary=False)


class LiveDown(unittest.TestCase):
    def test_wave(self):
        d = Simulated()
        admitted = []
        rows,timing = trial.wave(d,lambda:admitted.append(d.step))
        self.assertEqual(admitted,[1])
        self.assertEqual(len(rows),trial.CLIENTS)
        for row in rows:
            self.assertEqual([x[0] for x in row],list(range(1,9)))
        self.assertEqual(len(timing["first"]),trial.CLIENTS)
        self.assertEqual(len(timing["finish"]),trial.CLIENTS)

    def test_failed_wave(self):
        for key,value in (("reserved",128),("duplicate",True)):
            d = Simulated()
            setattr(d,key,value)
            with self.assertRaises(RuntimeError):
                trial.wave(d)

    def test_percentiles(self):
        times = list(range(1,trial.CLIENTS+1))
        row = dict(first=times,finish=[2*t for t in times],elapsed=48)
        values = trial.summary([row,row])
        self.assertEqual(values["first_p95_ms"],23000)
        self.assertEqual(values["finish_p95_ms"],46000)
        self.assertEqual(values["requests_s"],.5)
        with self.assertRaises(ValueError):
            trial.summary([])
        for bad in (dict(first=times[:-1]),dict(finish=[0]*24),dict(elapsed=float("nan")),
                    dict(elapsed=47)):
            with self.assertRaises(ValueError):
                trial.summary([row|bad])

    def test_traffic_audit(self):
        from experiments.audit_live_down import audit
        digest = "12"*32
        wave = dict(first=[.1]*24,finish=[.25]*24,elapsed=.5)
        samples = dict(before=[wave]*16,during=[wave],after=[wave]*8)
        report = {k:trial.summary(v) for k,v in samples.items()}
        report.update(threads=1,excluded_waves=1,fit_seconds=1,digest=digest)
        data = dict(version="0"*64,remaining=64,peak_active=24,cache_hits=27*24*64,
                    all_requests=27*24,samples=[samples],reports=[report])
        self.assertEqual(audit(data,digest)["during"],24)
        for bad in (dict(cache_hits=0),dict(samples=[]),dict(peak_active=25)):
            with self.assertRaises(ValueError):
                audit(data|bad,digest)
        for bad in (dict(fit_seconds=.1),dict(digest="ba"*32),
                    dict(during=report["during"]|dict(finish_p95_ms=0))):
            with self.assertRaises(ValueError):
                audit(data|dict(reports=[report|bad]),digest)
