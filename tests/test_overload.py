import asyncio
import sys
import unittest
from pathlib import Path
from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_overload import BANK, offers, validate, reconcile, phase_result
from slie_cpp import BusyError
from slie_cpp.server import DISPATCH, ROUTER, Job, _worker_app


class Full:
    reason = "request queue full"

    def stats(self):
        return dict(reserved=0)

    def submit(self, **args):
        raise BusyError(self.reason)


class Refusals(unittest.IsolatedAsyncioTestCase):
    async def test_reasons(self):
        engine = Full()
        app = _worker_app([engine],"qwen",1)
        async with TestClient(TestServer(app)) as client:
            async def post(model="qwen"):
                return await client.post("/v1/completions",json=dict(model=model,prompt="x",max_tokens=1))
            self.assertEqual((await post("unknown")).status,404)
            for reason in ("request queue full","pending token budget full","other"):
                engine.reason = reason
                reply = await post()
                self.assertEqual(reply.status,429)
                self.assertEqual((await reply.json())["error"]["type"],"rate_limit_error")
            metrics = await (await client.get("/metrics")).json()
            self.assertEqual(metrics["accepted"],0)
            self.assertEqual(metrics["rejected"],3)
            for key in ("queue","pending","other"):
                self.assertEqual(metrics["rejected_"+key],1)

    async def test_dispatch(self):
        for n in (1,2):
            app = _worker_app([Full() for _ in range(n)],"qwen",1)
            async with TestClient(TestServer(app)) as client:
                workers = [app[DISPATCH]] if n==1 else app[ROUTER].workers
                for worker in workers:
                    job = Job({},asyncio.get_running_loop().create_future())
                    job.events.put_nowait(None)
                    worker.jobs.add(job)
                try:
                    reply = await client.post("/v1/completions",json=dict(model="qwen",prompt="x",max_tokens=1))
                    self.assertEqual(reply.status,429)
                    metrics = await (await client.get("/metrics")).json()
                    self.assertEqual(metrics["rejected"],1)
                    self.assertEqual(metrics["rejected_dispatch"],1)
                    snapshots = [metrics] if n==1 else metrics["workers"]
                    self.assertEqual(len(snapshots),n)
                    for snapshot in snapshots:
                        self.assertEqual(snapshot["http_jobs"],1)
                        self.assertEqual(snapshot["buffered_events"],1)
                finally:
                    for worker in workers:
                        worker.jobs.clear()


class Accounting(unittest.TestCase):
    def test_schedule(self):
        refs=[dict(id=i,status=200,digest="a",count=1,cached=0 if i%2 else 64,prompt_tokens=70,
                   lag=0,elapsed=.2,first=.1,visible=[.1]) for i in range(BANK)]
        rows=[dict(refs[i],phase=p,offset=t,index=j)
              for j,p,t,i in offers()]
        validate(rows,refs)
        with self.assertRaises(ValueError):
            validate(rows[:-1],refs)
        for change in (dict(index=1),dict(digest="b"),dict(visible=[.3]),dict(status=500),dict(status=429)):
            with self.assertRaises(ValueError):
                validate([dict(rows[0],**change),*rows[1:]],refs)

    def test_refusal_denominator(self):
        result=phase_result([dict(status=429,lag=0,elapsed=.001),
                             dict(id=0,status=200,lag=0,first=.1,elapsed=.2)],
                            dict(first_ms=500,complete_ms=1000),1)
        self.assertEqual(result["timely_pct"],50)
        self.assertEqual(result["long_admitted"],1)
        self.assertEqual(result["complete_ms"],200)
        s=dict(healthy=True,accepted=0,rejected=0,rejected_queue=0,rejected_dispatch=0,
               rejected_pending=0,rejected_other=0,cancelled=0,processed=0,hits=0,active=0,
               peak_active=0,queued=0,resident=64,reserved=64,capacity=4096,pending_prefill=0)
        after=dict(s,rejected=1,rejected_dispatch=1)
        reconcile([dict(status=429)],s,after,[],4)
        for bad in (s,dict(after,rejected_queue=1),dict(after,reserved=65)):
            with self.assertRaises(ValueError):
                reconcile([dict(status=429)],s,bad,[],4)


class ReservationCLI(unittest.TestCase):
    def test_worker_options(self):
        from unittest.mock import patch
        from slie_cpp.server import main
        import io
        for options in (["--queue","0"],["--pending-limit","255"],["--last-slot-min","-1"],
                        ["--last-slot-min",str(2**32)],["--pending-limit","512"]):
            with patch.object(sys,"argv",["server","unused","--last-slot-min","256",*options]), \
                 patch("slie_cpp.server.local_engines",side_effect=ValueError("stop before loading")) as factory, \
                 patch("sys.stderr",new_callable=io.StringIO),self.assertRaises(SystemExit):
                main()
            if options[-1]=="512":
                self.assertEqual(factory.call_args.kwargs["last_slot_min"],256)
                self.assertEqual(factory.call_args.kwargs["pending_limit"],512)
            else:
                factory.assert_not_called()
