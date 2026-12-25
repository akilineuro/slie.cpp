import json
from pathlib import Path
import sys
import tempfile
import unittest

from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.research_feed import LIMIT, snapshot
from slie_cpp.server import create_app


class Engine:
    def stats(self):
        return dict(active=0)


class ResearchFeed(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"summary"
        self.row = dict(adapter="a"*64,parent="b"*64,rank=28,steps=24,targets=27,protected=894,
                        initial=2.0,final=1.2,seconds=100,gate=False,secret="private",
                        panels=dict(fresh=dict(total=10,before=5,gains=3,losses=1,raw="private"),
                                    private="private"))

    def write(self, **kwargs):
        self.path.write_text(json.dumps(dict(candidates=[dict(self.row,**kwargs)],log="private")))

    def test_reject_bad_values(self):
        for fields in (dict(steps=True),dict(initial=float("nan")),dict(final=float("inf")),
                       dict(parent="<script>"),dict(gate=1),dict(panels={}),
                       dict(panels=dict(fresh=dict(total=10,before=6,gains=5,losses=1)))):
            with self.subTest(fields=fields):
                self.write(**fields)
                self.assertIsNone(snapshot(self.path))

    def test_training_variants(self):
        for variant,seed in (("opening",0),("continuation",4294967295),("prefix",101)):
            self.write(variant=variant,seed=seed)
            result = snapshot(self.path)["candidates"][0]
            self.assertEqual((result["variant"],result["seed"]),(variant,seed))
        for seed in (True, -1, "private", 4294967296, 1.5):
            self.write(seed=seed)
            self.assertIsNone(snapshot(self.path))
        self.write(variant="private")
        self.assertNotIn("variant",snapshot(self.path)["candidates"][0])

    def test_correction_cohort(self):
        counts = dict(sum=0,difference=0,one_add=7,one_sub=2,decisions=9,repaired=4)
        panels = dict(scope_train=dict(total=64,before=8,gains=7,losses=0,parent_both=0,
                                       whole=0,term=15,both=0,swaps=10,unsupported=0))
        self.write(variant="distilled",targets=9,corrections=dict(counts,trace="private"),panels=panels)
        self.assertEqual(snapshot(self.path)["candidates"][0]["corrections"],counts)
        for bad in (dict(sum=1),dict(one_add=-1),dict(decisions=10),dict(repaired=8),dict(sum=True)):
            self.write(targets=9,corrections=dict(counts,**bad),panels=panels)
            self.assertIsNone(snapshot(self.path))
        self.write(targets=9,corrections=counts)
        self.assertIsNone(snapshot(self.path))

    def test_teacher_scores(self):
        scores = dict(tokens=115,openings=16,hits=102,opening_hits=9,nll=.6,opening_nll=1.2)
        self.write(teacher=dict(scores,example="private"))
        self.assertEqual(snapshot(self.path)["candidates"][0]["teacher"],scores)
        for fields in (dict(tokens=0),dict(openings=0),dict(openings=116),dict(hits=115),
                       dict(opening_hits=17),dict(hits=8),dict(nll=-1),dict(opening_nll=6),
                       dict(nll=float("nan")),dict(hits=True)):
            self.write(teacher=dict(scores,**fields))
            self.assertIsNone(snapshot(self.path))

    def test_scope_counts(self):
        panel = dict(total=8,before=4,gains=2,losses=1,parent_both=0,whole=3,term=2,
                     both=1,swaps=2,unsupported=1)
        self.write(variant="paired",panels={"scope_free":dict(panel,secret="private")})
        row = snapshot(self.path)["candidates"][0]
        self.assertEqual(row["panels"]["scope_free"],panel)
        self.assertEqual(row["variant"],"paired")
        for change in (dict(total=9),dict(both=0),dict(both=3),dict(whole=4),
                       dict(parent_both=3),dict(swaps=3),dict(unsupported=True)):
            self.write(panels={"scope_free":dict(panel,**change)})
            self.assertIsNone(snapshot(self.path))

    def test_retry(self):
        retry = dict(extra=4,unsupported=1,repaired=3,processed=150)
        self.write(variant="repeat",retry=dict(retry,secret="private"))
        self.assertEqual(snapshot(self.path)["candidates"][0]["retry"],retry)
        for change in (dict(extra=5),dict(repaired=4),dict(processed=False)):
            self.write(retry=dict(retry,**change))
            self.assertIsNone(snapshot(self.path))

    def test_bounded_input(self):
        for raw in (b"{",b" "*LIMIT+b"{}",b'{"candidates":[]}',json.dumps(dict(candidates=[self.row]*33)).encode()):
            self.path.write_bytes(raw)
            self.assertIsNone(snapshot(self.path))
        self.write()
        link = self.path.with_suffix(".link")
        link.symlink_to(self.path)
        self.assertIsNone(snapshot(link))

    async def test_optional_and_live(self):
        with self.assertRaises(ValueError):
            create_app(Engine(),research=self.path)
        async with TestClient(TestServer(create_app(Engine(),dashboard=True,research=self.path))) as client:
            async def sample():
                return await (await client.get("/dashboard/data")).json()
            self.assertIsNone((await sample())["research"])
            self.write()
            import asyncio
            for _ in range(30):
                await asyncio.sleep(.1)
                data = await sample()
                if data["research"]:
                    break
            self.assertNotIn("private",json.dumps(data))
            row = data["research"]["candidates"][0]
            self.assertIs(row["gate"],False)
            self.assertEqual(row["panels"]["fresh"]["gains"],3)
