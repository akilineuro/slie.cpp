"""Check monitor control paths that require precise event or clock ordering."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Event
from slie_cpp.deployment import BASE, Candidate, Deployment, Evidence, QualityProbe, Repair


class MonitorTest(unittest.TestCase):
    def setUp(self):
        self.engine = Mock()
        self.engine.repair_bytes.return_value = b"fixture"
        self.engine.stats.return_value = {}
        self.engine._stage.return_value = 3
        self.engine._submit.side_effect = iter(range(1, 20))
        self.probe = QualityProbe("known", 2, b"ab")
        self.d = Deployment(self.engine, "test", quality_probes=[self.probe], mode="auto",
                            min_canaries=1, quality_every=1)
        self.expiry = 4_000_000_000
        repair = Repair("test", self.expiry, 1, (1, 2), True, True, True, True)
        key = self.d.collect(repair)
        self.c = Candidate(Path("mock"), "a"*64, BASE, "test", 0, (key,))
        self.d._issued[self.c.digest] = self.c
        self.e = Evidence(self.c.digest, BASE, "test", self.expiry, 6, 2, .1, 10, 0, 0.,
                          10., 1024, True, True, 2, 1, 0, 0)
        self.d.stage(self.c, self.e)

    def test_constraints(self):
        for params in [("", 1, b"a"), ("x", True, b"a"), ("x", 257, b"a"),
                       ("x", 2, "a"), ("x", 1, b""), ("x"*65537, 1, b"a")]:
            with self.assertRaises(ValueError):
                QualityProbe(*params)
        for opts in [dict(quality_every=False), dict(quality_every=0),
                     dict(quality_probes=[self.probe]*2), dict(quality_probes=["oops"])]:
            with self.assertRaises(ValueError):
                Deployment(self.engine, "test", **opts)

    def test_short_finish(self):
        self.engine.tick.return_value = [Event(1,b"a",5,1,1,"stop")]
        self.assertEqual(self.d.tick(), [])
        self.assertEqual(self.d.stats()["quality_failed"], 1)
        self.assertFalse(self.d.stats()["canary"])
        self.engine._retire.assert_called_once_with(3)

    def test_invalid_admission(self):
        self.engine._submit.side_effect = ValueError("out of capacity")
        self.engine.tick.return_value = []
        self.assertEqual(self.d.tick(), [])
        self.assertEqual(self.d.stats()["rollbacks"], 1)
        self.assertFalse(self.d.stats()["quality_pending"])

    def test_shutdown_restart(self):
        self.engine.tick.return_value = [Event(1,b"a",5,1,1,None)]
        self.assertEqual(self.d.tick(), [])
        self.d._suspend_quality_checks()
        self.engine.cancel.assert_called_once_with(1)
        self.assertTrue(self.d.stats()["quality_pending"])
        self.engine.tick.return_value = [Event(2,b"ab",5,1,1,"length")]
        self.assertEqual(self.d.tick(), [])
        self.assertTrue(self.d.stats()["canary"])
        self.assertEqual(self.d.stats()["version"], BASE)

    def test_expiry_while_dispatching(self):
        clock = [self.expiry-1]
        def dispatch():
            clock[0] += 2
            return [Event(1,b"ab",5,1,1,"length")]
        self.engine.tick.side_effect = dispatch
        with patch("slie_cpp.deployment.time.time", side_effect=lambda: clock[0]):
            self.assertEqual(self.d.tick(), [])
        self.assertFalse(self.d.stats()["quality_pending"])
        self.assertFalse(self.d.stats()["canary"])
        self.assertEqual(self.d.stats()["quality_passed"], 0)

    def test_private_inference_error(self):
        self.engine.tick.side_effect = RuntimeError("device error")
        with self.assertRaises(RuntimeError):
            self.d.tick()
        self.assertEqual(self.d.stats()["rollbacks"], 1)
        self.assertFalse(self.d.stats()["quality_pending"])

    def test_revocation_cancels_private_work(self):
        self.engine.tick.return_value = []
        self.d.tick()
        self.d.forget(self.c.sources[0])
        self.engine.cancel.assert_called_once_with(1)
        self.assertFalse(self.d.stats()["quality_pending"])
        self.assertFalse(self.d.stats()["canary"])

    def test_extra_line_feeds_only_after_complete_expected_bytes(self):
        with self.assertRaises(ValueError):
            QualityProbe("p",2,b"a",allow_extra_lf=True)
        with self.assertRaises(ValueError):
            QualityProbe("p",2,b"a\n",allow_extra_lf=1)
        for parts,allow,passed in [
                ([b"a",b"\n"],False,True),
                ([b"a",b"\n\n"],False,False),
                ([b"a",b"\n\n"],True,True),
                ([b"a\n",b"\n",b"\n\n"],True,True),
                ([b"a\n",b""],True,True),
                ([b"a",b""],True,False),
                ([b"a",b"\r\n"],True,False),
                ([b"a\n\n",b"x"],True,False),
                ([b"a\n",b"\n "],True,False),
                ([b"b",b"\n"],True,False)]:
            with self.subTest(parts=parts,allow=allow):
                engine = Mock()
                engine.repair_bytes.return_value = b"fixture"
                engine.stats.return_value = {}
                engine._stage.return_value = 2
                engine._submit.return_value = 1
                d = Deployment(engine,"test",mode="auto",quality_probes=[
                    QualityProbe("p",len(parts),b"a\n",allow_extra_lf=allow)])
                d._records = self.d._records.copy()
                d._issued[self.c.digest] = self.c
                d.stage(self.c,self.e)
                for i,part in enumerate(parts,1):
                    engine.tick.return_value = [Event(1,part,5,1,i,"length" if i==len(parts) else None)]
                    self.assertEqual(d.tick(),[])
                    if d.stats()["quality_failed"]:
                        break
                self.assertEqual(d.stats()["canary"],passed)
                self.assertEqual(d.stats()["quality_passed"],int(passed))
                self.assertEqual(d.stats()["rollbacks"],int(not passed))

    def test_answer_bounds(self):
        for answers in ([b"b"],(b"a",),(b"b",b"b"),(b"",),(None,), (b"b"*65536,),
                        tuple(bytes([i]) for i in range(16))):
            with self.assertRaises(ValueError):
                QualityProbe("q",8,b"a",alternatives=answers)
        for opts in (dict(first_line=1),dict(first_line=True,alternatives=(b"x\ny\n",)),
                     dict(first_line=True,alternatives=(b"x",)),
                     dict(allow_extra_lf=True,alternatives=(b"x",))):
            with self.assertRaises(ValueError):
                QualityProbe("q",8,b"a\n",**opts)

    def test_enumerated_streams(self):
        from slie_cpp.deployment import _Check
        from itertools import product
        # All partitions of the same bytes must select the same answer.
        for lf in (False,True):
            answers = (b"ax\n",b"by\n",b"ax\nx\n",b"abz\n")
            probe = QualityProbe("q",16,answers[0],alternatives=answers[1:],allow_extra_lf=lf)
            for text in (*answers,b"ax\n\n",b"ay\n",b"bx\n",b"az\n",b"a",b"by\nx",b"abz\n "):
                valid = text in answers or (lf and any(text.startswith(a) and
                    not text[len(a):].strip(b"\n") for a in answers))
                for cuts in product((False,True),repeat=len(text)-1):
                    state = _Check()
                    start = 0
                    for end,cut in enumerate((*cuts,True),1):
                        if cut:
                            accepted = state.accept(probe,text[start:end],end==len(text))
                            if not accepted:
                                break
                            start = end
                    self.assertEqual(accepted,valid,(text,cuts))

    def test_line_cancel_and_next_probe(self):
        self.d._probes = (QualityProbe("q",8,b"a\n",alternatives=(b"bc\n",),first_line=True),
                          QualityProbe("r",1,b"z"))
        self.engine.tick.side_effect = [[Event(1,b"b",5,1,1,None)],
                                        [Event(1,b"c\n",6,1,2,None)],
                                        [Event(2,b"z",7,1,1,"length")]]
        for _ in range(3):
            self.assertEqual(self.d.tick(),[])
        self.engine.cancel.assert_called_once_with(1)
        self.assertTrue(self.d.stats()["canary"])
        self.assertEqual(self.d.stats()["quality_passed"],1)

    def test_line_cancel_failure(self):
        self.d._probes = (QualityProbe("q",8,b"a\n",first_line=True),)
        self.engine.cancel.return_value = False
        self.engine.tick.return_value = [Event(1,b"a\n",5,1,1,None)]
        self.assertEqual(self.d.tick(),[])
        self.assertEqual(self.d.stats()["rollbacks"],1)
        self.assertFalse(self.d.stats()["canary"])

    def test_line_rejects_trailing_code_in_same_piece(self):
        self.d._probes = (QualityProbe("q",8,b"a\n",first_line=True,allow_extra_lf=True),)
        self.engine.tick.return_value = [Event(1,b"a\n\nwrong",5,1,1,None)]
        self.assertEqual(self.d.tick(),[])
        self.assertEqual(self.d.stats()["rollbacks"],1)
