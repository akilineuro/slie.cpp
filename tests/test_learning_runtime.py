import asyncio
import sys
import time
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import _checkpoint_stamp, bit_witness, slice_checks
from slie_cpp.deployment import Deployment, EvidenceRejected, LearningWorker, Repair
from slie_cpp.learning_runtime import LearningRuntime, PublicTask
from slie_cpp.semantic_intake import classify
from slie_cpp.server import create_app, load_learning_provider


class RuntimeChecks(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.source = Mock(_handle=1, _checkpoint_stamp=_checkpoint_stamp(__file__))
        self.source.prompt_matches.return_value = True
        self.source.repair_bytes.return_value = b"fixture"
        self.source.answer_bytes.return_value = b"answer"
        self.d = Deployment(self.source, "synthetic", mode="auto")
        self.worker = LearningWorker(self.d, "fit", __file__, ".", lambda _: None)
        self.task = PublicTask(
            "public", 1, time.time() + 120, True, "synthetic", (1, 12, 34)
        )
        self.repair = Repair(
            "synthetic", self.task.expires, 1, (12, 34), True, True, True, True
        )
        self.args = {
            "special": False,
            "temperature": 0,
            "prompt": "public",
            "max_tokens": 1,
        }

    def start(self, verify, capacity=2, **kwargs):
        r = LearningRuntime(
            self.worker,
            [self.task, replace(self.task, prompt="two")],
            verify,
            capacity=capacity,
            **kwargs,
        )
        r.start()
        self.addAsyncCleanup(r.close)
        return r

    def emit(self, r, text=b"X", prompt="public"):
        obs = r.begin(dict(self.args, prompt=prompt), ())
        self.assertIsNotNone(obs)
        obs.append(text)
        r.complete(obs)

    async def wait(self, r, label):
        for _ in range(300):
            if r.counts[label]:
                return
            await asyncio.sleep(0.01)
        self.fail(str(r.snapshot()))

    def test_bounded_exclusions(self):
        def slices(line):
            return slice_checks.verify("x", "n", line, lambda size, n: tuple(range(n)))

        self.assertEqual(classify(slices(b" x[0:n]\n")), "domain_pass")
        self.assertIsNone(classify(slices(b" x[n:]\n")))
        self.assertEqual(classify(slices(b" f(x)\n")), "unproven")
        for invalid in (
            None,
            True,
            "wrong",
            bit_witness.Verdict("wrong"),
            bit_witness.Verdict("wrong", (1, 2, 3, 3)),
            slice_checks.Verdict("wrong", (2, 1, (0,), (4,))),
        ):
            self.assertEqual(classify(invalid), "unproven")

    async def test_repair_checker(self):
        def checker(task, output):
            return bit_witness.check(("&", "", "a", "b"), output)

        self.d.configure("observe")
        r = self.start(lambda *_: self.repair, repair_check=checker)
        self.emit(r, b" b & a\n")
        await self.wait(r, "equivalent")
        self.assertFalse(self.d._records)
        self.emit(r, b" a ^ b\n", "two")
        await self.wait(r, "collected")
        self.assertEqual(list(self.d._records.values()), [self.repair])

    async def test_constant_boolean_excludes_an_alternative_before_collection(self):
        from slie_cpp.constant_boolean import check

        self.d.configure("observe")
        self.source.answer_bytes.return_value = b" True\n"
        r = self.start(lambda *_: self.repair, repair_check=lambda task, raw: check(True, raw))
        self.emit(r, b" {2} != {3}\n")
        await self.wait(r, "equivalent")
        self.assertFalse(self.d._records)
        self.emit(r, b" {2}.isdisjoint({2})\n", "two")
        await self.wait(r, "collected")
        self.assertEqual(list(self.d._records.values()), [self.repair])

    async def test_checker_cannot_grant_consent(self):
        checker = Mock()
        r = self.start(
            lambda *_: replace(self.repair, consent=False), repair_check=checker
        )
        self.emit(r)
        await self.wait(r, "denied")
        checker.assert_not_called()
        self.assertFalse(self.d._records)

    async def test_checker_revocation(self):
        def checker(task, output):
            r.revoke(task.prompt)
            return bit_witness.Verdict("wrong", (1, 0, 1, 0))

        r = self.start(lambda *_: self.repair, repair_check=checker)
        self.emit(r)
        await self.wait(r, "stale")
        self.assertFalse(self.d._records)

    async def test_checker_failure(self):
        checker = Mock(side_effect=[None, RuntimeError("sensitive")])
        r = self.start(lambda *_: self.repair, repair_check=checker)
        self.emit(r)
        await self.wait(r, "unproven")
        self.emit(r, prompt="two")
        await self.wait(r, "errors")
        self.assertFalse(self.d._records)
        self.assertNotIn("sensitive", str(r.snapshot()))

    def test_secret_registration(self):
        verify = Mock()
        cases = [("password = 'synthetic-fixture'", b"X"),
                 ("API_KEY=", b"fixture-only"), ("public", b"token: fixture-only")]
        for prompt, answer in cases:
            self.source.answer_bytes.return_value = answer
            with self.assertRaisesRegex(PermissionError, "^public lesson excluded$"):
                LearningRuntime(self.worker, [replace(self.task, prompt=prompt)], verify)
        self.source.answer_bytes.assert_called_with((34,))
        self.assertFalse(self.worker._bound_runtime)
        verify.assert_not_called()

    async def test_secret_observation(self):
        self.d.configure("observe")
        verify = Mock(return_value=self.repair)
        r = self.start(verify)
        obs = r.begin(self.args, ())
        for chunk in [b"api_", b"key=", b"fixture-only"]:
            obs.append(chunk)
        r.complete(obs)
        self.assertEqual(r.counts["excluded"], 1)
        self.assertFalse(obs.pieces or r._seen or self.d._records)
        self.assertTrue(r.queue.empty())
        self.assertNotIn("fixture-only", str(r.snapshot()))
        verify.assert_not_called()
        self.emit(r, b"return token_count + 1")
        await self.wait(r, "collected")
        verify.assert_called_once()

    def test_adapter_prompt_binding(self):
        verify = Mock()
        for result in (False, None, 1):
            self.source.prompt_matches.return_value = result
            with self.assertRaisesRegex(PermissionError, "unbound"):
                LearningRuntime(self.worker, [self.task], verify)
        self.source.prompt_matches.assert_called_with("public", (12,))
        self.assertFalse(self.worker._bound_runtime)
        self.assertFalse(self.d._records)
        verify.assert_not_called()

    def test_registration_revision_and_source(self):
        def withdraw(*args):
            self.d.configure("off")
            return True

        self.source.prompt_matches.side_effect = withdraw
        with self.assertRaisesRegex(PermissionError, "stale"):
            LearningRuntime(self.worker, [self.task], Mock())
        self.source._checkpoint_stamp = None
        with self.assertRaisesRegex(PermissionError, "loaded checkpoint"):
            LearningRuntime(self.worker, [self.task], Mock())
        self.source.prompt_matches.assert_called_once()

    def test_bound_adapter_rechecks_source_before_fit(self):
        LearningRuntime(self.worker, [self.task], Mock())
        self.d.collect(self.repair)
        self.worker._model = str(Path(__file__).with_name("test_sequence_targets.py"))
        with patch.object(self.d, "fit") as fit:
            with self.assertRaisesRegex(PermissionError, "loaded checkpoint"):
                self.worker.poll()
            fit.assert_not_called()

    async def test_no_private_intake(self):
        r = self.start(Mock())
        for overrides in [
            {"prompt": "public secret"},
            {"special": True},
            {"temperature": 0.5},
            {"max_tokens": 2},
        ]:
            self.assertIsNone(r.begin({**self.args, **overrides}, ()))
        self.assertIsNone(r.begin(self.args, (b"stop",)))
        self.d.configure("off")
        self.assertIsNone(r.begin(self.args, ()))
        self.d.configure("auto", paused=True)
        self.assertIsNone(r.begin(self.args, ()))
        self.assertEqual(r.snapshot()["counts"], {})

    async def test_explicit_scope(self):
        for bad in [replace(self.task, consent=False), replace(self.task, expires=0)]:
            with self.assertRaises(ValueError):
                LearningRuntime(self.worker, [bad], Mock())
        with self.assertRaises(ValueError):
            LearningRuntime(
                LearningWorker(
                    Deployment(object(), "s", shared=True), "f", "m", ".", Mock()
                ),
                [self.task],
                Mock(),
            )
        r = self.start(Mock())
        with self.assertRaises(ValueError):
            create_app(self.d, learning=r, access=object())
        with self.assertRaises(ValueError):
            create_app(Deployment(object(), "other"), learning=r)
        with self.assertRaises(ValueError):
            load_learning_provider("../file:factory", self.d, "model")

    async def test_authority_bound_to_host_scope_and_canonical_ids(self):
        for task in [
            replace(self.task, scope="other"),
            replace(self.task, scope=""),
            *(
                replace(self.task, canonical=row)
                for row in [
                    (),
                    (0, 12, 34),
                    (2, 12, 34),
                    (1, True, 4),
                    (1, 12, -1),
                    (1, 12, 2**32),
                    [1, 12, 34],
                ]
            ),
        ]:
            with self.assertRaises(ValueError):
                LearningRuntime(self.worker, [task], Mock())

    async def test_reject_unrelated_or_cross_tenant_repairs(self):
        for alteration in (
            {"ids": (91, 92)},
            {"ids": (12, 99)},
            {"scope": "other"},
            {"redacted": False},
            {"consent": False},
            {"reproduced": False},
            {"expires": self.task.expires + 1},
        ):
            r = self.start(Mock(return_value=replace(self.repair, **alteration)))
            with patch.object(self.worker, "poll") as poll:
                self.emit(r)
                await self.wait(r, "denied")
                poll.assert_not_called()
            self.assertFalse(self.d._records)
            self.assertFalse(self.d._pending)
            await r.close()

    async def test_expired_record_can_be_reverified(self):
        self.d.configure("observe")
        short = replace(self.repair, expires=time.time() + 10)
        verify = Mock(side_effect=[short, self.repair])
        runtime = self.start(verify)
        self.emit(runtime)
        await self.wait(runtime, "collected")
        with patch("slie_cpp.learning_runtime.time.time", return_value=short.expires):
            self.emit(runtime)
            async with asyncio.timeout(2):
                while runtime._busy or not runtime.queue.empty():
                    await asyncio.sleep(0.005)
            self.assertEqual(runtime.counts["collected"], 2)
            self.assertEqual(verify.call_count, 2)
            self.assertEqual(list(self.d._records.values()), [self.repair])
            self.emit(runtime)
            self.assertEqual(runtime.counts["duplicates"], 1)

    async def test_withdrawal_drops_late_completion(self):
        runtime = self.start(Mock())
        obs = runtime.begin(self.args, ())
        obs.append(b"public")
        runtime.revoke("public")
        runtime.complete(obs)
        self.assertFalse(runtime._seen)
        self.assertTrue(runtime.queue.empty())

    async def test_observe_and_revoke(self):
        self.d.configure("observe")
        r = self.start(lambda *_: self.repair)
        with patch.object(self.worker, "poll") as poll:
            self.emit(r)
            await self.wait(r, "collected")
            self.assertEqual(len(self.d._records), 1)
            self.assertTrue(r.revoke("public"))
            self.assertFalse(r.revoke("public"))
            self.assertFalse(self.d._records)
            self.assertIsNone(r.begin(self.args, ()))
            poll.assert_not_called()

    async def test_revoke_during_verification(self):
        started, release = Event(), Event()

        def verify(*_):
            started.set()
            release.wait(2)
            return self.repair

        r = self.start(verify)
        self.emit(r)
        self.assertTrue(await asyncio.to_thread(started.wait, 1))
        r.revoke("public")
        release.set()
        await self.wait(r, "stale")
        self.assertFalse(self.d._records)

    async def test_changed_mode_and_expiry(self):
        r = self.start(Mock())
        self.emit(r)
        self.d.configure("manual")
        await self.wait(r, "stale")
        with patch(
            "slie_cpp.learning_runtime.time.time", return_value=self.task.expires
        ):
            self.assertIsNone(r.begin(self.args, ()))
        r.verify.assert_not_called()

    async def test_untrusted_and_failed_work(self):
        r = self.start(
            Mock(
                side_effect=[
                    RuntimeError("sensitive"),
                    replace(self.repair, verified=False),
                ]
            )
        )
        self.emit(r)
        self.emit(r, prompt="two")
        await self.wait(r, "denied")
        self.assertEqual(r.counts["errors"], 1)
        self.assertNotIn("sensitive", str(r.snapshot()))
        self.assertFalse(self.d._records)

    async def test_queue_bound(self):
        r = self.start(Mock(return_value=None), 1)
        self.emit(r, b"a" * 4097)
        self.emit(r, b"")
        self.emit(r)
        self.emit(r)
        self.emit(r, prompt="two")
        await self.wait(r, "skipped")
        self.assertEqual(r.counts["dropped"], 3)
        self.assertEqual(r.counts["duplicates"], 1)
        r.verify.assert_called_once()

    async def test_busy_then_reject_once(self):
        r = self.start(lambda *_: self.repair)
        with patch.object(
            self.worker, "poll", side_effect=[None, EvidenceRejected()]
        ) as poll:
            self.emit(r)
            await self.wait(r, "rejected")
            self.assertEqual(poll.call_count, 2)
            self.assertFalse(r.snapshot()["deferred"])

    async def test_assisted_review(self):
        self.d.configure("assisted")
        r = self.start(lambda *_: self.repair)
        with patch.object(self.worker, "poll", return_value=("candidate", "evidence")):
            self.emit(r)
            await self.wait(r, "review")
            self.assertEqual(r.review, ("candidate", "evidence"))
        await r.close()
        self.assertIsNone(r.begin(self.args, ()))


if __name__ == "__main__":
    unittest.main()
