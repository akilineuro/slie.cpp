import asyncio
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

from slie_cpp import Event
from slie_cpp.checkpoints import CheckpointTickError
from slie_cpp.server import Dispatcher
from slie_cpp.releases import RecoveryApproval, RecoveryRequired, ReleaseEvidence, open_release
from test_checkpoint_pair import Fake


def digest(b):
    return sha256(b).hexdigest()


def evidence(base_id,model_id,**changes):
    panels=dict(repair=[[False,True]],retention=[[True,True]],held_out=[[False,True]])
    manifest={tag:{k:[digest((tag+k).encode())] for k in panels} for tag in ('plain','catalog')}
    inputs=json.dumps(manifest).encode()
    record=dict(parent=base_id,candidate=model_id,generation=1,scope='local',inputs=digest(inputs),
                consent=True,redacted=True,independent=True,shadow_passed=True,
                expires=int(time.time())+300,results=dict(plain=panels,catalog=panels))
    record.update(changes)
    report=json.dumps(record).encode()
    return ReleaseEvidence(report,digest(report),inputs)


class Releases(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        base=Path(folder.name)
        self.db=base/'release.sqlite'
        self.a,self.b=digest(b'base'),digest(b'next')
        self.files={self.a:base/'a',self.b:base/'b'}
        self.files[self.a].write_bytes(b'base')
        self.files[self.b].write_bytes(b'next')
        m=patch('slie_cpp.checkpoints.Engine',Fake)
        m.start()
        self.addCleanup(m.stop)
        self.ev=evidence(self.a,self.b)
        self.p=self.open(initial=self.a)
        self.p.stage(self.files[self.b],expected=self.b)

    def open(self,scope='local',**kwargs):
        p=open_release(self.db,scope=scope,artifacts=self.files,**kwargs)
        self.addCleanup(p.close)
        return p

    def switch(self,ev):
        self.p.activate(parent=self.a,candidate=self.b,evidence=ev)

    def test_complete_answer_review_is_bound_and_consistent(self):
        from slie_cpp.evaluation.completion import SCORER

        manifest = json.loads(self.ev.inputs)
        manifest.update(protocol=digest(b"frozen protocol"), completion=SCORER)
        inputs = json.dumps(manifest).encode()

        def review(**changes):
            record = json.loads(self.ev.report)
            record.update(inputs=digest(inputs), **changes)
            body = json.dumps(record).encode()
            return ReleaseEvidence(body, digest(body), inputs)

        valid = json.loads(self.ev.report)["results"]
        with self.assertRaises(PermissionError):
            self.switch(review())
        for rows in ([[True, False]], [[False, True], [False, True]]):
            starts = json.loads(self.ev.report)["results"]
            starts["catalog"]["held_out"] = rows
            with self.assertRaises(PermissionError):
                self.switch(review(first_token=starts))
        # Both panels separately gain, yet a full success has a failed start.
        manifest["plain"]["repair"].append(digest(b"another case"))
        inputs = json.dumps(manifest).encode()
        starts = json.loads(self.ev.report)["results"]
        starts["plain"]["repair"] = [[False, True], [False, False]]
        valid["plain"]["repair"] = [[False, False], [False, True]]
        with self.assertRaises(PermissionError):
            self.switch(review(first_token=starts, results=valid))
        self.assertEqual(self.p.active_digest, self.a)

    def test_instruction_release_rechecks_each_pair(self):
        from slie_cpp.evaluation.completion import SCORER

        def signed(pairs, *, complete=True, miss=False):
            record = json.loads(self.ev.report)
            manifest = json.loads(self.ev.inputs)
            manifest.update(protocol=digest(b"protocol"), instruction_pairs=pairs)
            for mode in ("plain", "catalog"):
                manifest[mode]["held_out"].append(digest((mode+"extra").encode()))
                record["results"][mode]["held_out"].append([False, True])
            if complete:
                manifest["completion"] = SCORER
                record["first_token"] = json.loads(json.dumps(record["results"]))
            if miss:
                record["results"]["catalog"]["held_out"][0] = [False,False]
            inputs = json.dumps(manifest).encode()
            record["inputs"] = digest(inputs)
            raw = json.dumps(record).encode()
            return ReleaseEvidence(raw, digest(raw), inputs)

        for bad in ([], None, [[0,2]], [[0,False]], [[0,0],[0,1]], ["01"]):
            with self.subTest(pairs=bad), self.assertRaises(PermissionError):
                self.switch(signed(bad))
        with self.assertRaises(PermissionError):
            self.switch(signed([[0,0]], complete=False))
        with self.assertRaises(PermissionError):
            self.switch(signed([[0,0]], miss=True))
        self.assertEqual(self.p.active_digest, self.a)
        self.switch(signed([[0,0]]))
        self.assertEqual(self.p.active_digest, self.b)

    def test_fail_closed(self):
        for changes in [dict(scope='other'),dict(generation=True),dict(parent=self.b),dict(candidate=self.a),
                        dict(redacted=False),dict(consent=1),dict(independent=False),dict(shadow_passed=False),
                        dict(expires=0),dict(inputs=self.a),dict(results={}),dict(generation=3)]:
            with self.assertRaises(PermissionError):
                self.switch(evidence(self.a,self.b,**changes))
        for value in [None,replace(self.ev,inputs=b'other'),replace(self.ev,report=b'{}'),
                      replace(self.ev,approved_sha256=self.b)]:
            with self.assertRaises(PermissionError):
                self.switch(value)
        with self.assertRaises(PermissionError):
            self.p.activate(parent=self.a,candidate=self.b,review=lambda *_:True)
        self.assertEqual(self.p.active_digest,self.a)

    def test_regression_despite_gain(self):
        results=json.loads(self.ev.report)['results']
        results['catalog']['retention']=[[True,False]]
        with self.assertRaises(PermissionError):
            self.switch(evidence(self.a,self.b,results=results))
        results['catalog']['retention']=[[True,True],[True,True]]
        with self.assertRaises(PermissionError):
            self.switch(evidence(self.a,self.b,results=results))

    def test_input_coverage(self):
        manifest=json.loads(self.ev.inputs)
        manifest['catalog']['held_out']=manifest['catalog']['repair']
        data=json.dumps(manifest).encode()
        ev=evidence(self.a,self.b,inputs=digest(data))
        with self.assertRaises(PermissionError):
            self.switch(replace(ev,inputs=data))
        with sqlite3.connect(self.db) as db:
            self.assertEqual(db.execute("SELECT reviewed FROM history WHERE action='reject'").fetchone(),(self.b,))

    def test_learning_deadline_inside_transaction(self):
        clock = [100.0]
        db = self.p._journal.db
        db.create_function("advance_clock", 0, lambda: clock.__setitem__(0, 105.0))
        db.execute("""CREATE TEMP TRIGGER slow_activation AFTER INSERT ON history
                      WHEN NEW.action='activate' BEGIN SELECT advance_clock(); END""")
        with patch("slie_cpp.releases.time.time", side_effect=lambda: clock[0]):
            for deadline in (105, float("nan"), float("inf"), True):
                clock[0] = 100.0
                with self.assertRaisesRegex(PermissionError, "expired learning authority"):
                    self.p.activate(parent=self.a, candidate=self.b, evidence=self.ev,
                                    learning_expires=deadline)
                self.assertEqual(clock[0], 105.0)
                self.assertFalse(db.in_transaction)
                self.assertEqual(self.p.active_digest, self.a)
                self.assertEqual(db.execute("SELECT count(*) FROM history").fetchone(), (1,))
            self.p.activate(parent=self.a, candidate=self.b, evidence=self.ev,
                            learning_expires=105.5)
        self.assertEqual(self.p.active_digest, self.b)
        self.p.rollback(candidate=self.b)
        self.p.close()
        self.assertEqual(self.open().active_digest, self.a)

    def test_expired_at_commit(self):
        ev=evidence(self.a,self.b,expires=105)
        with patch('slie_cpp.releases.time.time',side_effect=[100,106]):
            with self.assertRaises(PermissionError):
                self.switch(ev)
        self.assertEqual(self.p.active_digest,self.a)

    def test_rollback_and_replay(self):
        self.switch(self.ev)
        self.p.close()
        self.p=self.open()
        self.assertEqual(self.p.active_digest,self.b)
        self.p.rollback(candidate=self.b)
        self.p.close()
        self.p=self.open()
        self.assertEqual(self.p.active_digest,self.a)
        self.assertEqual(self.p.release_generation,3)
        self.p.stage(self.files[self.b],expected=self.b)
        with self.assertRaises(PermissionError):
            self.switch(self.ev)
        self.switch(evidence(self.a,self.b,generation=3))
        self.p.retire(digest=self.a)
        self.p.close()
        self.assertEqual(self.open().stats()['checkpoint_state'],'single')

    def test_fault_write_failure_preserves_sibling_completion(self):
        survivor = self.p.submit('old')
        self.switch(self.ev)
        failed = self.p.submit('new')
        self.p._live.engine.fail = True
        old = self.p._other.engine
        def finish():
            return [Event(old.jobs.pop(), b'ok', 1, 1, 1, 'stop')]
        old.tick = finish
        db = self.p._journal.db
        db.execute("""CREATE TEMP TRIGGER refuse_fault BEFORE INSERT ON history
                      WHEN NEW.action='fault' BEGIN SELECT RAISE(ABORT,'unavailable'); END""")
        with self.assertRaises(CheckpointTickError) as caught:
            self.p.tick()
        self.assertIsInstance(caught.exception.__cause__, sqlite3.Error)
        self.assertEqual(caught.exception.failed, (failed,))
        self.assertEqual([e.id for e in caught.exception.events], [survivor])
        self.assertEqual(self.p.stats()['pinned_requests'], 0)
        self.assertEqual(self.p.active_digest, self.b)
        self.assertEqual(self.p.release_generation, 2)
        with self.assertRaises(RuntimeError):
            self.p.submit('blocked')
        with self.assertRaises(RuntimeError):
            self.p.retire(digest=self.a)
        db.execute('DROP TRIGGER refuse_fault')
        self.p.rollback(candidate=self.b)
        self.assertTrue(self.p.cancel(self.p.submit('healthy')))
        self.p.close()
        self.assertEqual(self.open().active_digest, self.a)

    def test_dispatcher_survives_rollback_write_failure(self):
        old, new = self.p._live, self.p._other
        new.engine.fail = True

        def finish_after_fault():
            if not new.failed:
                return []
            return [Event(old.engine.jobs.pop(), b'ok', 1, 1, 1, 'stop')]

        old.engine.tick = finish_after_fault

        async def exercise():
            dispatcher = Dispatcher(self.p, 2)
            pump = asyncio.create_task(dispatcher.supervise())
            try:
                async with dispatcher.request({'prompt': 'old'}, ()) as first:
                    self.switch(self.ev)
                    with patch.object(self.p._journal, 'transition', side_effect=sqlite3.OperationalError):
                        async with dispatcher.request({'prompt': 'new'}, ()) as second:
                            self.assertIsNone(await second.get())
                            self.assertEqual((await first.get()).piece, b'ok')
                self.assertFalse(dispatcher.failed)
                self.assertFalse(dispatcher.running)
                self.assertFalse(pump.done())
                self.p.rollback(candidate=self.b)
                async with dispatcher.request({'prompt': 'again'}, ()) as recovered:
                    self.assertEqual((await recovered.get()).piece, b'ok')
            finally:
                dispatcher.stopping = True
                dispatcher.ready.set()
                await pump

        async def bounded():
            await asyncio.wait_for(exercise(), 5)

        asyncio.run(bounded())

    def test_both_slots_fail_without_promoting_failed_fallback(self):
        old = self.p.submit('old')
        self.switch(self.ev)
        new = self.p.submit('new')
        self.p._live.engine.fail = self.p._other.engine.fail = True
        with self.assertRaises(CheckpointTickError) as caught:
            self.p.tick()
        self.assertCountEqual(caught.exception.failed, [old, new])
        self.assertEqual(self.p.stats()['pinned_requests'], 0)
        self.assertEqual(self.p.stats()['checkpoint_rollbacks'], 0)
        self.assertEqual(self.p.release_generation, 2)
        with self.assertRaises(RuntimeError):
            self.p.submit('blocked')

    def test_failed_write_blocks_restart_until_reviewed_rollback(self):
        self.switch(self.ev)
        self.p.submit('synthetic')
        self.p._live.engine.fail = True
        with patch.object(self.p._journal, 'transition', side_effect=sqlite3.OperationalError):
            with self.assertRaises(CheckpointTickError):
                self.p.tick()
        self.p.close()
        with self.assertRaises(RecoveryRequired) as caught:
            self.open()
        session = caught.exception.session
        for invalid in (replace(session, generation=1), replace(session, scope='elsewhere'),
                        replace(session, nonce='0'*64), replace(session, live=self.a)):
            with self.assertRaises(PermissionError):
                self.open(recovery=RecoveryApproval(invalid, self.a))
        with self.assertRaises(PermissionError):
            self.open(recovery=RecoveryApproval(session, digest(b'other')))
        review = RecoveryApproval(session, self.a)
        with patch.dict(self.files, {self.a: self.files[self.b]}):
            with self.assertRaises(ValueError):
                self.open(recovery=review)
        with self.assertRaises(RecoveryRequired):
            self.open()
        # Recovery must work even if the faulty artifact cannot load.
        self.files[self.b].unlink()
        restored = self.open(recovery=review)
        self.assertEqual(restored.active_digest, self.a)
        self.assertEqual(restored.release_generation, 3)
        restored.close()
        with self.assertRaises(PermissionError):
            self.open(recovery=review)
        self.assertEqual(self.open().active_digest, self.a)

    def test_arming_is_required_once_before_serving(self):
        db = self.p._journal.db
        db.execute("""CREATE TEMP TRIGGER refuse_arm BEFORE INSERT ON serving_session
                      BEGIN SELECT RAISE(ABORT,'unavailable'); END""")
        with self.assertRaises(sqlite3.Error):
            self.p.submit('blocked')
        self.assertFalse(self.p._live.engine.jobs)
        db.execute('DROP TRIGGER refuse_arm')
        self.p.cancel(self.p.submit('first'))
        changes = db.total_changes
        self.p.cancel(self.p.submit('second'))
        self.assertEqual(db.total_changes, changes)
        self.p.close()
        self.assertEqual(self.open().active_digest, self.a)

    def test_silent_marker_or_fault_write_refusal(self):
        db = self.p._journal.db
        db.execute("""CREATE TEMP TRIGGER skip_arm BEFORE INSERT ON serving_session
                      BEGIN SELECT RAISE(IGNORE); END""")
        with self.assertRaisesRegex(RuntimeError, 'session was not recorded'):
            self.p.submit('blocked')
        self.assertFalse(self.p._live.engine.jobs)
        db.execute('DROP TRIGGER skip_arm')
        self.switch(self.ev)
        db.execute("""CREATE TEMP TRIGGER skip_fault BEFORE INSERT ON history
                      WHEN NEW.action='fault' BEGIN SELECT RAISE(IGNORE); END""")
        self.p.submit('new')
        self.p._live.engine.fail = True
        with self.assertRaises(CheckpointTickError):
            self.p.tick()
        self.assertEqual(self.p.active_digest, self.b)
        self.p.close()
        with self.assertRaises(RecoveryRequired):
            self.open()

    def test_failed_clean_close_and_review_commit(self):
        self.p.cancel(self.p.submit('first'))
        db = self.p._journal.db
        db.execute("""CREATE TEMP TRIGGER refuse_close BEFORE DELETE ON serving_session
                      BEGIN SELECT RAISE(ABORT,'unavailable'); END""")
        with self.assertRaises(sqlite3.Error):
            self.p.close()
        with self.assertRaises(RecoveryRequired) as caught:
            self.open()
        review = RecoveryApproval(caught.exception.session, self.a)
        with sqlite3.connect(self.db) as db:
            db.execute("""CREATE TRIGGER refuse_review BEFORE DELETE ON serving_session
                          BEGIN SELECT RAISE(ABORT,'unavailable'); END""")
            with self.assertRaises(sqlite3.Error):
                self.open(recovery=review)
            self.assertEqual(db.execute("SELECT count(*) FROM history").fetchone(), (1,))
            db.execute('DROP TRIGGER refuse_review')
        with self.assertRaises(RecoveryRequired):
            self.open()
        live = self.open(recovery=review)
        self.assertEqual(live.release_generation, 1)
        live.close()

    def test_fault_recovery(self):
        self.switch(self.ev)
        self.p.submit('private-prompt')
        self.p._live.engine.fail=True
        with self.assertRaises(RuntimeError):
            self.p.tick()
        self.p.close()
        self.assertEqual(self.open().active_digest,self.a)
        with sqlite3.connect(self.db) as db:
            self.assertEqual([r[0] for r in db.execute('select action from history order by id')],
                             ['initial','activate','fault'])
        self.assertNotIn(b'private-prompt',self.db.read_bytes())

    def test_writer_scope_and_identity(self):
        with self.assertRaises(BlockingIOError):
            self.open()
        self.p.close()
        with self.assertRaises(PermissionError):
            self.open(scope='other')
        with self.assertRaises(FileExistsError):
            self.open(initial=self.a)
        self.files[self.a].write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.open()

    def test_commit_failure(self):
        with patch.object(self.p._journal,'_append',side_effect=sqlite3.OperationalError):
            with self.assertRaises(sqlite3.OperationalError):
                self.switch(self.ev)
        self.assertEqual(self.p.active_digest,self.a)
