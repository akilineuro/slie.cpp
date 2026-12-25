"""Crash/reopen an isolated test-only service with real GGUF engines and fixture approvals."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from unittest.mock import patch

from slie_cpp.releases import RecoveryApproval, RecoveryRequired, open_release
from slie_cpp.checkpoints import CheckpointTickError
from test_releases import evidence
from checkpoint_http import base,fixture,old,new,prompts,drain
from slie_cpp import Engine


def launch(db,action):
    options=dict(backend='metal',kv_format='int4',slots=3072,concurrency=1,
                 public_prefix=Path('runs/relations-01/prefix.txt').read_text())
    prompt=options['public_prefix']+prompts[4]
    files={old:base,new:fixture}
    recovery = None
    if action in ('recover', 'restored', 'review_fallback'):
        try:
            open_release(db, scope='local', artifacts=files, **options)
        except RecoveryRequired as refusal:
            session = refusal.session
        else:
            raise AssertionError('unreviewed recovery')
        # Independent fixture expectations only. Never auto-approve in production.
        expected_session = {'recover': (2, new, old), 'restored': (3, old, None),
                            'review_fallback': (4, new, old)}
        assert (session.generation, session.live, session.fallback) == expected_session[action]
        recovery = RecoveryApproval(session, new if action == 'recover' else old)
        print('refused automatic restart', action, flush=True)
    pair=open_release(db,scope='local',artifacts=files,initial=old if action=='switch' else None,
                      recovery=recovery,**options)
    if action in ('switch','unwritten_fault'):
        pair.stage(fixture,expected=new)
        pair.activate(parent=old,candidate=new,evidence=evidence(old,new,generation=pair.release_generation))
    if action in ('fault','unwritten_fault'):
        if action == 'unwritten_fault':
            pair._journal.db.execute("""CREATE TEMP TRIGGER refuse_fault BEFORE INSERT ON history
                WHEN NEW.action='fault' BEGIN SELECT RAISE(ABORT,'unavailable'); END""")
        assert pair.active_digest==new and pair.stats()['checkpoint_state']=='switched'
        pair.submit(prompt,16)
        with patch.object(pair._live.engine,'tick',side_effect=RuntimeError('injected')):
            try:
                pair.tick()
            except CheckpointTickError as exc:
                assert len(exc.failed)==1
                if action == 'unwritten_fault':
                    assert isinstance(exc.__cause__, sqlite3.Error)
                    assert pair.stats()['checkpoint_failed']
                    print('rollback write refused, exiting', flush=True)
                    os._exit(43)
            else:
                raise AssertionError('injection failed')
    expected=new if action in ('switch','recover') else old
    assert pair.active_digest==expected
    key=pair.submit(prompt,16)
    answer=drain(pair)[key]
    with Engine(files[expected],**options) as reference:
        key=reference.submit(prompt,16)
        assert drain(reference)[key]==answer
    print(action,expected,pair.release_generation,flush=True)
    if action in ('switch','fault'):
        os._exit(42)
    pair.close()


if __name__=='__main__':
    if len(sys.argv)==3:
        launch(*sys.argv[1:])
    else:
        with tempfile.TemporaryDirectory() as work:
            db=Path(work)/'test.sqlite'
            for action,code in [('switch',42),('recover',0),('fault',42),('restored',0),
                                ('unwritten_fault',43),('review_fallback',0),('clean',0)]:
                result=subprocess.run([sys.executable,__file__,db,action],timeout=120)
                assert result.returncode==code,(action,result.returncode)
            with sqlite3.connect(db) as conn:
                assert list(conn.execute('SELECT action,live FROM history ORDER BY id'))==[
                    ('initial',old),('activate',new),('recover_live',new),('fault',old),
                    ('recover_live',old),('activate',new),('recover_fallback',old)]
