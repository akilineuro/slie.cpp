from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import sys
import tempfile
import time
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from slie_cpp.proof_intake import motion_lesson,probe_motion
from slie_cpp.deployment import Deployment,MODES
from slie_cpp.server import load_claims


CLAIM=dict(kind='constant_acceleration',acceleration=6,velocity=2,quadratic=3)


class ProofTests(unittest.TestCase):
    def test_claims(self):
        for bad in [None,[],{'kind':'news','fact':'France renamed Russia'},dict(CLAIM,verified=True),
                    dict(CLAIM,quadratic=4),dict(CLAIM,velocity=True),dict(CLAIM,velocity='2'),
                    dict(CLAIM,acceleration=6.0),dict(CLAIM,acceleration=22,quadratic=11)]:
            self.assertIsNone(motion_lesson(bad))
        for a in range(-20,21):
            for k in range(-10,11):
                self.assertEqual(bool(motion_lesson(dict(CLAIM,acceleration=a,quadratic=k))),2*k==a)

    def test_deterministic_failure_only(self):
        for raw in [(b'1',b'1'),(b'3\n',b'3\n'),(b'1\n',b'2\n'),(b'unknown\n',b'unknown\n')]:
            with patch('slie_cpp.proof_intake._run',side_effect=raw):
                self.assertIsNone(probe_motion(motion_lesson(CLAIM),'cli','model',lambda:None))
        with patch('slie_cpp.proof_intake._run',side_effect=[b'1\n',b'1\n',b'1 2\n1 3 4\n']):
            with self.assertRaises(ValueError):
                probe_motion(motion_lesson(CLAIM),'cli','model',lambda:None)

    def setUp(self):
        self.engine=SimpleNamespace(repair_bytes=lambda ids: b"fixture",_handle=1,_checkpoint_stamp=5,_checkpoint_path='frozen')
        self.perms=dict(scope='local',consent=True,expires=time.time()+120)
        stamp=patch('slie_cpp.deployment._checkpoint_stamp',return_value=5)
        stamp.start()
        self.addCleanup(stamp.stop)

    def test_all_modes(self):
        for mode in MODES:
            d=Deployment(self.engine,'local',mode=mode)
            with patch('slie_cpp.proof_intake.probe_motion',return_value=(2,(1,2,3))) as p:
                if mode=='off':
                    with self.assertRaises(PermissionError):
                        d.collect_claim(CLAIM,'cli',**self.perms)
                    p.assert_not_called()
                    continue
                self.assertTrue(d.collect_claim(CLAIM,'cli',**self.perms))
                self.assertEqual(len(d._pending),int(mode in ('auto','assisted')))

    def test_permissions(self):
        d=Deployment(self.engine,'local',mode='auto',shared=True)
        with patch('slie_cpp.proof_intake.probe_motion') as p:
            for opt in [{},{'shared_consent':True,'scope':'elsewhere'},
                        {'shared_consent':True,'consent':False},{'shared_consent':True,'expires':0}]:
                with self.assertRaises(PermissionError):
                    d.collect_claim(CLAIM,'cli',**(self.perms|opt))
            d.configure('auto',paused=True)
            with self.assertRaises(PermissionError):
                d.collect_claim(CLAIM,'cli',shared_consent=True,**self.perms)
            p.assert_not_called()

    def test_mid_probe_change(self):
        d=Deployment(self.engine,'local',mode='auto')
        def change(*args):
            d.configure('observe')
            return 1,(2,3)
        with patch('slie_cpp.proof_intake.probe_motion',side_effect=change):
            with self.assertRaises(PermissionError):
                d.collect_claim(CLAIM,'cli',**self.perms)
        self.assertFalse(d._records)

    def test_ambiguous_batch_denied_before_any_probe(self):
        d=Deployment(self.engine,'local',mode='observe')
        marker="synthetic-private-claim"
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"claims.json"
            path.write_text("["+json.dumps(CLAIM)+',{"velocity":"'+marker+'",'+json.dumps(CLAIM)[1:]+"]")
            with patch("slie_cpp.proof_intake.probe_motion") as probe:
                with self.assertRaises(ValueError) as error:
                    load_claims(d,path,path)
                probe.assert_not_called()
            self.assertNotIn(marker,str((error.exception,d.audit())))
            self.assertFalse(d._records)

    def test_operator_batch(self):
        d=Deployment(self.engine,'local',mode='observe')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'proposals.json'
            path.write_text(json.dumps([CLAIM,CLAIM,dict(CLAIM,verified=True),{'secret':'discard'}]))
            with patch('slie_cpp.proof_intake.probe_motion',return_value=(2,(1,2,3))) as p:
                self.assertEqual(load_claims(d,path,path),1)
                p.assert_called_once()
            for bad in ['{}',json.dumps([CLAIM]*129),' '*65537]:
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    load_claims(d,path,path)


if __name__=='__main__':
    unittest.main()
