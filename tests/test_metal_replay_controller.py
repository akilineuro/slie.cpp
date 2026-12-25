from repair_fixture import TokenFixture
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from slie_cpp.deployment import (Deployment, Repair, _down_payload, _shared_work,
                                 _metal_replay_counts, _check_down_fit)


class MetalReplayController(TestCase):
    def setUp(self):
        self.train = Repair("demo",1e10,2,(1,2,3),True,True,True,True)
        self.guard = replace(self.train,ids=(1,4,5,6),replay_only=True)

    def test_tags_and_counts(self):
        records = [self.guard,replace(self.guard,first=3)]
        formats = ("int8","fp32")
        self.assertEqual(_metal_replay_counts(records,formats),{"metal_int8_rows":2,"metal_fp32_rows":1})
        self.assertEqual(_metal_replay_counts(records,("int8","int8")),{"metal_int8_rows":3})
        self.assertEqual(_down_payload([self.train],records,metal_replay=formats),
                         b"keep-int8 2 1 4 5\nkeep-fp32 3 1 4 5\nfit 3 1 2\n")
        with self.assertRaises(ValueError):
            _down_payload([self.train],[self.guard]*33,metal_replay=("int8",)*33)

    def test_denied_before_training(self):
        d = Deployment(TokenFixture(),"demo",mode="manual")
        a,b = d.collect(self.train),d.collect(self.guard)
        with patch("slie_cpp.deployment.subprocess.Popen") as start:
            with self.assertRaises(PermissionError):
                d.fit_final_down("unused","unused","unused",[a],replay_keys=[b],metal_replay=("int4",))
            for tags in ((),("int4","fp32"),["bf16"],"fp32",("fp16",),("int8\n",),(False,)):
                with self.assertRaises(ValueError):
                    d.fit_final_down("unused","unused","unused",[a],replay_keys=[b],
                                     requested=True,metal_replay=tags)
            start.assert_not_called()

    def test_charged_limit(self):
        record = replace(self.train,ids=(7,)*513+(8,),first=513)
        guard = replace(record,replay_only=True)
        with self.assertRaises(ValueError):
            _down_payload([record]*63,[guard])
        data = _down_payload([record]*63,[guard],share_prefix=True)
        self.assertEqual(_shared_work(data),(512,576))
        other = replace(guard,ids=(7,6)+guard.ids[2:])
        with self.assertRaises(ValueError):
            _down_payload([record]*63,[other],share_prefix=True)

    def test_fail_closed_counts(self):
        counts = {"metal_int4_rows":2}
        report = dict(targets="1",protected_rows="4",steps="1",max_drift="0",
                      training_nll="0.2",initial_nll="0.4",rank="4",metal_int4_rows="2")
        _check_down_fit(report,1,2,metal_counts=counts)
        for edits in (dict(metal_int4_rows="1"),dict(protected_rows="2"),dict(metal_fp32_rows="1")):
            with self.assertRaises(RuntimeError):
                _check_down_fit({**report,**edits},1,2,metal_counts=counts)
        with self.assertRaises(RuntimeError):
            _check_down_fit(report,1,4)
