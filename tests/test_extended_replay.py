from repair_fixture import TokenFixture
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from slie_cpp.deployment import Deployment,LearningWorker,Repair,_down_payload


class ExtendedReplay(TestCase):
    def setUp(self):
        self.item = Repair("demo",1e10,2,(5,6,7),True,True,True,True)
        self.guard = replace(self.item,ids=(5,8,9),replay_only=True)

    def test_default_and_expanded_caps(self):
        for fmt,normal,extended in ((None,128,1024),("int4",64,512)):
            for use,maximum in ((False,normal),(True,extended)):
                for n in (maximum,maximum+1):
                    options = dict(share_prefix=True,extended_replay=use,metal_replay=(fmt,)*n if fmt else None)
                    if n==maximum:
                        body = _down_payload([self.item],[self.guard]*n,**options)
                        self.assertEqual(body.count(b"keep"),n)
                    else:
                        with self.assertRaises(ValueError):
                            _down_payload([self.item],[self.guard]*n,**options)

    def test_unshared_or_nonboolean(self):
        d = Deployment(TokenFixture(),"demo",mode="manual")
        for flag,shared in ((True,False),(1,True),(None,True)):
            opts = dict(share_prefix=shared,extended_replay=flag)
            with self.assertRaises(ValueError):
                _down_payload([self.item],[self.guard],**opts)
            with self.assertRaises(ValueError):
                LearningWorker(d,"unused","unused",".",lambda _:None,replay_keys=["g"],final_down_seed=42,**opts)
            with self.assertRaises(ValueError):
                d.fit_final_down("unused","unused","unused",[],replay_keys=[],**opts)

    def test_expanded_bytes_with_shared_prefix(self):
        g = replace(self.guard,ids=(12345,)*3000+(55,),first=3000)
        job = replace(self.item,ids=(12345,)*3000+(66,),first=3000)
        with self.assertRaises(ValueError):
            _down_payload([job],[g]*64,share_prefix=True)
        options = dict(share_prefix=True,extended_replay=True)
        self.assertGreater(len(_down_payload([job],[g]*64,**options)),1<<20)
        with self.assertRaises(ValueError):
            _down_payload([job],[g]*128,**options)
        with self.assertRaises(ValueError):
            _down_payload([job]*65,[g],**options)

    def test_assisted_worker_forwarding(self):
        d = Deployment(TokenFixture(),"demo",mode="assisted")
        guard = d.collect(self.guard)
        worker = LearningWorker(d,"unused","unused",".",lambda _:None,replay_keys=[guard],
                                share_prefix=True,extended_replay=True,final_down_seed=42)
        with patch.object(d,"fit_final_down",side_effect=OSError("stop")) as call:
            with self.assertRaisesRegex(OSError,"stop"):
                worker.on_verified(self.item)
            self.assertIs(call.call_args.kwargs["extended_replay"],True)
