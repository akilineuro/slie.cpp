from copy import deepcopy
from dataclasses import replace
import hashlib
from pathlib import Path
import struct
import tempfile
import unittest

from experiments import refit_trial as trial, refit_judge, refit_scores


class JointRefitTests(unittest.TestCase):
    def test_operand_separation(self):
        old=trial.order.panels()
        fresh=trial.panels()
        trial.validate_split(old,fresh)
        self.assertEqual(len({t.prompt for t in sum(fresh.values(),[])}),144)
        for side in ("left","right"):
            bad=deepcopy(fresh)
            bad["operands"][0]=replace(bad["operands"][0],**{side:"sun_bits"})
            with self.assertRaisesRegex(ValueError,"reused operand"):
                trial.validate_split(old,bad)

    def test_loss_namespaces(self):
        self.assertEqual(refit_judge.historical_losses(dict(historical={"same":["prior"]},
            fresh={"same":["latest"]})),{"past_same":["prior"],"same":["latest"]})

    def test_refit_mapping(self):
        h,v,r=5,7016,5
        header=b"SLIEPOS2"+struct.pack("<IIIf",h,v,r,r)+bytes(32)
        output=bytearray(4*v*r)
        for i,t in enumerate((6306,760,10,481,7015)):
            struct.pack_into("<f",output,4*(t*r+i),1.)
        def save(path,previous,indices):
            inputs=[float(i in indices) for i in range(5) for _ in range(5)]
            body=header+bytes(32)+previous+struct.pack("<25f",*inputs)+output
            digest=hashlib.sha256(body).digest()
            path.write_bytes(body+digest)
            return digest
        with tempfile.TemporaryDirectory() as tmp:
            source,child=Path(tmp)/"source",Path(tmp)/"child"
            parent=save(source,bytes(32),[])
            updated=save(child,parent,[0,3])
            self.assertEqual(trial.lineage(source,child),(parent.hex(),updated.hex()))
            for previous,indices in ((bytes(32),[0,3]),(parent,[0]),(parent,[0,1,3])):
                save(child,previous,indices)
                with self.assertRaises(ValueError):
                    trial.lineage(source,child)
            output[-1]=1
            save(child,parent,[0,3])
            with self.assertRaises(ValueError):
                trial.lineage(source,child)

    def test_watched_replay(self):
        rows=[[1,4,481],[1,6,6306],[1,8,481],[1,5,7]]
        events=[]
        for i,(_,_,target) in enumerate(rows):
            for arm in ("base","old","new"):
                correct=i==3 or arm=="new"
                scores={"score_481":0,"score_6306":0,"score_760":1}
                if correct:
                    scores["score_"+str(target)]=2
                events.append(dict(row=i,position=1,target=target,predicted=target if correct else 760,
                        adapter=arm,nll=.25,target_after=2,predicted_after=2,**scores))
        self.assertEqual(refit_scores.compare(events,rows,"old","new")["protected"],1)
        for index,key,value in ((2,"score_6306",1),(2,"score_481",1.1),(-1,"nll",.5),
                                (-1,"predicted",13),(3,"adapter","wrong"),(-1,"target_after",float("nan"))):
            copy=deepcopy(events)
            copy[index][key]=value
            with self.assertRaises(ValueError):
                refit_scores.compare(copy,rows,"old","new")
        for bad in (events[:-1],events+events[:1]):
            with self.assertRaises(ValueError):
                refit_scores.compare(bad,rows,"old","new")
