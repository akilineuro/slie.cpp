from copy import deepcopy
import hashlib
from pathlib import Path
import struct
import tempfile
import unittest

from experiments.extend_replay import contrast,fresh,prior
from experiments.extension_scores import embedded


class ExtensionTests(unittest.TestCase):
    def test_holdout(self):
        old=prior.fresh()
        new=fresh()
        signatures=lambda x:{t.prompt.splitlines()[0] for t in sum(x.values(),[])}
        self.assertFalse(signatures(old)&signatures(new))
        self.assertEqual(len({t.prompt for t in sum(new.values(),[])}),60)
        for k in ("wording","both"):
            for now,before in zip(new[k],old[k],strict=True):
                self.assertNotEqual(now.prompt.splitlines()[1],before.prompt.splitlines()[1])
                self.assertEqual((now.left,now.right,now.target),(before.left,before.right,before.target))

    def test_count_losses_and_trace_changes_separately(self):
        old={"a":dict(rows={"x":dict(ok=True),"y":dict(ok=False)},traces={"x":[1],"y":[2]})}
        new=deepcopy(old)
        new["a"]["rows"]["x"]["ok"]=False
        new["a"]["traces"]={"x":[2],"y":[3]}
        self.assertEqual(contrast(old,new),dict(count=2,changed=["x","y"],losses=["x"],gains=[]))
        del new["a"]["rows"]["x"]
        with self.assertRaises(ValueError):
            contrast(old,new)

    def test_factor_lineage_and_stride(self):
        def save(path,rank,previous,values):
            header=(b"SLIEPOS1" if rank==1 else b"SLIEPOS2")+struct.pack("<IIIf",2,3,rank,rank)
            body=header+bytes(64)+previous+struct.pack("<"+"f"*len(values),*values)
            digest=hashlib.sha256(body).digest()
            path.write_bytes(body+digest)
            return digest
        with tempfile.TemporaryDirectory() as tmp:
            parent,child=Path(tmp)/"source",Path(tmp)/"result"
            digest=save(parent,1,bytes(32),[3,4,0,1,0])
            valid=[3,4,5,6,0,0,1,0,0,1]
            save(child,2,digest,valid)
            self.assertEqual(embedded(parent,child)[2],[2])
            for i,v in ((0,2),(4,1),(6,0),(7,1),(9,0)):
                altered=valid.copy()
                altered[i]=v
                save(child,2,digest,altered)
                with self.assertRaises(ValueError):
                    embedded(parent,child)
            save(child,2,bytes(32),valid)
            with self.assertRaises(ValueError):
                embedded(parent,child)
