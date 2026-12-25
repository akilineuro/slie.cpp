from collections import Counter
from pathlib import Path
import tempfile
import unittest

from experiments.layer_trace import positions
from experiments.layer_readout import DEPTH_KEYS,load_trace,kernel,ridge
from experiments.layer_folds import folds
from experiments.wording import groups,TEST


class LayerTests(unittest.TestCase):
    def test_no_signature_overlap(self):
        rows=[]
        sets={}
        for key,batch in groups().items():
            sets[key]=list(range(len(rows),len(rows)+len(batch)))
            rows.extend(dict(prompt=t.prompt,name=t.name) for t in batch)
        signatures=lambda ids:{rows[i]["prompt"].splitlines()[0] for i in ids}
        seen=Counter()
        for _,pair,train,test in folds(rows,sets):
            self.assertEqual(len(set(train)),36)
            self.assertTrue(set(sets["replay"])<=set(train))
            self.assertFalse(set(sets["control"])&set(train))
            for key,ids in test.items():
                self.assertEqual(len(ids),12)
                self.assertFalse(signatures(ids)&signatures(train))
                self.assertEqual(sum("alpha_mask" in rows[i]["prompt"] for i in ids),6)
                seen.update((i,key in pair) for i in ids)
        for key in TEST:
            for i in sets[key]:
                self.assertEqual((seen[i,True],seen[i,False]),(2,1))
        sets["count"].reverse()
        with self.assertRaises(ValueError):
            list(folds(rows,sets))

    def test_trace_validation(self):
        record=dict(prompt_tokens=3,first=4,ids=[14442,262,470,123,999])
        self.assertEqual(positions(record),dict(instruction=0,**{"return":2},first_piece=3,operand=3))
        text="row\tposition\tdepth\tvalues\n"+"".join(
            f"0\t{i}\t{d}\t1,2\n" for d in DEPTH_KEYS for i in range(4))
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/"trace.tsv"
            p.write_text(text)
            self.assertEqual(list(load_trace(p,[record],[[1,2]])["0"]["operand"][0]),[1,2])
            with self.assertRaises(ValueError):
                load_trace(p,[record],[[2,2]])
            for invalid in (text+"oops\n",text[:-9],text.replace("1,2","nan,2"),text.replace("norm","0")):
                p.write_text(invalid)
                with self.assertRaises(ValueError):
                    load_trace(p,[record],[[1,2]])
        with self.assertRaises(ValueError):
            positions(dict(record,first=6))

    def test_kernel_agreement(self):
        inputs=[[1.,2.,-3.],[4.,-2.,0.],[.1,.2,.3]]
        for a,b in zip(kernel(inputs),ridge.gram(inputs),strict=True):
            for x,y in zip(a,b,strict=True):
                self.assertAlmostEqual(x,y,places=14)
        with self.assertRaises(ValueError):
            kernel([[0.,0.]])
