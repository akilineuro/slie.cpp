import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from repair_gap import partition
from repair_gap_eval import reconstruct


class RepairWindows(unittest.TestCase):
    def test_every_eight_token_mask(self):
        for mask in itertools.product((False,True),repeat=8):
            p,a = [200,80],list(range(8))
            seen = []
            for guard,row in partition(p,a,mask):
                tag,n,start,*ids = row.split()
                self.assertEqual(tag,b"keep-at-int4" if guard else b"span-at")
                self.assertEqual(int(n),len(p))
                self.assertEqual(int(start),len(p)+len(seen))
                input_ids = list(map(int,ids))
                self.assertEqual(input_ids,(p+a)[:len(input_ids)])
                count = len(ids)-int(start)+int(guard)
                self.assertGreater(count,0)
                seen.extend([guard]*count)
            self.assertEqual(tuple(seen),mask)

    def test_reconstruct(self):
        p = [[1,i] for i in range(16)]
        a = [[3,58,20,486,22,921] if i%2 else [3,58,15,25,20,25,22,921] for i in range(16)]
        masks = [[True]*len(row) for row in a]
        for i in range(1,16,2):
            masks[i][3]=False
        masks[1][4]=False
        rows = [line for items in zip(p,a,masks) for _,line in partition(*items)]
        result = reconstruct(rows,p,a,masks)
        self.assertEqual([i for i,d in enumerate(result) if d[2]],[11,12,25,39,53,67,81,95,109])
        for bad in (rows[1:],rows+rows[:1],[rows[0].replace(b"keep-at-int4",b"span-at")]+rows[1:],
                    [rows[0].replace(b"58",b"57")]+rows[1:]):
            with self.assertRaises(ValueError):
                reconstruct(bad,p,a,masks)

    def test_invalid_masks(self):
        for mask in ([],[True,False],[1]):
            with self.assertRaises(ValueError):
                list(partition([3],[5],mask))
