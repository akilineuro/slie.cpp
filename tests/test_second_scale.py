from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from second_scale import choose


class SecondScaleTests(unittest.TestCase):
    def test_first_complete_match(self):
        row = [True]*111+[False]
        earlier = [False]+[True]*111
        self.assertEqual(choose((50,100,150,200),{50:False,100:True,150:True,200:False},
                                {100:earlier,150:row},list(range(111))),150)

    def test_reject_missing_or_invalid(self):
        row = [True]*112
        for grid,filtered,complete in (
                ((50,100),{50:True},{50:row}),
                ((50,100),{50:True,100:True},{100:row}),
                ((50,),{50:1},{50:row}),
                ((50,),{50:True},{50:row[:-1]}),
                ((50,),{50:True},{50:row[:-1]+[1]}),
                ((50,),{50:False},{}),
                ((50,100),{50:True,100:True},{50:row,100:row})):
            with self.assertRaises(ValueError):
                choose(grid,filtered,complete,[0])

    def test_required_id_validation(self):
        for ids in ([],[0,0],[-1],[False],[112]):
            with self.assertRaises(ValueError):
                choose((50,),{50:True},{50:[True]*112},ids)
