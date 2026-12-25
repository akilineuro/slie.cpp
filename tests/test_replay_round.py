import unittest
from slie_cpp.replay_round import extend_guards


class ReplayRoundTest(unittest.TestCase):
    def test_keep_prior_and_new_losses(self):
        old = ((2,1),)
        parent = {1:[7,8],2:[2,3,4]}
        guards = extend_guards(old,parent,{2:[2,3,5],1:[7]},capacity=3)
        self.assertEqual(guards,((1,1),(2,1),(2,2)))
        self.assertEqual(extend_guards(guards,parent,{},capacity=3),guards)
        self.assertEqual(old,((2,1),))

    def test_stalled_or_overflow(self):
        for row in ([2,4],[2,3],[2,3,1],[0,3]):
            with self.assertRaises(ValueError):
                extend_guards(((0,1),),{0:[2,3]},{0:row},capacity=1)

    def test_validate_existing(self):
        for guards in ([],(None,),((False,0),),((0,True),),((0,-1),),((0,1),),((0,0),)*2):
            with self.assertRaises(ValueError):
                extend_guards(guards,{0:[2]}, {},capacity=2)

    def test_validate_failed_and_manifest(self):
        for parent,failed in (({True:[2]},{}),({0:[2]},{False:[1]}),({},{}),({0:[2]},{1:[]}),
                              ({0:[2]},{0:[True]}),({0:[]},{0:[3]})):
            with self.assertRaises(ValueError):
                extend_guards((),parent,failed,capacity=1)
