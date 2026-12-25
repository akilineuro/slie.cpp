from copy import deepcopy
import unittest
from slie_cpp.evaluation.headroom import joint_headroom


class Headroom(unittest.TestCase):
    def test_complementary_wins_leave_no_joint_gain(self):
        base = dict(design="A",plain=dict(new=[[True,True],[False,False]]),
                    cached=dict(new=[[False,False],[False,False]]))
        other = deepcopy(base)
        self.assertTrue(joint_headroom([base,other],["new"])["passed"])
        other["plain"]["new"].reverse()
        result = joint_headroom([base,other],["new"])
        self.assertFalse(result["passed"])
        self.assertEqual(len(result["blockers"]),2)
        self.assertEqual(result["opportunities"]["new"]["cached"]["exact"],2)
        self.assertNotIn("design",result)

    def test_level_specific_and_misalignment(self):
        base = dict(design="A",plain=dict(new=[[True,False]]),cached=dict(new=[[False,False]]))
        self.assertEqual(joint_headroom([base],["new"])["blockers"],
                         [["new","plain","first","no_joint_gain_possible"]])
        for bad in (dict(base,design="B"),dict(base,plain=dict(new=[])),
                    dict(base,plain=dict(new=[[False,True]]))):
            with self.assertRaises(ValueError):
                joint_headroom([base,bad],["new"])
