from copy import deepcopy
from dataclasses import replace
import unittest

from experiments.name_transfer import compare,rename
from experiments.fallback_tasks import banks


class TransferTests(unittest.TestCase):
    def test_rename_only_identifier(self):
        t=banks()["exact"][0]
        other=rename(t,"other_name")
        self.assertEqual(other.prompt.split("(",1)[1],t.prompt.split("(",1)[1])
        self.assertEqual((t.left,t.right,t.target),(other.left,other.right,other.target))
        for name in ("broken name",t.name.split("__")[0]):
            with self.assertRaises(ValueError):
                rename(t,name)
        with self.assertRaises(ValueError):
            rename(replace(t,prompt="unrelated"),"x")

    @staticmethod
    def panel():
        def group(n):
            return dict(correct=n,triples=n//3,passed=list(range(n)))
        base=dict(source=group(8),renamed=group(5),operands=group(5),phrasing=group(5),math=group(8))
        common=dict(base,source=group(12),added=group(12),renamed=group(6))
        varied=dict(common,renamed=group(9),operands=group(6),phrasing=group(6))
        return dict(common=dict(base=base,trained=common),varied=dict(base=deepcopy(base),trained=varied))

    def test_all_transfer_groups_and_retention(self):
        self.assertTrue(compare(self.panel())["win"])
        for group,field,value in (("source","correct",11),("added","correct",11),
                                  ("renamed","triples",2),("phrasing","triples",1),
                                  ("math","passed",[1,2,3])):
            data=self.panel()
            data["varied"]["trained"][group]=dict(data["varied"]["trained"][group],**{field:value})
            with self.subTest(group=group):
                self.assertFalse(compare(data)["win"])

    def test_frozen_disagreement(self):
        data=self.panel()
        data["common"]["base"]["math"]["correct"]=7
        with self.assertRaises(ValueError):
            compare(data)
