from types import SimpleNamespace
import unittest
from experiments import joint_replay as joint


class JointReplayTests(unittest.TestCase):
    def test_compound_must_pass_both_checks(self):
        tasks=joint.old.holdout()["both"]
        t=tasks[2]
        query=joint.queries({"both":tasks})[2]
        pair=f"({t.left} & {t.right})"
        good=dict(ended=True,line=f" {pair} | ({t.left} ^ {t.right})")
        bad=dict(ended=True,line=f" {pair} | {pair}")
        self.assertEqual(joint.verified(t,query,[good,good],[bad]),good["line"]+"\n")
        for prior,failed in (([good,bad],[bad]),([good,good],[]),([good,good],[good]),
                             ([good,good],[dict(bad,ended=False)]),([bad,bad],[bad])):
            with self.assertRaises(ValueError):
                joint.verified(t,query,prior,failed)

    def test_fresh_names(self):
        names=lambda groups:{t.prompt.splitlines()[0] for t in sum(groups.values(),[])}
        self.assertFalse(names(joint.fresh()) & names(joint.old.holdout()))
        self.assertEqual(len({t.prompt for t in sum(joint.fresh().values(),[])}),60)

    def test_preserve_success_from_each_arm(self):
        panels={k:[SimpleNamespace(name=k)] for k in ("both","old_wording","old_math","old_source","old_added")}
        holdout=joint.fresh()
        spec=dict(repairs=["both","old_wording"],subtraction="old_math")
        record=lambda labels:dict(passed=labels,correct=len(labels),triples=len(labels)//3)
        controls={k:[k] for k in panels}
        metrics={arm:{"fresh_"+k:record([]) for k in holdout} for arm in joint.ARMS}
        metrics["joint"]={**{k:record([k]) for k in panels},
                          **{"fresh_"+k:record(["a","b","c"]) for k in holdout}}
        check=lambda:joint.decide(metrics,controls,panels,holdout,spec)["passed"]
        self.assertTrue(check())
        for arm in joint.ARMS[:-1]:
            metrics[arm]["fresh_math"]=record(["d"])
            self.assertFalse(check())
            metrics[arm]["fresh_math"]=record([])
        controls["both"].append("previous success")
        self.assertFalse(check())

    def test_first_divergence(self):
        from experiments.joint_divergence import divergence
        prefix=[[1,"61",None],[2,"62",None]]
        self.assertEqual(divergence(prefix+[[3],[5]],prefix+[[4],[5]]),([1,2],3,4))
        with self.assertRaises(ValueError):
            divergence(prefix,prefix+[[4]])
