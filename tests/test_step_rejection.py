import json
from pathlib import Path
import tempfile
import unittest
from slie_cpp.step_rejection import diagnostic, summarize


class StepRejection(unittest.TestCase):
    def test_first_failure_and_no_raw_values(self):
        history = [dict(step=i,eligible=True,loss=7-i) for i in range(7)]
        for i in (1,2):
            history[i].update(eligible=False,protection={"private sentinel":dict(passed=False,lost=i-1)})
        for i in (3,4):
            history[i]["native_preflight"] = dict(feasible=False,protected=i==4)
        history[5]["planning_window"] = dict(passed=False)
        history[6].update(eligible=False,protection={},interaction={"private":"data"})
        self.assertEqual(summarize(history),dict(proposed=6,improved_loss=6,first_failure=dict(
            guard_winner=1,guard_margin=1,native_response=1,native_guard=1,planning_window=1,interaction=1)))

    def test_joint_failure_is_not_an_interaction_failure(self):
        steps = [dict(step=i, eligible=i==0, loss=3-i, protection={}) for i in range(3)]
        steps[1]["joint_check"] = dict(repairs_kept=False, floors_kept=True)
        steps[2]["joint_check"] = dict(repairs_kept=True, floors_kept=False)
        self.assertEqual(summarize(steps)["first_failure"], {"joint_repair":1, "joint_floor":1})
        steps[1]["eligible"] = True
        with self.assertRaises(ValueError):
            summarize(steps)

    def test_malformed_diagnostic_is_optional(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"fit_rejected.json"
            for data in (b"{",b"x"*1048577,b'{"history":"private sentinel"}',
                         b'{"history":[{"step":0,"eligible":true,"loss":NaN}]}'):
                path.write_bytes(data)
                self.assertIsNone(diagnostic(path))
            path.write_text(json.dumps(dict(history=[dict(step=0,eligible=True,loss=1)])))
            self.assertEqual(diagnostic(path)["proposed"],0)

    def test_distinct_partial_repairs_do_not_add_to_joint_success(self):
        rows = [dict(repair=True),dict(repair=False),dict(repair=True)]
        steps = [dict(step=i,eligible=True,loss=3-i,margins=v) for i,v in
                 enumerate(([-1,1,-1],[1,1,-1],[0,1,1]))]
        result = summarize(steps,rows)
        self.assertEqual(result["best_positive_margins"],1)
        self.assertEqual(result["all_repairs_positive_steps"],0)
        steps[2]["margins"] = [1.]
        with self.assertRaises(ValueError):
            summarize(steps,rows)
