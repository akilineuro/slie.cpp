from repair_fixture import TokenFixture
import unittest

from experiments.intent_eval import validate,ALL,BANKS,code_task,writer_tasks,q,OPS
from experiments.analyze_intent import summarize,compare_scores,validate_score,gates
from experiments.intent_trial import prompt,choose
from slie_cpp.deployment import _shared_work

class IntentTrial(unittest.TestCase):
    def test_splits(self):
        validate()
        self.assertEqual([len(v) for v in BANKS.values()],[108,24,24,12])
        self.assertEqual(len(set(map(q.prompt,writer_tasks()))),168)
        for t in ALL:
            self.assertNotIn("def ",prompt(t[-1]))
            self.assertEqual(code_task(t[1:4],"&")[0],"&")

    def test_fail_closed(self):
        row = {"prediction":4,"^":2.,"&":3.,"|":4.}
        ops = dict(zip(OPS,(1,2,3)))
        self.assertEqual(validate_score(row,ops),"^")
        for bad in ({"^":float("nan")},{"^":3.},{"^":-1.},{"^":0.},{"prediction":3}):
            with self.assertRaises(ValueError):
                validate_score(row|bad,ops)
        with self.assertRaises(ValueError):
            compare_scores([row],[],ops)

    def test_counterfactual_writer(self):
        tasks = BANKS["primary"][:3]
        def answer(t):
            return dict(raw=q.canonical(t).encode().hex())
        direct = {q.prompt(t):answer(t) for t in tasks}
        writer = {q.prompt(code_task(t[1:4],t[0])):answer(t) for t in tasks}
        rows = {q.prompt(t):{"^":4.,"&":2.,"|":3.,"prediction":2} for t in tasks}
        result = summarize(tasks,dict(base=rows,fit=rows),direct,writer,dict(zip(OPS,(1,2,3))))
        self.assertEqual(result["oracle"],3)
        self.assertEqual(result["fit"]["selected"],1)
        self.assertEqual(result["fit"]["joint"],1)
        self.assertEqual(result["fit"]["code"],1)
        self.assertEqual(result["versus_direct"]["losses"],2)
        self.assertFalse(gates({"primary":result})["primary"])

    def test_prefix_work(self):
        self.assertEqual(_shared_work(b"span 3 1 2 3 4 5\nkeep 3 1 2 3 4\n"),(2,6))
        self.assertEqual(_shared_work(b"fit 1 11 12 13\nkeep 3 11 17 19\n"),(1,5))
        with self.assertRaises(ValueError):
            _shared_work(b"fit 3 7\nkeep 1 7\n")

    def test_permutations(self):
        from experiments.intent_order import ORDERS,template,aggregate
        desc = "Set the chosen bits."
        self.assertEqual(template(ORDERS[0])(desc),prompt(desc))
        variants = {template(order)(desc) for order in ORDERS}
        self.assertEqual(len(variants),6)
        for text in variants:
            self.assertEqual(sorted(text.splitlines()),sorted(prompt(desc).splitlines()))
        with self.assertRaises(ValueError):
            template("&&|")
        ops = dict(zip(OPS,(1,2,3)))
        rows = {order:dict(prediction=1,**{"^":1.,"&":2.,"|":3.}) for order in ORDERS}
        self.assertEqual(aggregate(rows,ops),("^",1))
        rows.popitem()
        with self.assertRaises(ValueError):
            aggregate(rows,ops)

    def test_controller_prefix_policy(self):
        from slie_cpp.deployment import Deployment,LearningWorker,Repair
        from unittest.mock import patch
        d = Deployment(TokenFixture(),"test",mode="assisted")
        fit = Repair("test",1e10,2,(7,11,42),True,True,True,True)
        keep = d.collect(Repair("test",1e10,2,(7,12,43),True,True,True,True,replay_only=True))
        with self.assertRaises(ValueError):
            LearningWorker(d,"tool","model",".",lambda _:None,share_prefix=True)
        with self.assertRaises(ValueError):
            d.fit_final_down("tool","model",".",[],replay_keys=[],share_prefix=1)
        worker = LearningWorker(d,"tool","model",".",lambda _:None,replay_keys=[keep],
                                final_down_seed=42,share_prefix=True)
        with patch.object(d,"fit_final_down",side_effect=OSError("fixture")) as called:
            with self.assertRaises(OSError):
                worker.on_verified(fit)
            self.assertTrue(called.call_args.kwargs["share_prefix"])
