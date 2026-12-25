import unittest
from experiments import broad_replay as trial


class BroadReplayTests(unittest.TestCase):
    def setUp(self):
        self.rows={b:{t.name:dict(ended=True,line=trial.exp.answer(t))
                      for t in trial.old.ALL if isinstance(t,trial.exp.Expression)}
                   for b in ("cpu","metal")}

    def test_both_operators_per_argument_pair(self):
        replay=trial.coverage(self.rows)
        self.assertEqual(replay[:6],trial.old.REPLAY)
        self.assertEqual(len(set(replay)),20)
        self.assertTrue(trial.REGRESSIONS.isdisjoint(replay))
        self.assertTrue(set(t.name for t in trial.FRESH).isdisjoint(replay))
        pairs={}
        for n in replay[6:]:
            t=trial.BY_NAME[n]
            pairs.setdefault((t.left,t.right),set()).add(t.target)
        self.assertEqual(len(pairs),7)
        for ops in pairs.values():
            self.assertEqual(ops,{"&","|"})

    def test_unavailable_pair_fails_closed(self):
        for t in trial.old.ALL:
            if isinstance(t,trial.exp.Expression) and t.left=="initial_mask" and t.target=="&":
                if t.name not in trial.REGRESSIONS:
                    self.rows["metal"][t.name]["ended"]=False
        with self.assertRaises(ValueError):
            trial.coverage(self.rows)

    def test_one_backend_disagrees(self):
        first=trial.coverage(self.rows)[6]
        self.rows["cpu"][first]["line"]=" 0"
        self.assertNotIn(first,trial.coverage(self.rows))

    def test_previous_control_scores_remain_protected(self):
        self.assertEqual(len(trial.SCORED),88)
        self.assertEqual(len(set(t.name for t in trial.SCORED)),88)
        self.assertTrue(set(trial.old.SCORED)<=set(trial.SCORED))
        self.assertEqual(len(trial.ALL),len(trial.BY_NAME))
        self.assertEqual(len(trial.ALL),356)


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        from experiments import regression_replay
        self.feedback=regression_replay.feedback
        def blank():
            return {n:dict(ok=False,ended=False,line="") for n in trial.old.BY_NAME}
        self.rows={b:{"base":blank(),"sequence":blank()} for b in ("cpu","metal")}
        for n in trial.REGRESSIONS:
            t=trial.BY_NAME[n]
            for v in self.rows.values():
                v["base"][n]=dict(ended=True,line=trial.exp.answer(t))
                v["sequence"][n]=dict(ended=True,line=f" {t.left} ^ {t.right}")

    def test_matched_evidence(self):
        accepted=self.feedback(self.rows)
        self.assertEqual(set(accepted),trial.REGRESSIONS)
        self.assertEqual(accepted["either_mask_bits"]["witness"]["expected_bit"],1)
        self.assertEqual(accepted["concurrent_bits"]["witness"]["expected_bit"],0)

    def test_semantic_equivalent_is_not_a_loss(self):
        for v in self.rows.values():
            v["sequence"]["either_mask_bits"]["line"]="(first_mask & second_mask) | (first_mask ^ second_mask)"
        self.assertEqual(set(self.feedback(self.rows)),{"concurrent_bits"})

    def test_decline_disagreement_or_unsupported(self):
        for text in ("initial_mask & final_mask","sum(initial_mask)",""):
            self.rows["cpu"]["sequence"]["concurrent_bits"]["line"]=text
            with self.assertRaises(ValueError):
                self.feedback(self.rows)

    def test_missing_backend_or_task(self):
        with self.assertRaises(ValueError):
            self.feedback({"metal":self.rows["metal"]})
        del self.rows["cpu"]["base"]["either_mask_bits"]
        with self.assertRaises(ValueError):
            self.feedback(self.rows)


class ConfirmationTests(unittest.TestCase):
    def test_witnesses(self):
        from experiments.mask_failures import diagnose
        from experiments import confirm_feedback as confirm
        confirm.validate()
        t=confirm.GROUPS["primary"][0]
        def probe(text,ended=True):
            return diagnose(t,dict(line=text,ended=ended))
        for line in ("0","2","(before_bits ^ after_bits).bit_count()"):
            v=probe(line)
            self.assertEqual(v["x"]^v["y"],v["expected"])
            self.assertNotEqual(v["expected"],v["got"])
        for line in ("sum(before_bits ^ after_bits)","sum(1 for b in before_bits)",
                     "sum(1 for x in zip(after_bits, before_bits))",
                     "sum(1 for b in range(8) if before_bits[b] != after_bits[b])",
                     "sum(1 for b in range(len(before_bits)))"):
            self.assertEqual(probe(line)["error"],"TypeError")
        for line in ("before_bits ^ after_bits","sum(1 for b in range(0) if before_bits[b] != 1)",
                     "sum(1 for b in range(5) if b != 1)","call()","(before_bits ^ after_bits).bit_count("):
            self.assertIsNone(probe(line))
        self.assertIsNone(probe("0",False))

    def test_confirmation_needs_greedy_gain(self):
        from experiments import confirm_feedback as confirm
        versions=("base","targeted")
        outputs={b:{k:{t.name:dict(line=" 0",ok=False,tokens=2,ended=True)
                       for t in confirm.ALL} for k in versions} for b in ("cpu","metal")}
        scores={k:{t.name:v for t in confirm.ALL} for k,v in zip(versions,(2.,1.))}
        self.assertFalse(confirm.decide(outputs,scores)["passed"])
        del outputs["cpu"]["base"][confirm.ALL[0].name]
        with self.assertRaises(ValueError):
            confirm.decide(outputs,scores)
