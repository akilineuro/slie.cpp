from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from audit_replay_cycles import outcomes, change, trial, validate_fit


class ReplayCycles(unittest.TestCase):
    def setUp(self):
        self.banks=trial.tasks()
        self.data={k:[f" {n}\n" for _,n in bank] for k,bank in self.banks.items()}
        self.data.update(controls=[""]*13,prose=[""]*24)

    def test_no_held_out_examples_in_replay(self):
        self.data["dev"][0]=" 1\n"
        self.data["replay"][1]=" 7\n"
        self.data["second"][3]=" 6\n"
        for cycle,expected,kept in ((1,"dev",7),(2,"second",14)):
            repair,replay=trial.examples(self.data,cycle)
            self.assertEqual(len(repair),1)
            self.assertIn(repair[0][0],dict(self.banks[expected]))
            self.assertEqual(len(replay),kept)
            self.assertTrue(set(dict(replay))<=set(dict(self.banks["replay"]+self.banks["dev"])))
            self.assertFalse(set(dict(replay))&set(dict(repair)))

    def test_task_switch_and_score(self):
        flags=outcomes(self.data,self.banks)
        self.assertEqual(sum(flags["fresh_familiar"]),24)
        self.data["fresh"][2]=" 438.\n"
        bad=outcomes(self.data,self.banks)
        self.assertEqual(change(flags,bad,2)["losses"],1)
        self.assertEqual(change(bad,flags,2)["missing"],["second","fresh_familiar"])
        self.banks["fresh"][0]=(self.banks["fresh"][0][0],12)
        with self.assertRaises(ValueError):
            outcomes(self.data,self.banks)

    def test_no_loss_offset(self):
        base=dict(dev=[True,False],second=[False],fresh_familiar=[True,False],fresh_novel=[False])
        child=dict(dev=[True,True],second=[True],fresh_familiar=[False,True],fresh_novel=[True])
        for stage in (1,2):
            comparison=change(base,child,stage)
            self.assertEqual(comparison["losses"],1)
            self.assertFalse(comparison["missing"])

    def test_ancestry_and_replay(self):
        fit=dict(parent_id="a",adapter_id="b",initial_nll=1,training_nll=.7,steps=7,examples=10,
                 targets=10,distilled_targets=40,replay_top1_changes=0,mean_replay_kl=.019,
                 margin_projections=5,kl_projections=1)
        validate_fit(fit,"a",2,8)
        for field,value in (("parent_id","z"),("targets",15),("distilled_targets",35),
                            ("training_nll",float("nan")),("mean_replay_kl",.021),("steps",0)):
            with self.assertRaises(ValueError):
                validate_fit({**fit,field:value},"a",2,8)

    def test_loss_binding(self):
        from replay_cycle_loss import losses
        header="row position adapter target predicted nll piece_hex"
        rows=[[1,9,2]]
        lines=[header,"0\t1\tbase\t2\t9\t1.25\tab","0\t1\tchild\t2\t2\t0.75\t"]
        self.assertEqual(losses(lines,rows,["fresh"],["child"]),{"fresh":[.75]})
        for broken in (lines[:-1],lines+lines[1:],lines[:1]+lines[:0:-1],
                       lines[:2]+[lines[2].replace("0.75","nan")],
                       lines[:2]+[lines[2].replace("child","other")]):
            with self.assertRaises(ValueError):
                losses(broken,rows,["fresh"],["child"])

    def test_sibling_split(self):
        from sibling_replay import split
        self.data["dev"][1]=" 0\n"
        errors,replay=split(self.data)
        self.assertEqual(len(errors),1)
        self.assertEqual(len(replay),15)
        self.assertEqual(set(dict(errors))|set(dict(replay)),set(dict(self.banks["dev"]+self.banks["replay"])))
        self.data["replay"][0]=" 0\n"
        with self.assertRaises(ValueError):
            split(self.data)

    def test_first_mismatch(self):
        from replay_token_changes import classify
        self.assertEqual(classify([(1,1)]*5),"match")
        for i,kind in enumerate(("space","digit","digit","digit","newline")):
            self.assertEqual(classify([(1,1)]*i+[(1,2)]*(5-i)),kind)

    def test_line_and_token_boundaries(self):
        from replay_token_changes import classify
        from audit_replay_blind import verdict
        seq=[(220,220),(7,7),(198,271)]
        self.assertEqual(classify(seq),"newline")
        self.assertEqual(classify(seq,equivalent=True),"match")
        self.assertEqual(classify(seq[:2]+[(198,220)],equivalent=True),"newline")
        prompt="PANEL_COUNT = 693\nPANEL_DEPTH = 852\ndef f():\n    # PANEL_COUNT\n    return"
        for text,expected in ((" 693\n\n",(True,True)),(" 693 # note\n",(False,True)),
                              (" 6930\n",(False,False)),(" 693",(False,False)),
                              (" 693.1\n",(False,False)),(" 852\n",(False,False))):
            self.assertEqual(verdict(prompt,693,text),expected)
