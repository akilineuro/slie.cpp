from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from audit_return_replay import correct, decision, fit_check, score, trial


class ReplayChecks(unittest.TestCase):
    def test_losses_cannot_be_offset(self):
        old={k:[False,False,True] for k in ("dev","familiar","novel","retain")}
        new={k:[True,True,True] for k in old}
        self.assertFalse(decision(old,new)[1])
        new["novel"]=[True,True,False]
        self.assertIn("novel loss",decision(old,new)[1])
        new["novel"]=old["novel"]
        self.assertIn("no novel gain",decision(old,new)[1])
        new["retain"].pop()
        with self.assertRaises(ValueError):
            decision(old,new)
        new.pop("retain")
        with self.assertRaises(ValueError):
            decision(old,new)

    def test_strict_completion(self):
        self.assertTrue(correct(" 247\nnext",247))
        for raw in ("247\n"," 247"," 2470\n"," 0247\n"," 247 # comment\n"," 247.\n"," 247; pass\n"):
            self.assertFalse(correct(raw,247))

    def test_bank_separation(self):
        banks=trial.banks()
        self.assertEqual({k:len(v) for k,v in banks.items()},dict(dev=8,replay=8,retain=40,transfer=48))
        prompts=[p for rows in banks.values() for p,n in rows]
        self.assertEqual(len(prompts),len(set(prompts)))
        for q,n in banks["transfer"]:
            self.assertIn(f" = {n}\n",q)
        data={k:[f" {n}\n" for p,n in v] for k,v in banks.items()}
        data.update(controls=[""]*13,prose=[""]*24)
        data["transfer"][1]=" 0\n"
        data["transfer"][3]=" 0\n"
        result=score(data,banks)
        self.assertEqual(sum(result["novel"]),23)
        self.assertEqual(sum(result["familiar"]),23)

    def test_fit_constraints(self):
        fit=dict(parent_id="0"*64,adapter_id="1"*64,seconds=1,initial_nll=.7,training_nll=.5,
                 steps=5,examples=15,targets=35,distilled_targets=40,mean_replay_kl=.02,replay_top1_changes=0)
        fit_check("distill",fit,"0"*64)
        for k,v in (("steps",0),("mean_replay_kl",.02001),("mean_replay_kl",float("nan")),
                    ("replay_top1_changes",1),("distilled_targets",39),("examples",16),("targets",75),
                    ("seconds",float("inf")),("parent_id","3"*64),("adapter_id","1"*63)):
            with self.assertRaises(ValueError):
                fit_check("distill",{**fit,k:v},"0"*64)

    def test_confirmation_checks_binding_without_running_output(self):
        from audit_replay_confirmation import verify
        text="COUNT = 247\nHEIGHT = 528\ndef get_value():\n    return"
        self.assertTrue(verify(text," 247\nignored","COUNT",247))
        with self.assertRaises(ValueError):
            verify(text," 528\n","COUNT",528)
        for bad in (" 247; pass\n"," 247.0\n"," 247 # note\n"," 528\n",
                    " COUNT\n"," 247 + side_effect()\n"," 247","247\n"):
            self.assertFalse(verify(text,bad,"COUNT",247))

    def test_handoff_rejects_crossed_versions(self):
        from replay_handoff import VERSIONS,validate
        from copy import deepcopy
        refs={arm:[letter*8]*48 for arm,letter in zip(VERSIONS,"ab")}
        records=[]
        for j in range(6):
            order=list(VERSIONS[::1 if j%2==0 else -1])
            ticks=[]
            for start in (0,6,12):
                for n in range(1,9):
                    ticks.append([[i,n,refs[order[i//8]][0][0].encode().hex(),"length" if n==8 else None]
                                  for i in range(start,min(16,start+6))])
            states=[[6,2,12,24]]+[[6,0,12,24]]*22+[[0,0,0,0]]
            records.append(dict(order=order,states=states,ticks=ticks,denied=True,boundary=1))
        self.assertEqual(validate(records,refs,dict(slots=768))["distinct"],48)
        for mutate in (lambda x:x["ticks"][8][0].__setitem__(2,"62"),
                       lambda x:x["ticks"][0].pop(),
                       lambda x:x["states"][-1].__setitem__(3,1),
                       lambda x:x.update(denied=False)):
            damaged=deepcopy(records)
            mutate(damaged[0])
            with self.assertRaises(ValueError):
                validate(damaged,refs,dict(slots=768))
