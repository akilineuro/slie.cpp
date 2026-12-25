import copy
import unittest

from experiments.trajectory import banks, operand_guards, replay_ids
from experiments.trajectory_eval import compare, groups


class TrajectoryTests(unittest.TestCase):
    def test_inputs_separate(self):
        prompts=set()
        for key,batch in groups().items():
            entries={t.prompt for t in batch}
            self.assertEqual(len(entries),len(batch))
            self.assertFalse(prompts & entries,key)
            prompts.update(entries)
        self.assertEqual(len(prompts),120)

    def test_replay_keeps_first_and_terminal_tokens(self):
        batch=banks()["replay"][:3]
        entry={"rows":{}, "traces":{}}
        for t in batch:
            line=f" {t.left} {t.target} {t.right}"
            entry["rows"][t.name]=dict(line=line,ended=True,ok=True,tokens=2)
            entry["traces"][t.name]=[[10,line.encode().hex(),None],[11,"0a",None]]
        encoded={t.prompt:[1,2] for t in batch}
        self.assertEqual(replay_ids(batch,entry,encoded),[[2,1,2,10,11]]*3)
        entry["traces"][batch[0].name][-1][1]="20"
        with self.assertRaises(ValueError):
            replay_ids(batch,entry,encoded)

    def test_operands_exclude_operator_only(self):
        t=banks()["train"][0]
        left=t.prompt+" "+t.left
        line=left+" "+t.target+" "+t.right+"\n"
        encoded={t.prompt:[1,2],left:[1,2,3,4],line:list(range(1,9))}
        record=[4,1,2,3,4,5]
        guards=operand_guards([t],[record],encoded)
        self.assertEqual(guards,[[2,1,2,3,4],[5,1,2,3,4,5,6,7,8]])
        encoded[line][4]=9
        with self.assertRaises(ValueError):
            operand_guards([t],[record],encoded)

    def test_no_netting_of_losses(self):
        base={k:dict(correct=len(ts),triples=len(ts)//3,passed=[t.name for t in ts])
              for k,ts in groups().items()}
        child=copy.deepcopy(base)
        base["votes"]["correct"]-=1
        base["votes"]["passed"].pop()
        base["votes"]["triples"]-=1
        self.assertTrue(compare(base,child)["qualified"])
        child["diagnostic"]["passed"].pop()
        child["diagnostic"]["correct"]-=1
        self.assertFalse(compare(base,child)["qualified"])

    def test_opening_is_distinct_from_wrong_operator(self):
        from experiments.operand_eval import training_paths
        tasks=groups()["train"]
        records=[[3,1,2,3,4] for t in tasks]+[[]]*12+[[2,1,2,3],[]]*len(tasks)
        entry=dict(rows={},traces={})
        for t in tasks:
            entry["rows"][t.name]=dict(ok=True,ended=True)
            entry["traces"][t.name]=[[3,"",None],[4,"",None]]
        entry["traces"][tasks[0].name]=[[7,"",None]]*24
        entry["rows"][tasks[0].name]=dict(ok=False,ended=False)
        entry["traces"][tasks[1].name]=[[3,"",None],[5,"",None]]
        entry["rows"][tasks[1].name]=dict(ok=False,ended=True)
        result=training_paths(records,entry)
        self.assertEqual(result["different_opening"],dict(total=1,correct=0,loops=1))
        self.assertEqual(result["different_operator"],dict(total=1,correct=0,loops=0))
        self.assertEqual(result["matched_operator"],dict(total=46,correct=46,loops=0))
        records[0]=[3,1,2,5,4]
        with self.assertRaises(ValueError):
            training_paths(records,entry)
