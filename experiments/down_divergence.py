"""Compare matched operator targets with and without verified earlier divergences."""
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_centered as previous
from experiments.down_assignment import (q,paired,DEVELOPMENT,GUARDS,MATCHED,REPAIRS,EXTRA,
    OBSERVED,NESTED,VERIFIED,verify,check,measure_norm)

CASES = [
    ("zone_flags","east","west","The integers encode device flags. Return a mask of flags set in {}.",
     "only one zone","both zones","at least one zone"),
    ("state_delta","before_state","after_state","Given two integer states, return a mask marking the bits {}.",
     "that changed","that are one in both states","that are one in either or both states"),
    ("filter_lanes","lane_x","lane_y","Compute the bitwise {} of two lane masks.",
     "exclusive OR","AND","OR"),
    ("probe_mask","top","bottom","Return an integer mask for sensor bits detected at {}.",
     "exactly one probe","both probes","one or both probes"),
    ("relay_bits","left_bank","right_bank","Two integers encode active relays. Keep the bits active in {}.",
     "one bank but not both","both banks","at least one bank"),
    ("compare_words","first_word","last_word","Return the bitwise {} of these integers.",
     "exclusive disjunction","conjunction","inclusive disjunction"),
    ("test_flags","actual","desired","For two integer bitfields, select positions where {}.",
     "the bits disagree","both bits are one","at least one bit is one"),
    ("access_word","guest_bits","staff_bits","Return the integer mask of permissions held by {}.",
     "exactly one group","both groups","either or both groups"),
]
TRIPLES = [tuple((op,*case[:3],case[3].format(arg)) for op,arg in zip("^&|",case[4:],strict=True))
           for case in CASES]
ARITHMETIC = [
    ("+","head_count","adults","children","Return the sum of both counts."),
    ("-","available_funds","budget","spent","Subtract spent from budget."),
    ("*","grid_cells","width","height","Multiply width by height."),
    ("%","bucket_index","number","divisor","Return the remainder of number divided by divisor."),
]
BANKS = dict(training=DEVELOPMENT,primary=[x for x,_,_ in TRIPLES[:4]],
             confirmation=[x for x,_,_ in TRIPLES[4:]],
             retention=[t for _,a,o in TRIPLES for t in (a,o)]+ARITHMETIC)


def divergences(ids,before,repeat):
    verify(before,repeat)
    result = []
    for task in REPAIRS:
        p = q.prompt(task)
        start = len(ids[p])
        end = len(ids[p+" "+task[2]])
        correct = ids[p+q.canonical(task)]
        observed = before[p]["generated"]
        if (not start<end<len(correct) or correct[:end]!=ids[p+" "+task[2]] or
                correct[:start]!=ids[p] or len(observed)<=end-start or
                any(type(i) is not int or not 0<=i<2**32 for i in observed)):
            raise ValueError("incomplete divergence trace")
        # Only add a row if the reproduced failure left the canonical path
        # before the operator. Never use a model-produced suffix as a label.
        for i in range(start,end):
            if observed[i-start]!=correct[i]:
                result.append((task,i))
                break
    if len(result)!=3:
        raise ValueError("unexpected early divergence count")
    return result


def plan(ids,collect,before,repeat):
    early = divergences(ids,before,repeat)
    _,labels,guards = previous.plan(ids,collect)[0]
    extras = [collect(t,i,i+1,False) for t,i in early]
    return [("operators",labels,guards),("divergence",labels+extras,guards)]


if __name__=="__main__":
    os.environ.setdefault("SLIE_THREADS","4")
    paired.run(*map(Path,sys.argv[1:]),banks=BANKS,repairs=REPAIRS,verify=verify,
               repeat_tasks=DEVELOPMENT,divergence_plan=plan,observed=OBSERVED,compact=True,
               protect_both=True,shared_scores=True,match_norm=True,training_threads=4)
