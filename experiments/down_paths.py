"""Protect verified alternative OR expressions without training on evaluation prompts."""
from pathlib import Path
import os
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_divergence as prior
from experiments.down_divergence import (q,paired,DEVELOPMENT,GUARDS,MATCHED,REPAIRS,EXTRA,
    OBSERVED,NESTED,VERIFIED,verify,check,measure_norm,divergences)

CASES = [
    ("room_mask","kitchen","hall","Two integers represent lights. Return the bits enabled in {}.",
     "one room but not both","both rooms","at least one room"),
    ("frame_changes","old_frame","new_frame","Given two integer frames, return the mask of bits {}.",
     "that differ across frames","set in both frames","set in at least one frame"),
    ("word_bits","word_one","word_two","Apply bitwise {} to the two unsigned words.",
     "exclusive OR","AND","OR"),
    ("pin_status","board_a","board_b","Given two integer pin masks, select pins high on {}.",
     "exactly one board","both boards","either or both boards"),
    ("feature_mask","public_bits","private_bits","Given integer feature masks, keep the bits set in {}.",
     "only one mask","both masks","at least one mask"),
    ("mix_registers","reg_low","reg_high","Compute the bitwise {} of these two integers.",
     "exclusive disjunction","conjunction","inclusive disjunction"),
    ("channel_map","primary_map","reserve_map","Each integer represents channels. Mark the channels available on {}.",
     "one link but not both","both links","one or both links"),
    ("scan_bits","prior_scan","next_scan","Two integers encode scans. Output a mask of positions where {}.",
     "the bit changed","both bits are one","at least one bit is one"),
]
TRIPLES = [tuple((op,*case[:3],case[3].format(arg)) for op,arg in zip("^&|",case[4:],strict=True))
           for case in CASES]
ARITHMETIC = [
    ("+","fruit_total","pears","apples","Add the two fruit counts."),
    ("-","book_balance","issued","returned","Subtract returned from issued."),
    ("*","parcel_mass","units","weight","Multiply units by weight."),
    ("%","ring_index","position","length","Return the remainder of position divided by length."),
]
BANKS = dict(training=DEVELOPMENT,primary=[x for x,_,_ in TRIPLES[:4]],
             confirmation=[x for x,_,_ in TRIPLES[4:]],
             retention=[t for _,a,o in TRIPLES for t in (a,o)]+ARITHMETIC)
ALTERNATIVES = tuple(t for t in OBSERVED if t[0]=="|")


def expression(task):
    a,b = task[2:4]
    return f" ({b} & {a}) | ({a} ^ {b})\n"


def verified_path(task,answer):
    if (task not in ALTERNATIVES or task not in DEVELOPMENT or
            check(task,answer.encode()).status!="equivalent" or
            q.bit_truth(task,{"raw":answer.encode().hex()}) is not True):
        raise ValueError("unverified replay expression")


def paths(cli,model,ids,deadline):
    records = []
    for t in ALTERNATIVES:
        p = q.prompt(t)
        answer = expression(t)
        verified_path(t,answer)
        texts = [p+answer.split(" &")[0],p+answer.split(" ^")[0]+" ^",p+answer]
        raw = subprocess.check_output([cli,"tokenize-batch",model],text=True,timeout=30,
            input="".join(s.encode().hex()+"\n" for s in texts))
        start,end,full = [tuple(map(int,line.split())) for line in raw.splitlines()]
        if (not len(ids[p])<len(start)<len(end)<len(full) or full[:len(ids[p])]!=ids[p]
                or full[:len(start)]!=start or full[:len(end)]!=end):
            raise ValueError("misaligned replay boundary")
        records.append(q.Repair(q.SCOPE,deadline,len(start),end,True,True,True,True,replay_only=True))
    return records


def make_plan(cli,model):
    def plan(ids,collect,before,repeat):
        _,labels,guards = prior.plan(ids,collect,before,repeat)[1]
        extra = paths(cli,model,ids,labels[0].expires)
        return [("existing",labels,guards),("paths",labels,guards+extra)]
    return plan


if __name__=="__main__":
    os.environ.setdefault("SLIE_THREADS","4")
    build,model,out = map(Path,sys.argv[1:])
    paired.run(build,model,out,banks=BANKS,repairs=REPAIRS,verify=verify,
               repeat_tasks=DEVELOPMENT,divergence_plan=make_plan(build/"slie",model),observed=OBSERVED,
               compact=True,protect_both=True,shared_scores=True,match_norm=True,training_threads=4)
