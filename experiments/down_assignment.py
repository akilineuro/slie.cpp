"""Compare regular and permutation supervision at fixed final update norm."""
import math
import os
from pathlib import Path
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_centered as previous
from experiments.down_centered import (q,paired,DEVELOPMENT,GUARDS,MATCHED,REPAIRS,EXTRA,
                                       OBSERVED,NESTED,VERIFIED,verify,check)

CASES = [
    ("config_mask","primary","backup","Return a mask of bits enabled in {}.",
     "exactly one integer input","both integer inputs","at least one integer input"),
    ("line_bits","north","south","Inputs are integer masks. Select lines active in {}.",
     "just one region","both regions","one or both regions"),
    ("join_values","alpha","beta","Return the bitwise {} of these two integers.",
     "exclusive disjunction","conjunction","inclusive disjunction"),
    ("record_word","initial","latest","Given two integer readings, set the output bits {}.",
     "that changed between readings","set in both readings","set in either reading or both"),
    ("language_mask","spoken","written","These integer masks describe language skills. Mark languages {}.",
     "with only one of the skills","with both skills","with at least one skill"),
    ("flag_pair","active","pending","Compute the bitwise {} of the two integer flags.",
     "exclusive OR","AND","inclusive OR"),
    ("link_state","upstream","downstream","Use an integer bit mask. Mark links working in {}.",
     "only one direction","both directions","at least one direction"),
    ("mode_bits","manual","automatic","For each bit of the two integer inputs output a one when {}.",
     "the two bits disagree","both bits are set","one or both bits are set"),
]
TRIPLES = [tuple((op,*case[:3],case[3].format(arg)) for op,arg in zip("^&|",case[4:],strict=True))
           for case in CASES]
ARITHMETIC = [
    ("+","all_seats","upper","lower","Add the two seat counts."),
    ("-","free_space","size","occupied","Subtract occupied from size."),
    ("*","total_weight","count","mass","Return count multiplied by mass."),
    ("%","page_offset","address","page_size","Return the remainder when address is divided by page_size."),
]
BANKS = dict(training=DEVELOPMENT,primary=[x for x,_,_ in TRIPLES[:4]],
             confirmation=[x for x,_,_ in TRIPLES[4:]],
             retention=[t for _,a,o in TRIPLES for t in (a,o)]+ARITHMETIC)


def measure_norm(path):
    """Direct reconstruction instead of the trainer's Gram matrix computation."""
    data = path.read_bytes()
    tag,n,m,r,scale = struct.unpack_from("<8sIIIf",data)
    if (tag!=b"SLIEFFN1" or r!=4 or scale!=4 or not m or not n or (n+m)*16+152!=len(data)
            or any(data[88:120])):
        raise ValueError("invalid frozen-base rank-four adapter")
    rows = [struct.unpack_from(f"<{n}f",data,120+i*n*4) for i in range(4)]
    def squares():
        for a,b,c,d in struct.iter_unpack("<4f",data[120+n*16:-32]):
            yield math.fsum((a*x+b*y+c*z+d*w)**2 for x,y,z,w in zip(*rows,strict=True))
    norm = math.sqrt(math.fsum(squares()))
    if not abs(norm-0.1)<=1e-7:
        raise ValueError("unexpected update size")
    return norm


def plan(ids,collect):
    _,labels,guards = previous.plan(ids,collect)[0]
    return [("plain",labels,guards),("assignment",labels,guards)]


if __name__=="__main__":
    # Keep the full-sequence scoring reductions consistent with qualification.
    os.environ.setdefault("SLIE_THREADS","4")
    paired.run(*map(Path,sys.argv[1:]),banks=BANKS,repairs=REPAIRS,verify=verify,
               repeat_tasks=DEVELOPMENT,replay_plan=plan,observed=OBSERVED,compact=True,
               protect_both=True,shared_scores=True,match_norm=True)
