"""Test independent one-nat margins against joint assignment at fixed update size."""
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_assignment as previous
from experiments.down_assignment import (q,paired,DEVELOPMENT,GUARDS,MATCHED,REPAIRS,EXTRA,
    OBSERVED,NESTED,VERIFIED,verify,check,measure_norm)

CASES = [
    ("switch_pattern","morning","evening","Two integers encode switch positions. Return the bits {}.",
     "that differ between the two times","on at both times","on at either time or both"),
    ("port_flags","uplink","downlink","Compute the bitwise {} of the two port masks.",
     "exclusive OR","AND","OR"),
    ("audit_word","expected","observed","For two integer masks, retain positions where {}.",
     "exactly one bit is set","both bits are set","at least one bit is set"),
    ("merge_panels","front_panel","rear_panel","Return the integer mask of lights active on {}.",
     "one panel but not both","both panels","at least one panel"),
    ("signal_map","indoors","outdoors","Each argument is an integer bit mask. Mark signals received {}.",
     "in exactly one location","in both locations","in one or both locations"),
    ("fold_registers","reg_a","reg_b","Apply bitwise {} to the two integer registers.",
     "exclusive disjunction","conjunction","inclusive disjunction"),
    ("sample_bits","start_word","end_word","The inputs are unsigned integers. Return the mask of bits {}.",
     "whose values changed","set at both endpoints","set at one or both endpoints"),
    ("trace_flags","local","remote","For two integer flag sets return the flags present in {}.",
     "exactly one set","both sets","at least one set"),
]
TRIPLES = [tuple((op,*case[:3],case[3].format(arg)) for op,arg in zip("^&|",case[4:],strict=True))
           for case in CASES]
ARITHMETIC = [
    ("+","combined_hours","day","night","Add the two counts of hours."),
    ("-","open_tickets","filed","closed","Subtract closed from filed."),
    ("*","box_items","boxes","per_box","Return boxes multiplied by per_box."),
    ("%","row_slot","index","height","Return the remainder when index is divided by height."),
]
BANKS = dict(training=DEVELOPMENT,primary=[x for x,_,_ in TRIPLES[:4]],
             confirmation=[x for x,_,_ in TRIPLES[4:]],
             retention=[t for _,a,o in TRIPLES for t in (a,o)]+ARITHMETIC)


def plan(ids,collect):
    _,labels,guards = previous.plan(ids,collect)[0]
    return [("assignment",labels,guards),("margin",labels,guards)]


if __name__=="__main__":
    os.environ.setdefault("SLIE_THREADS","4")
    paired.run(*map(Path,sys.argv[1:]),banks=BANKS,repairs=REPAIRS,verify=verify,
               repeat_tasks=DEVELOPMENT,replay_plan=plan,observed=OBSERVED,compact=True,
               protect_both=True,shared_scores=True,match_norm=True)
