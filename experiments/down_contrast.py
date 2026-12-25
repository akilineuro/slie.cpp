"""Test paired development examples and fresh instruction-only changes."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_union as prior
from experiments.down_union import NESTED, UNIONS, VERIFIED, paired, q

EXTRA = prior.CONFIRM[:2]
GUARDS = prior.INTERSECTIONS[3:5]+prior.OR_CONTROLS[3:5]
REPAIRS = prior.REPAIRS+EXTRA
DEVELOPMENT = prior.DEVELOPMENT+EXTRA+GUARDS
OBSERVED = [NESTED]+UNIONS
# Within each triple even the function name stays fixed.
CASES = [
    ("channel_mask","rx_flags","tx_flags",
     "Keep the non-overlapping bits of these two integer masks.",
     "Keep the overlapping bits of these two integer masks.",
     "Keep every bit set in either or both of these two integer masks."),
    ("voter_bits","east_votes","west_votes",
     "For each bit set the result when exactly one input has a one there.",
     "For each bit set the result when both inputs have a one there.",
     "For each bit set the result when at least one input has a one there."),
    ("membership","old_ids","new_ids",
     "Treat the inputs as integer masks. Include an ID if present in only one mask.",
     "Treat the inputs as integer masks. Include an ID if present in both masks.",
     "Treat the inputs as integer masks. Include an ID if present in at least one mask."),
    ("route_word","uplink","downlink",
     "Return the bitwise symmetric difference of the two integers.",
     "Return the bitwise intersection of the two integers.",
     "Return the bitwise union of the two integers."),
    ("zone_flags","urban","rural",
     "Set an output bit if exactly one of the two integer flags has that bit set.",
     "Set an output bit if both integer flags have that bit set.",
     "Set an output bit if one or both integer flags have that bit set."),
    ("filter_word","allow_mask","deny_mask",
     "Find the non-overlapping positions of these integer bit masks.",
     "Find the overlapping positions of these integer bit masks.",
     "Find the union of these integer bit masks."),
    ("processor_state","prev_bits","next_bits",
     "Return an integer mask marking bits that changed between the states.",
     "Return an integer mask marking bits set in both states.",
     "Return an integer mask marking bits set in at least one state."),
    ("permission_bits","team","individual",
     "Include a permission if one group has it but not both. Inputs are integer masks.",
     "Include a permission if both groups have it. Inputs are integer masks.",
     "Include a permission if either group or both have it. Inputs are integer masks."),
]
TRIPLES = [tuple((op,*case[:3],description) for op,description in zip("^&|",case[3:],strict=True))
           for case in CASES]
PRIMARY = [x for x,_,_ in TRIPLES[:4]]
CONFIRM = [x for x,_,_ in TRIPLES[4:]]
ARITHMETIC = [
    ("+","line_total","goods","shipping","Return the sum of the two amounts."),
    ("-","empty_slots","total","filled","Return the number of slots left after subtracting filled from total."),
    ("*","compute_cost","quantity","price","Multiply the quantity by the price."),
    ("%","ring_position","offset","length","Return the remainder when offset is divided by length."),
]
BANKS = dict(training=DEVELOPMENT,primary=PRIMARY,confirmation=CONFIRM,
             retention=[t for _,a,o in TRIPLES for t in (a,o)]+ARITHMETIC)


def verify(before,repeat):
    prior.verify(before,repeat)
    for t in EXTRA+GUARDS:
        p = q.prompt(t)
        expected = q.canonical(t).replace(" ^ "," & ").encode()+b"\n"
        if (before[p]["generated"]!=repeat[p]["generated"] or before[p]["raw"]!=repeat[p]["raw"]
                or bytes.fromhex(before[p]["raw"])!=expected or q.semantic_hit(t,before[p])!=(t in GUARDS)):
            raise ValueError("unverified contrast example")
    if sum(len(before[q.prompt(t)]["generated"]) for t in GUARDS)!=20:
        raise ValueError("unexpected replay budget")


def plan(ids,collect):
    _,records,guards = prior.plan(ids,collect)[1]
    additional = []
    for t in EXTRA:
        start = len(ids[q.prompt(t)+" "+t[2]])
        additional.append(collect(t,start,start+1,False))
    return [("unpaired",records,guards),("contrast",records+additional,guards)]


if __name__=="__main__":
    paired.run(*map(Path,sys.argv[1:]),banks=BANKS,repairs=REPAIRS,verify=verify,
               repeat_tasks=DEVELOPMENT,replay_plan=plan,observed=OBSERVED,compact=True,
               protect_both=True,extra_observed=GUARDS,shared_scores=True)
