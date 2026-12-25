"""Compare operator labels with supervision beginning at the first divergent token."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_paired as paired
from experiments.down_paired import q

REPAIRS = paired.PRIMARY[2:] + paired.CONFIRM[1:3]
# The first expression tries to zip integers. The second and fourth are
# incomplete within the decode budget. The third gives 1 for (1,1), expected 0.
ERRORS = [
    b" sum(front & rear for front, rear in zip(front, rear))\n\n",
    b" sum(1 for bit in range(start_bits, end_bits + 1)",
    b" (high_bits & low_bits) ^ (high_bits ^ low_bits)\n\n",
    b" [1 if west[i] != east[i] else 0 for i in",
]
REPLAY = [
    ("&","shared_entry","front","rear","Return an integer marking the bits set in both inputs."),
    ("&","stable_bits","start_bits","end_bits","Return an integer with ones wherever both bit patterns have ones."),
    ("&","matched_pins","high_bits","low_bits","Find the overlapping positions of two integer bitfields."),
    ("&","shared_ports","west","east","For each bit return one if both integer inputs have a one there."),
]
PRIMARY = [
    ("^","detect_flips","before","after","Return an integer marking every bit that changed between the two inputs."),
    ("^","unique_signal","left_word","right_word","For each bit set the output if exactly one integer has that bit set."),
    ("^","exclusive_slots","blue","green","Find the non-overlapping positions in two integer masks."),
    ("^","unequal_bits","a","b","Return an integer with a one at each position where the inputs differ."),
]
CONFIRM = [
    ("^","mark_conflicts","north","south","For each bit return one when the two integers disagree."),
    ("^","changed_flags","initial","final","Return an integer mask marking the flags that have flipped."),
    ("^","single_vote","yes_bits","no_bits","Return the bits set in exactly one of the two integer masks."),
    ("^","distinct_lanes","rx","tx","Find the non-overlapping bits in these two integer registers."),
]
RETENTION = [
    ("&","shared_signal","left_word","right_word","For each bit set the output if both integers have that bit set."),
    ("&","common_slots","blue","green","Find the overlapping positions in two integer masks."),
    ("&","joint_vote","yes_bits","no_bits","Return the bits set in both of the two integer masks."),
    ("&","common_lanes","rx","tx","Find the overlapping bits in these two integer registers."),
    ("|","combine_flags","initial","final","Return the bitwise OR of the two integer masks."),
    ("|","all_signals","north","south","Compute the bitwise union of these integer flags."),
    ("+","total_stock","local","remote","Add the item counts from the two warehouses."),
    ("-","balance_left","balance","cost","Subtract cost from the balance."),
]
BANKS = dict(training=REPAIRS+REPLAY,primary=PRIMARY,confirmation=CONFIRM,retention=RETENTION)


def verify(before,repeat):
    for t,expected in zip(REPAIRS,ERRORS,strict=True):
        p = q.prompt(t)
        if (before[p]["raw"] != repeat[p]["raw"] or bytes.fromhex(before[p]["raw"]) != expected
                or q.hit(t,before[p]) or not q.correct(t,q.canonical(t))):
            raise ValueError("unexpected failure trace for "+t[1])


def plan(ids,collect):
    guards,operators,spans = [],[],[]
    for task in REPLAY+REPAIRS:
        p = q.prompt(task)
        start = len(ids[p])
        op = len(ids[p+" "+task[2]])
        if op <= start:
            raise ValueError("missing operand")
        if task in REPLAY:
            guards.append(collect(task,start,op+1,True))
        else:
            operators.append(collect(task,op,op+1,False))
            spans.append(collect(task,start,op+1,False))
    return guards,[("operator",operators),("span",spans)]


if __name__=="__main__":
    paired.run(*map(Path,sys.argv[1:]),banks=BANKS,repairs=REPAIRS,verify=verify,make_plan=plan)
