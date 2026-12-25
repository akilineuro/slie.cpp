"""Compare expression-only repairs with a combination of expressions and operators."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_mixed as mixed
from experiments.down_mixed import paired, q, NESTED, VERIFIED

OPERATORS = mixed.PRIMARY[2:]+[mixed.CONFIRM[1],mixed.CONFIRM[3]]
REPAIRS = mixed.REPAIRS+OPERATORS
DEVELOPMENT = REPAIRS+VERIFIED+[NESTED]
PRIMARY = [
    ("^","unique_caps","host_mask","guest_mask","Keep non-overlapping bits in the two integer capability masks."),
    ("^","single_team","amber","violet","Return an integer marking the bits set in exactly one team roster."),
    ("^","changes_since","snapshot","live","Set the bits where these two integer values differ."),
    ("^","one_way","arrivals","departures","Include each bit if present in one integer but not in both."),
    ("^","lone_sensor","cold_bits","warm_bits","For each bit set the result if only one of the two integers has that bit enabled."),
    ("^","difference_word","word_a","word_b","Return the bitwise symmetric difference of two integers."),
]
CONFIRM = [
    ("^","exclusive_zones","allowed","blocked","Return the non-overlapping portions of the two integer zone masks."),
    ("^","single_holder","admin_flags","staff_flags","Include a flag if exactly one of the two groups has it. The arguments are integer masks."),
    ("^","detect_updates","earlier","later","Produce an integer mask with ones wherever the two bit patterns disagree."),
    ("^","independent_parts","top_mask","bottom_mask","Select each bit that occurs in only one of these integer masks."),
    ("^","odd_signals","left_input","right_input","For every bit return one if precisely one input bit is one."),
    ("^","differing_flags","enabled","requested","A flag should be set when it appears in either integer but not both."),
]
RETENTION = [
    ("&","common_caps","host_mask","guest_mask","Keep overlapping bits in the two integer capability masks."),
    ("&","both_teams","amber","violet","Return an integer marking the bits set in both team rosters."),
    ("&","joint_sensor","cold_bits","warm_bits","For each bit set the result if both integers have that bit enabled."),
    ("&","common_zones","allowed","blocked","Return the overlapping portions of the two integer zone masks."),
    ("&","shared_holders","admin_flags","staff_flags","Include a flag if both groups have it. The arguments are integer masks."),
    ("&","common_parts","top_mask","bottom_mask","Select each bit that occurs in both integer masks."),
    ("|","all_trips","arrivals","departures","Return the bitwise union of both integers."),
    ("|","merge_flags","enabled","requested","Combine two integer masks using bitwise OR."),
    ("+","total_items","in_stock","on_order","Add the two item counts."),
    ("-","vacancies","seats","booked","Subtract booked seats from the number of seats."),
    ("*","tile_area","width","height","Multiply width by height."),
    ("%","bucket_index","item","count","Return the remainder when item is divided by count."),
]
BANKS = dict(training=DEVELOPMENT,primary=PRIMARY,confirmation=CONFIRM,retention=RETENTION)


def verify(before,repeat):
    mixed.verify(before,repeat)
    for t in DEVELOPMENT:
        p = q.prompt(t)
        if before[p]["generated"]!=repeat[p]["generated"]:
            raise ValueError("development token mismatch")
    for t,op in zip(OPERATORS,"&&&|",strict=True):
        p = q.prompt(t)
        expected = q.canonical(t).replace(" ^ ",f" {op} ").encode()
        raw = bytes.fromhex(before[p]["raw"])
        if (before[p]["raw"]!=repeat[p]["raw"] or not raw.startswith(expected)
                or q.semantic_hit(t,before[p]) or not q.correct(t,q.canonical(t))):
            raise ValueError("operator failure changed")


def plan(ids,collect):
    _,expressions,guards = mixed.plan(ids,collect)[0]
    extra = []
    for t in OPERATORS:
        start = len(ids[q.prompt(t)+" "+t[2]])
        extra.append(collect(t,start,start+1,False))
    return [("expressions",expressions,guards),("combined",expressions+extra,guards)]


if __name__=="__main__":
    paired.run(*map(Path,sys.argv[1:]),banks=BANKS,repairs=REPAIRS,verify=verify,
               repeat_tasks=DEVELOPMENT,replay_plan=plan,observed=[NESTED],compact=True,protect_both=True)
