"""Compare AND replay with AND plus observed OR answers under identical XOR supervision."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_combined as previous
from experiments.down_combined import REPAIRS, NESTED, VERIFIED, mixed, paired, q

UNIONS = previous.RETENTION[6:8]+mixed.RETENTION[4:6]
UNION_IDS = [
    [320,1118,18233,760,11515,1413,692],
    [8970,760,11223,271],
    [17505,760,6371,271],
    [2115,760,1290,271],
]
DEVELOPMENT = previous.DEVELOPMENT+UNIONS
PRIMARY = [
    ("^","distinct_assets","public_mask","private_mask","Return the non-overlapping bits of these two integer asset masks."),
    ("^","single_source","local","remote","Set a bit if exactly one of the two integer sources has it set."),
    ("^","exclusive_lights","day_bits","night_bits","Keep the bits present in either integer but not both."),
    ("^","difference_mask","saved","active","Mark positions that changed between these two integer masks."),
    ("^","one_copy","primary","backup","Include an item when only one integer bitmap contains its bit."),
    ("^","flipped_inputs","in_a","in_b","Return the integer with ones wherever the inputs disagree bit by bit."),
]
CONFIRM = [
    ("^","single_port","inbound","outbound","For each bit set the output when exactly one integer has a one there."),
    ("^","independent_flags","fast_flags","safe_flags","Find the non-overlapping bits in two integer flag words."),
    ("^","one_region","north_mask","south_mask","Include each bit that is set in only one of these integer masks."),
    ("^","revised_switches","was","now","Find which switch bits have flipped between the two integer readings."),
    ("^","unique_groups","g1","g2","Return an integer representing the symmetric difference of the two bit sets."),
    ("^","unmatched_features","desktop_bits","server_bits","Keep a feature bit if it belongs to one integer input but not both."),
]
INTERSECTIONS = [
    ("&","common_assets","public_mask","private_mask","Return the overlapping bits of these two integer asset masks."),
    ("&","both_sources","local","remote","Set a bit if both integer sources have it set."),
    ("&","shared_lights","day_bits","night_bits","Keep the bits present in both integers."),
    ("&","dual_port","inbound","outbound","For each bit set the output when both integers have a one there."),
    ("&","mutual_flags","fast_flags","safe_flags","Find the overlapping bits in two integer flag words."),
    ("&","joint_region","north_mask","south_mask","Include each bit that is set in both of these integer masks."),
]
OR_CONTROLS = [
    ("|","all_assets","public_mask","private_mask","Return the bitwise union of these two integer asset masks."),
    ("|","either_source","local","remote","Set a bit if at least one integer source has it set."),
    ("|","any_lights","day_bits","night_bits","Keep the bits present in either integer or both."),
    ("|","port_union","inbound","outbound","Return the bitwise union of both integers."),
    ("|","combine_modes","fast_flags","safe_flags","Combine the two integer flag words using bitwise OR."),
    ("|","both_regions","north_mask","south_mask","Include each bit that is set in at least one of these integer masks."),
]
ARITHMETIC = [
    ("+","net_mass","payload","container","Add the two masses together."),
    ("-","remaining_fuel","initial","burned","Subtract burned fuel from the initial amount."),
    ("*","gross_pay","hours","rate","Multiply hours by the hourly rate."),
    ("%","wrap_index","position","size","Return the remainder from dividing position by size."),
]
BANKS = dict(training=DEVELOPMENT,primary=PRIMARY,confirmation=CONFIRM,
             retention=INTERSECTIONS+OR_CONTROLS+ARITHMETIC)


def verify(before,repeat):
    previous.verify(before,repeat)
    for i,(t,expected) in enumerate(zip(UNIONS,UNION_IDS,strict=True)):
        p = q.prompt(t)
        raw = (b" (arrivals | departures)\n\n" if not i else (q.canonical(t)+"\n").encode())
        for records in (before,repeat):
            if (records[p]["generated"]!=expected or bytes.fromhex(records[p]["raw"])!=raw
                    or not q.semantic_hit(t,records[p])):
                raise ValueError("OR baseline changed")


def plan(ids,collect):
    _,repairs,guards = previous.plan(ids,collect)[1]
    return [("and_only",repairs,guards),("and_or",repairs,guards)]


if __name__=="__main__":
    paired.run(*map(Path,sys.argv[1:]),banks=BANKS,repairs=REPAIRS,verify=verify,
               repeat_tasks=DEVELOPMENT,replay_plan=plan,observed=[NESTED],compact=True,
               protect_both=True,extra_observed=UNIONS)
