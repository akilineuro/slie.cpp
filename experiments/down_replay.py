"""Same XOR repairs, equal AND replay budgets, different development examples."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_span as span
from experiments.down_span import REPAIRS, paired, q

VERIFIED = [q.REPLAY[-1],span.RETENTION[0],span.RETENTION[2],span.RETENTION[3]]
DEVELOPMENT = REPAIRS + span.REPLAY + VERIFIED
PRIMARY = [
    ("^","one_channel","red_bits","green_bits","For each bit set the result when exactly one channel has a one there."),
    ("^","changed_rows","old","new","Build an integer with ones in positions where the two values differ."),
    ("^","separate_modes","input_mask","output_mask","Find the non-overlapping bits of these two integer mode masks."),
    ("^","exclusive_tags","east","west","Return the integer marking bits enabled on only one side."),
]
CONFIRM = [
    ("^","lone_permission","user_flags","role_flags","Include a flag if it is set in exactly one of the two integer arguments."),
    ("^","flip_positions","source","target","Mark the bit positions that changed between two integers."),
    ("^","separate_ranges","lower","upper","Find the non-overlapping positions of these two integer masks."),
    ("^","mismatched_lines","tx_bits","rx_bits","For each bit return one when the two integer registers disagree there."),
]
RETENTION = [
    ("&","joint_channel","red_bits","green_bits","For each bit set the result when both channels have a one there."),
    ("&","common_modes","input_mask","output_mask","Find the overlapping bits of these two integer mode masks."),
    ("&","common_permission","user_flags","role_flags","Include a flag if it is set in both of the two integer arguments."),
    ("&","shared_ranges","lower","upper","Find the overlapping positions of these two integer masks."),
    ("|","combined_tags","east","west","Return the bitwise OR of the two integer masks."),
    ("|","union_lines","tx_bits","rx_bits","Compute the bitwise union of the two integer registers."),
    ("+","combined_fees","base_fee","extra_fee","Add the two fees and return the total."),
    ("-","available_space","capacity","occupied","Return capacity minus occupied space."),
]
BANKS = dict(training=DEVELOPMENT,primary=PRIMARY,confirmation=CONFIRM,retention=RETENTION)


def verify(before, repeat):
    span.verify(before,repeat)
    for t in span.REPLAY + VERIFIED:
        p = q.prompt(t)
        row = before[p]
        if row["raw"]!=repeat[p]["raw"] or q.hit(t,row)!=(t in VERIFIED):
            raise ValueError("replay classification changed for "+t[1])
        if t in VERIFIED and not bytes.fromhex(row["raw"]).startswith(q.canonical(t).encode()):
            raise ValueError("canonical prefix not reproduced")


def plan(ids,collect):
    def rows(tasks,replay):
        result = []
        count = 0
        for t in tasks:
            p = q.prompt(t)
            first = len(ids[p])
            end = len(ids[p+" "+t[2]])+1
            if end<=first+1:
                raise ValueError("missing first operand")
            count += end-first
            result.append(collect(t,first,end,replay))
        if count!=10:
            raise ValueError("unexpected position budget")
        return result
    repairs = rows(REPAIRS,False)
    return [("matched",repairs,rows(span.REPLAY,True)),("verified",repairs,rows(VERIFIED,True))]


if __name__=="__main__":
    paired.run(*map(Path,sys.argv[1:]),banks=BANKS,repairs=REPAIRS,verify=verify,
               repeat_tasks=DEVELOPMENT,replay_plan=plan)
