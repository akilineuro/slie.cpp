"""Test adding a complete, verified nested AND trace to simple replay."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_replay as previous
from experiments.down_replay import REPAIRS, VERIFIED, paired, span, q

NESTED = previous.RETENTION[0]
# Independently decoded with slie token-pieces on the pinned GGUF.
NESTED_IDS = [320,1151,20034,609,6176,20034,8,760,320,13250,20034,609,2518,20034,692]
DEVELOPMENT = REPAIRS + VERIFIED + [NESTED]
PRIMARY = [
    ("^","different_states","past","present","Return the bit mask of changes between two integer states."),
    ("^","solo_feature","alpha_bits","beta_bits","Set each result bit if exactly one of the two integers has that bit set."),
    ("^","separate_channels","read_mask","send_mask","Find the non-overlapping bits of these integer channel masks."),
    ("^","single_device","desktop","mobile","Keep an option if only one device supports it. Both inputs are integer masks."),
]
CONFIRM = [
    ("^","toggle_flags","original","current","Return an integer flag mask indicating which bits have changed."),
    ("^","nonshared_access","first_mask","second_mask","Keep the non-overlapping bits in the two integer access masks."),
    ("^","exclusive_events","up_bits","down_bits","For each bit set the output when only one integer input has a one there."),
    ("^","distinct_nodes","left","right","Return an integer containing bits present in exactly one of the inputs."),
]
RETENTION = [
    ("&","shared_feature","alpha_bits","beta_bits","Set each result bit if both integers have that bit set."),
    ("&","joint_channels","read_mask","send_mask","Find the overlapping bits of these integer channel masks."),
    ("&","common_access","first_mask","second_mask","Keep the overlapping bits in the two integer access masks."),
    ("&","joint_events","up_bits","down_bits","For each bit set the output when both integer inputs have a one there."),
    ("|","all_devices","desktop","mobile","Compute the bitwise union of the two integer masks."),
    ("|","reachable_nodes","left","right","Return the bitwise OR of these two integers."),
    ("+","total_distance","outbound","inbound","Add the two travel distances."),
    ("-","time_left","duration","elapsed","Return duration minus elapsed time."),
]
BANKS = dict(training=DEVELOPMENT,primary=PRIMARY,confirmation=CONFIRM,retention=RETENTION)


def verify(before,repeat):
    span.verify(before,repeat)
    for task in VERIFIED+[NESTED]:
        p = q.prompt(task)
        row = before[p]
        if (not q.semantic_hit(task,row) or row["raw"]!=repeat[p]["raw"]
                or row["generated"]!=repeat[p]["generated"]):
            raise ValueError("baseline response changed")
        raw = bytes.fromhex(row["raw"])
        if task==NESTED:
            if raw!=b" (red_bits & green_bits) | (green_bits & red_bits)\n\n" or row["generated"]!=NESTED_IDS:
                raise ValueError("unexpected nested trace")
        elif not raw.startswith(q.canonical(task).encode()):
            raise ValueError("unexpected simple trace")


def plan(ids,collect):
    def rows(tasks,replay):
        return [collect(t,len(ids[q.prompt(t)]),len(ids[q.prompt(t)+" "+t[2]])+1,replay) for t in tasks]
    repairs,guards = rows(REPAIRS,False),rows(VERIFIED,True)
    return [("simple",repairs,guards),("mixed",repairs,guards)]


if __name__=="__main__":
    paired.run(*map(Path,sys.argv[1:]),banks=BANKS,repairs=REPAIRS,verify=verify,
               repeat_tasks=DEVELOPMENT,replay_plan=plan,observed=[NESTED],compact=True)
