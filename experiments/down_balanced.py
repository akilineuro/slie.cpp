"""Compare XOR supervision with added AND and OR repairs under identical replay."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_contrast as prior
from experiments.down_contrast import NESTED, VERIFIED, GUARDS, paired, q

OBSERVED = prior.OBSERVED + GUARDS
ERRORS = {
    prior.TRIPLES[1][1]: b" east_votes | west_votes\n\n",
    prior.TRIPLES[4][1]: b" urban | rural\n\n",
    prior.TRIPLES[2][1]: b" set(old_ids) & set(new_ids)\n\n",
    prior.TRIPLES[2][2]: b" set(old_ids) | set(new_ids)\n\n",
    prior.TRIPLES[6][2]: b" 0\n\n",
    prior.TRIPLES[1][2]: b" (east_votes & west_votes) | (east_votes & west_votes) |",
}
EXTRA = list(ERRORS)
REPAIRS = prior.REPAIRS + EXTRA
DEVELOPMENT = prior.DEVELOPMENT + EXTRA
CASES = [
    ("port_status","inbound","outbound","Mark ports open in {} direction{}. Inputs are integer masks.",
     ("exactly one",""),("both","s"),("at least one","")),
    ("combine_pixels","layer_a","layer_b","Return an integer with ones where the bit is set in {} inputs.",
     ("exactly one",),("both",),("one or both",)),
    ("permission_word","author","editor","Use integer masks. Keep permissions granted to {}.",
     ("only one of the two roles",),("both roles",),("at least one role",)),
    ("fold_bits","high","low","Return the bitwise {} of the two integer fields.",
     ("exclusive OR",),("AND",),("inclusive OR",)),
    ("signal_bits","sample_a","sample_b","For integer samples return a mask of bits {}.",
     ("whose values differ",),("set in both samples",),("set in either or both samples",)),
    ("schedule_mask","weekday","weekend","These are integer masks. Include slots available {}.",
     ("on only one of the two schedules",),("on both schedules",),("on at least one schedule",)),
    ("packet_flags","header","payload","Set each output bit if the bit is set in {} input integers.",
     ("exactly one of the",),("both",),("one or both",)),
    ("feature_word","stable","preview","Compute the bitwise {} of these two integer masks.",
     ("symmetric difference",),("intersection",),("union",)),
]
TRIPLES = [tuple((op,*case[:3],case[3].format(*args)) for op,args in zip("^&|",case[4:],strict=True))
           for case in CASES]
ARITHMETIC = [
    ("+","combined_time","setup","runtime","Add the setup time and runtime."),
    ("-","available_bytes","capacity","used","Subtract used bytes from capacity."),
    ("*","total_area","height","width","Multiply height by width."),
    ("%","cycle_index","tick","period","Return the remainder when tick is divided by period."),
]
BANKS = dict(training=DEVELOPMENT,primary=[x for x,_,_ in TRIPLES[:4]],
             confirmation=[x for x,_,_ in TRIPLES[4:]],
             retention=[t for _,a,o in TRIPLES for t in (a,o)]+ARITHMETIC)


def verify(before,repeat):
    prior.verify(before,repeat)
    for task,wrong in ERRORS.items():
        p = q.prompt(task)
        if (bytes.fromhex(before[p]["raw"])!=wrong or before[p]["raw"]!=repeat[p]["raw"]
                or before[p]["generated"]!=repeat[p]["generated"] or q.semantic_hit(task,before[p])
                or not q.correct(task,q.canonical(task))):
            raise ValueError("unverified competing operation failure "+task[1])


def plan(ids,collect):
    _,records,guards = prior.plan(ids,collect)[1]
    extra = []
    for t,wrong in ERRORS.items():
        p = q.prompt(t)
        operator = len(ids[p+" "+t[2]])
        start = operator if wrong.startswith((" "+t[2]+" ").encode()) else len(ids[p])
        extra.append(collect(t,start,operator+1,False))
    return [("xor_only",records,guards),("balanced",records+extra,guards)]


if __name__=="__main__":
    paired.run(*map(Path,sys.argv[1:]),banks=BANKS,repairs=REPAIRS,verify=verify,
               repeat_tasks=DEVELOPMENT,replay_plan=plan,observed=OBSERVED,compact=True,
               protect_both=True,shared_scores=True)
