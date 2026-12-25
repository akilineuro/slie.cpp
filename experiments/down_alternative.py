"""Fix a wrong conditional operator while guarding a valid free answer."""
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_balanced as prior
from experiments.down_balanced import NESTED, VERIFIED, OBSERVED, paired, q
from experiments.down_scores import parse

PACKET = prior.TRIPLES[6][1]
PACKET_IDS = [320,2708,609,7729,8,760,320,19427,609,4247,692]
GUARDS = [PACKET]
DEVELOPMENT = prior.DEVELOPMENT + GUARDS
# Only the 16 free-generation failures are eligible for repair credit.
REPAIRS = prior.REPAIRS
EXTRA = prior.EXTRA
CASES = [
    ("access_bits","local","remote","Return an integer mask of permissions enabled {}.",
     "on exactly one side","on both sides","on at least one side"),
    ("event_word","morning","evening","For two integer masks, flag each event that happened {}.",
     "in exactly one of the two periods","in both periods","in either or both periods"),
    ("combine_fields","source","destination","Compute the bitwise {} of the two integers.",
     "exclusive disjunction","conjunction","inclusive disjunction"),
    ("status_flags","client","server","Mark the bits set in {} integer flags.",
     "exactly one of the two","both","at least one of the two"),
    ("word_mask","first_word","second_word","Return the bitwise {} of these integer words.",
     "exclusive OR","AND","inclusive OR"),
    ("audit_bits","earlier","later","Given integer snapshots, mark the bits {}.",
     "whose values changed","set in both snapshots","set in at least one snapshot"),
    ("tag_mask","sender","receiver","Represent tags as integer masks. Keep tags found {}.",
     "at only one endpoint","at both endpoints","at one or both endpoints"),
    ("bus_signals","lane_a","lane_b","Each integer represents active signals. Keep signals active on {}.",
     "one lane but not both","both lanes","at least one lane"),
]
TRIPLES = [tuple((op,*case[:3],case[3].format(arg)) for op,arg in zip("^&|",case[4:],strict=True))
           for case in CASES]
ARITHMETIC = [
    ("+","total_pages","printed","pending","Return the sum of printed and pending pages."),
    ("-","distance_left","distance","covered","Subtract covered from distance."),
    ("*","pixel_count","rows","columns","Return the product of rows and columns."),
    ("%","slot_index","serial","size","Return the remainder when serial is divided by size."),
]
BANKS = dict(training=DEVELOPMENT,primary=[x for x,_,_ in TRIPLES[:4]],
             confirmation=[x for x,_,_ in TRIPLES[4:]],
             retention=[t for _,a,o in TRIPLES for t in (a,o)]+ARITHMETIC)


def verify(before,repeat):
    prior.verify(before,repeat)
    p = q.prompt(PACKET)
    for rows in (before,repeat):
        row = rows[p]
        if (row["generated"]!=PACKET_IDS or bytes.fromhex(row["raw"])!=b" (header & payload) | (payload & header)\n\n"
                or q.bit_truth(PACKET,row) is not True):
            raise ValueError("unverified alternative answer")


def check_operator(cli,model):
    p = q.prompt(PACKET)
    ids = q.encode(cli,model,[PACKET])
    first = len(ids[p+" "+PACKET[2]])
    seq = ids[p+q.canonical(PACKET)][:first+1]
    payload = " ".join(map(str,(first,*seq)))+"\n"
    raw = subprocess.check_output([cli,"score",model,"--batch-ids","--details"],
                                  text=True,input=payload,timeout=60)
    predicted,_ = parse(raw,[first],[seq])[0][0]
    if seq[len(ids[p]):]!=(4247,609) or predicted!=760:
        raise ValueError("conditional AND error did not reproduce")


def plan(ids,collect):
    _,records,guards = prior.plan(ids,collect)[1]
    op = len(ids[q.prompt(PACKET)+" "+PACKET[2]])
    labels = records+[collect(PACKET,op,op+1,False)]
    return [("conditional",labels,guards),("alternative",labels,guards)]


if __name__=="__main__":
    build,model,out = map(Path,sys.argv[1:])
    check_operator(build/"slie",model)
    paired.run(build,model,out,banks=BANKS,repairs=REPAIRS,verify=verify,
               repeat_tasks=DEVELOPMENT,replay_plan=plan,observed=OBSERVED,compact=True,
               protect_both=True,extra_observed=GUARDS,shared_scores=True)
