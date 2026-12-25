"""Fit identical matched operator triples with and without a shared-shift penalty."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_alternative as prior
from experiments.bit_witness import check
from experiments.down_alternative import q,paired,VERIFIED,NESTED

OBSERVED = prior.OBSERVED+prior.GUARDS
GUARDS = VERIFIED+OBSERVED
MATCHED = [t for triple in prior.TRIPLES for t in triple]
DEVELOPMENT = GUARDS+MATCHED
# The masked XOR loses bit 32 when one operand is 2**32 and the other is 0.
NESTED_OUTPUTS = {
    ("audit_bits","^"): " (earlier ^ later) & 0xFFFFFFFF",
    ("audit_bits","|"): " (earlier & later) | (later & earlier)",
    ("tag_mask","|"): " (sender & receiver) | (receiver & sender)",
}
BASELINE = {}
for triple,ops in zip(prior.TRIPLES,("&&&","&&&","^&|","|||","^&|","?|?","&&?","&|&"),strict=True):
    for t,op in zip(triple,ops,strict=True):
        line = NESTED_OUTPUTS.get((t[1],t[0]),f" {t[2]} {op} {t[3]}")
        BASELINE[t] = (line+"\n\n").encode()
REPAIRS = [t for t in MATCHED if not q.semantic_hit(t,{"raw":BASELINE[t].hex()})]
EXTRA = REPAIRS
CASES = [
    ("pair_lights","front_panel","back_panel","The inputs are integer masks. Mark lights on {}.",
     "at exactly one panel","at both panels","at one or both panels"),
    ("change_field","past","present","From two integer states return the bits {}.",
     "that differ between states","set in both states","set in at least one state"),
    ("bus_word","input_word","output_word","Return the bitwise {} of these two integer values.",
     "exclusive OR","AND","inclusive OR"),
    ("capability_bits","reader","writer","Each integer mask encodes features. Include a feature supported by {}.",
     "only one of the two roles","both roles","at least one role"),
    ("zone_word","indoor","outdoor","For each position in these integer masks, output one if {}.",
     "the two bits differ","both bits are one","at least one bit is one"),
    ("enabled_ports","host","guest","Given integer masks, flag ports enabled {}.",
     "on one machine but not both","on both machines","on either or both machines"),
    ("register_bits","reg_a","reg_b","Compute the bitwise {} of two integer registers.",
     "symmetric difference","intersection","union"),
    ("window_mask","first_half","second_half","Inputs are integer masks. Keep channels active during {}.",
     "exactly one half","both halves","at least one half"),
]
TRIPLES = [tuple((op,*case[:3],case[3].format(arg)) for op,arg in zip("^&|",case[4:],strict=True))
           for case in CASES]
ARITHMETIC = [
    ("+","full_price","subtotal","tax","Return the sum of subtotal and tax."),
    ("-","unread_count","messages","read","Subtract read from messages."),
    ("*","volume_units","packs","units","Return the product of packs and units."),
    ("%","array_slot","cursor","capacity","Return the remainder when cursor is divided by capacity."),
]
BANKS = dict(training=DEVELOPMENT,primary=[x for x,_,_ in TRIPLES[:4]],
             confirmation=[x for x,_,_ in TRIPLES[4:]],
             retention=[t for _,a,o in TRIPLES for t in (a,o)]+ARITHMETIC)


def verify(before,repeat):
    for t in DEVELOPMENT:
        p = q.prompt(t)
        row = before[p]
        if t in BASELINE:
            expected = "wrong" if t in REPAIRS else "equivalent"
            if (check(t,bytes.fromhex(row["raw"])).status!=expected
                    or check(t,q.canonical(t).encode()).status!="equivalent"):
                raise ValueError("unverified matched example "+t[1])
        if (row["generated"]!=repeat[p]["generated"] or row["raw"]!=repeat[p]["raw"]
                or not q.correct(t,q.canonical(t)) or q.semantic_hit(t,row)!=(t not in REPAIRS)
                or (t in BASELINE and bytes.fromhex(row["raw"])!=BASELINE[t])
                or (t in VERIFIED and not bytes.fromhex(row["raw"]).startswith(q.canonical(t).encode()))):
            raise ValueError("unverified matched example "+t[1])
    if len(REPAIRS)!=14 or sum(len(before[q.prompt(t)]["generated"]) for t in OBSERVED)!=65:
        raise ValueError("unexpected baseline budget")


def plan(ids,collect):
    labels,guards = [],[]
    for t in MATCHED:
        first = len(ids[q.prompt(t)+" "+t[2]])
        labels.append(collect(t,first,first+1,False))
    for t in VERIFIED:
        p = q.prompt(t)
        guards.append(collect(t,len(ids[p]),len(ids[p+" "+t[2]])+1,True))
    return [("matched_ops",labels,guards),("centered",labels,guards)]


if __name__=="__main__":
    paired.run(*map(Path,sys.argv[1:]),banks=BANKS,repairs=REPAIRS,verify=verify,
               repeat_tasks=DEVELOPMENT,replay_plan=plan,observed=OBSERVED,compact=True,
               protect_both=True,shared_scores=True,center_group="centered")
