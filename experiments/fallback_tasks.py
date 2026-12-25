"""Public synthetic tests and separate held-out scoring keys for offline retries."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.retrieved_contracts import make, vocab, groups, calibration, prepare, read, exp
from experiments.demo_names import fixtures, prefix

# Trusted examples specify outputs at 00,01,10,11 in that order.
# They never appear in a generation prompt. No observed model outputs enter these fixtures.
TABLES = ("0110","0001","0111")
CHANGED = {
    "flags": ("Find the flags {}.",("set on just one side","shared by both sides","present on either or both sides")),
    "sets": ("Treat each integer as a set of bit positions. Give the mask of their {}.",
             ("symmetric difference","intersection","union")),
    "logic": ("Merge the two integers using bitwise {}.",("exclusive OR","AND","inclusive OR")),
    "named": ("Give the bitwise {} of the arguments.",("XOR","AND","OR")),
}
NEW = ("A binary digit denotes a reserved seat. Keep reservations held by {}.",
       ("one party but not both","both parties simultaneously","at least one party"))
OPPOSITE = ("Use bitwise {} rather than bitwise {} on the operands.",
            (("exclusive OR","AND"),("AND","OR"),("inclusive OR","XOR")))
ARMS = ("retrieval","adapter","cascade")
POLICY = ("Retry only witnessed failures. Retrieval uses at most one verified example. "
          "The adapter sees only the original prompt. Cascade tries retrieval first, then adapter "
          "if no accepted correction. Retain the original on abstention. Require no losses, no "
          "incorrect replacements, more solved tasks and triples in both exact and changed wording "
          "on each backend. Never deploy.")


@dataclass(frozen=True)
class Query:
    name: str
    left: str
    right: str
    prompt: str
    cases: tuple


def banks():
    result = {}
    operands = [("west_mask","east_mask"),("low_vector","high_vector"),
                ("inner_word","outer_word"),("green_bits","gold_bits")]
    for group,words in (
        ("exact","sorrel trillium amaranth damson medlar anise bergamot tamarind"),
        ("changed","warbler merlin finch curlew shrike hoopoe osprey plover"),
        ("new","easel brush palette fresco"),
        ("opposite","lilac laurel iris nettle"),
        ("untested","flute violin cornet cello"),
        ("math","mango quince melon guava")):
        tasks=[]
        for i,word in enumerate(words.split()):
            a,b=operands[i%4]
            key=list(CHANGED)[(i+i//4)%4]
            rules={"exact":vocab.TRAIN[key], "changed":CHANGED[key], "new":NEW,
                   "opposite":OPPOSITE, "untested":vocab.TRAIN[key],
                   "math":("Find the {} of these integers.",tuple(vocab.prior.ARITH.values()))}[group]
            ops=vocab.prior.ARITH if group=="math" else vocab.OPS
            tasks.extend(make("resolve_"+word,a,b,group,rules,ops))
        result[group]=tasks
    return result


def queries(tasks):
    public=[]
    for group,batch in tasks.items():
        for i,t in enumerate(batch):
            cases=tuple((j//2,j%2,int(z)) for j,z in enumerate(TABLES[i%3]))
            if group=="untested":
                cases=cases[:2] if i%2 else ()
            if group=="math":
                cases=()
            name=hashlib.sha256(t.prompt.encode()).hexdigest()[:16]
            public.append(Query(name,t.left,t.right,t.prompt,cases))
    return public


def protocol(source,model):
    old=prepare(source,model)
    tasks=banks()
    public=queries(tasks)
    prior=vocab.training()+calibration()+sum(groups().values(),[])+sum(fixtures().values(),[])
    previous={t.prompt.splitlines()[0] for t in prior}
    previous.update(t["prompt"].splitlines()[0] for group in read(source,"protocol")["banks"].values() for t in group)
    signatures={q.prompt.splitlines()[0] for q in public}
    if (len(public)!=96 or len({q.name for q in public})!=96 or len(signatures)!=32
            or signatures & previous):
        raise ValueError("overlapping or malformed tasks")
    return dict(model=old["model"],adapter=old["adapter"],config=old["config"],policy=POLICY,
                release=False,limit=exp.LIMIT,arms=list(ARMS),
                queries=[dict(name=q.name,prompt=q.prompt,cases=list(map(list,q.cases))) for q in public],
                grading_sha256=hashlib.sha256("".join(t.target for t in sum(tasks.values(),[])).encode()).hexdigest())
