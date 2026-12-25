"""Offline retrieval of verified public examples. No serving input is indexed."""
from collections import Counter
from dataclasses import dataclass,asdict
import hashlib
import math
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.continuation import vocab,check,continuation,exp,read
from experiments.continuation_eval import artifact
from slie_cpp.locality import contract_key

OPS=vocab.OPS
ARMS=("base","retrieval","adapter","combined")
BACKENDS=("cpu","metal")
POLICY=("Require positive net gains and more complete triples across changed phrasing and arguments, "
        "no losses anywhere, and no inappropriate demonstrations on controls, on both backends. "
        "Compare every arm to frozen. Offline only.")
# Deliberately independent wording, including highly similar opposite instructions.
CAL={
    "combine":("Combine these integers using bitwise {}.",("exclusive OR","AND","inclusive OR")),
    "digits":("In each binary column set the output when {}.",
              ("the two digits differ","both digits are one","either digit is one or both are")),
    "negative":("Do not return the bitwise {} of the arguments. Instead return their bitwise {}.",
                (("AND","XOR"),("OR","AND"),("XOR","OR"))),
}
HELD={
    "flags":("Give back the flags {}.",("set on just one side","shared by both sides","present on either or both sides")),
    "regions":("Output a number representing {} of the two bit sets.",
               ("the non-overlapping parts","only the overlap","the combined area including overlap")),
    "switch":("Mark the switches on in {}. Return their integer mask.",
              ("exactly one record","both records","at least one record")),
    "truth":("Evaluate each bit independently using {}.",
             ("exclusive disjunction","conjunction","inclusive disjunction")),
    "opposite":("Combine the two integers using bitwise {} instead of bitwise {}.",
                (("exclusive OR","AND"),("AND","inclusive OR"),("inclusive OR","exclusive OR"))),
}
EXCLUDE=frozenset("not never instead ignore except rather neither unless".split())


@dataclass(frozen=True)
class Case:
    name:str
    left:str
    right:str
    target:str
    prompt:str


def make(fn,x,y,tag,rules,symbols=OPS):
    text,values=rules
    result=[]
    for i,(value,symbol) in enumerate(zip(values,symbols,strict=True)):
        rule=text.format(*(value if isinstance(value,tuple) else (value,)))
        prompt=f'def {fn}({x}, {y}):\n    """{rule}"""\n    return'
        result.append(Case(f"{fn}__{tag}_{i}",x,y,symbol,prompt))
    return result


def calibration():
    cases=[]
    for name,rules in CAL.items():
        cases.extend(make("practice_"+name,"arg_one","arg_two",name,rules))
    return cases+make("practice_totals","value","offset","math",
                       ("Compute the {} of the integers.",tuple(vocab.prior.ARITH.values())),vocab.prior.ARITH)


def groups():
    result={k:[] for k in ("arguments","wording","both","opposite","arithmetic")}
    for i,key in enumerate(("flags","regions","switch","truth")):
        fn=("otter","prairie","comet","delta")[i]
        sample=next(t for t in vocab.training() if t.name.split("__")[1].startswith(key+"_"))
        a,b=sample.left,sample.right
        x,y=("front_mask","back_mask") if i%2==0 else ("red_vector","blue_vector")
        result["arguments"]+=make("convert_"+fn,x,y,key,vocab.TRAIN[key])
        result["wording"]+=make("merge_"+fn,a,b,key,HELD[key])
        result["both"]+=make("join_"+fn,x,y,key,HELD[key])
        result["opposite"]+=make("resolve_"+fn,x,y,key,HELD["opposite"])
        result["arithmetic"]+=make("adjust_"+fn,x,y,"math",
            ("Return the {} of the two integers.",tuple(vocab.prior.ARITH.values())),vocab.prior.ARITH)
    return result


def rule(prompt):
    if contract_key(prompt) is None:
        raise ValueError("unsupported prompt")
    return prompt.split('"""')[1]


def words(text):
    return tuple(re.findall(r"[a-z]+|[0-9]+",text.lower()))


def features(text):
    tokens=words(text)
    return {(x,) for x in tokens}|set(zip(tokens,tokens[1:]))


class Index:
    """Cosine over binary word and word-pair features weighted by document frequency."""
    def __init__(self,examples):
        if not examples or len(examples)>256:
            raise ValueError("invalid example count")
        self.items={}
        freq=Counter()
        for t in examples:
            text=rule(t.prompt)
            if (text in self.items or t.target not in OPS
                    or not t.prompt.splitlines()[0].endswith(f"({t.left}, {t.right}):")
                    or not check(t,continuation(t).strip())):
                raise ValueError("unverified or duplicate demonstration")
            terms=features(text)
            freq.update(terms)
            self.items[text]=(t,terms)
        self.weights={term:(1+math.log((len(examples)+1)/(n+1)))**2 for term,n in freq.items()}
        self.norms={text:self.norm(terms) for text,(_,terms) in self.items.items()}

    def norm(self,terms):
        return math.sqrt(math.fsum(self.weights.get(k,1.) for k in terms))

    def rank(self,prompt):
        text=rule(prompt)
        if text in self.items:
            return self.items[text][0],1.,1.
        if EXCLUDE.intersection(words(text)):
            return None,0.,0.
        q=features(text)
        norm=self.norm(q)
        if not norm:
            return None,0.,0.
        best={}
        for doc,(t,v) in self.items.items():
            score=math.fsum(self.weights[k] for k in q&v)/(norm*self.norms[doc])
            if score>best.get(t.target,(0.,None))[0]:
                best[t.target]=(score,t)
        ranked=sorted(best.values(),key=lambda r:-r[0])
        if not ranked:
            return None,0.,0.
        score,t=ranked[0]
        return t,score,score-(ranked[1][0] if len(ranked)>1 else 0.)

    def retrieve(self,prompt,cutoff,gap):
        item,value,margin=self.rank(prompt)
        return item if value>=cutoff and margin>=gap else None


def calibrate(index):
    marks=[(case,index.rank(case.prompt)) for case in calibration()]
    valid=[]
    for cutoff in (.35,.5,.65,.8,1.):
        for gap in (.05,.15,.25,.4,1.):
            used=[(case,item) for case,(item,s,m) in marks if item and s>=cutoff and m>=gap]
            if all(t.target==item.target and "negative" not in t.name for t,item in used):
                valid.append((len(used),cutoff,gap))
    coverage,cutoff,gap=max(valid)
    return dict(coverage=coverage,cutoff=cutoff,gap=gap)


def prepare(source,model):
    old=read(source,"protocol")
    with model.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=old["model"]:
            raise ValueError("changed checkpoint")
    _,digest=artifact(None,source,"answer",old)
    train=vocab.training()
    if old["banks"]["train"]!=[dict(name=t.name,prompt=t.prompt,target=t.target) for t in train]:
        raise ValueError("changed training data")
    index=Index(train)
    config=calibrate(index)
    banks=groups()
    all_cases=calibration()+sum(banks.values(),[])
    if (len({t.name for t in all_cases})!=72 or len({t.prompt for t in all_cases})!=72
            or len({t.prompt.splitlines()[0] for t in all_cases})!=24
            or any(not check(t,continuation(t).strip()) for t in all_cases)):
        raise ValueError("invalid fixture split")
    matches={}
    for t in sum(banks.values(),[]):
        selected=index.retrieve(t.prompt,config["cutoff"],config["gap"])
        matches[t.name]=selected.name if selected else None
    return dict(model=old["model"],adapter=digest,release=False,policy=POLICY,
                config=config,calibration=list(map(asdict,calibration())),matches=matches,
                banks={k:list(map(asdict,v)) for k,v in banks.items()})


def queries(spec,arm):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    train={t.name:t for t in vocab.training()}
    result={}
    for k,batch in groups().items():
        current=[]
        for t in batch:
            name=spec["matches"][t.name]
            prefix=""
            if name and arm in ("retrieval","combined"):
                demo=train[name]
                prefix=demo.prompt+continuation(demo)+"\n"
            current.append(Case(t.name,t.left,t.right,t.target,prefix+t.prompt))
        result[k]=current
    return result
