"""Frozen donor-free, shared internal projection trial. No serving handles."""
from pathlib import Path
import json
import subprocess
import sys
from experiments import growth_panel as panel
from experiments.profile_trial import BANK
from slie_cpp.evaluation.engine import sha
from slie_cpp import Engine

ROOT = Path("runs/path-shared-04")
PRIOR = Path("runs/decision-path-04")


def read(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def examples(keys,values,field,form):
    a,b = keys
    for x,y in (values,values[::-1]):
        for key,word in ((a,x),(b,y)):
            text = form.format(a=a,b=b,x=x,y=y,key=key,field=field)
            yield text," "+word


def controls():
    for n in (13,28,42,61,84,97):
        yield "units",f"2 hours in minutes: 120\n{n} hours in minutes:",f" {n*60}"
    for n in (17,36,41,62,118,254):
        yield "python",f">>> abs(-3)\n3\n>>> abs(-{n})\n",str(n)
    for words in ("reed sand vase","milk grass cap","window desk ink","pin stone fig","wheat dawn hut","lamp cat wind"):
        yield "reading",f"First word in 'cup nut tree': cup\nFirst word in '{words}':"," "+words.split()[0]
    for word,translation in (("apple","manzana"),("house","casa"),("cat","gato"),("dog","perro"),("sea","mar"),("book","libro")):
        yield "language",f"English: night\nSpanish: noche\nEnglish: {word}\nSpanish:", " "+translation


def bind():
    form = "Index\n{a}: {x}\n{b}: {y}\nLookup: {key}\n{field}:"
    other = "The {field} for {a} is {x}. The {field} for {b} is {y}.\nFind the {field} for {key}.\nAnswer:"
    rows = {"teach":list(examples("FG",("gold","silver"),"Metal",form))+
                    list(examples("HJ",("pear","apple"),"Fruit",form)),
            "retention":[(p,y) for _,p,y in controls()],
            "new":list(examples("TU",("rain","snow"),"Weather",form)),
            "wording":list(examples("FG",("gold","silver"),"Metal",other)),
            "combined":list(examples("WX",("tea","milk"),"Drink",other))}
    assessment = panel.freeze_panel(panel.encode(rows["teach"]),panel.encode(rows["retention"]),
        panel.encode(rows["new"]+rows["wording"]+rows["combined"]),8,tuple(k for k,_,_ in controls()))
    cal = panel.Calibration(panel.MODEL,tuple(panel.design()[1]),panel.HEADER)
    ids = cal.encode(panel.MODEL,panel.BUILD)
    selected = json.loads((PRIOR/"selection.json").read_bytes())
    report = json.loads((PRIOR/"report.json").read_bytes())
    if (selected["model"]!=panel.ORIGINAL or selected["plan"]!=sha(PRIOR/"plan.json")
            or report["selection_digest"]!=sha(PRIOR/"selection.json") or not report["supported"]):
        raise ValueError("unconfirmed path")
    spec = dict(panels=rows,assessment=json.loads(assessment.manifest),calibration=cal.input_id(ids),
        projection=selected["projection"],selection=report["selection_digest"],parent=panel.ORIGINAL,
        evaluator=sha(Path(__file__)),policy="One shared minimum norm step on both contexts. Protect the input span of separate planning prompts. Require target lead 2 over strongest competitor and opposite label for content, strongest competitor for newline. No retries, donors, routing, retrieval or release.",
        gates="Require new first and complete gains per teaching and transfer group in both modes vs original and conversion control. No losses on any prompt, no calibration changes and exact cache parity.")
    return assessment,cal,ids,spec


def freeze():
    bound = bind()
    assessment,cal,ids,spec = bound
    rows = spec["panels"]["teach"]
    teaching = panel.training(rows)+panel.training([(panel.HEADER+p,y) for p,y in rows])
    if any(len(y)!=2 for x,y in teaching):
        raise ValueError("requires content and stop")
    planning = tuple(pattern.format(word=w) for _,pattern,words in BANK for w in words.split()[::9])
    guard = panel.Calibration(panel.MODEL,planning,panel.HEADER).encode(panel.MODEL,panel.BUILD)[1:]
    reserved = set(ids[1:])
    for i,(tag,_,_) in enumerate(assessment.targets,1):
        if tag!="repair":
            reserved.update((assessment.encoded[i],assessment.encoded[i+len(assessment.targets)]))
    teacher = [tuple(x+y[:i]) for x,y in teaching for i in range(len(y))]
    prior = {tuple(x) for p in json.loads((PRIOR/"plan.json").read_bytes())["pairs"] for x in p["tokens"]}
    if (len(set(teacher))!=len(teacher) or set(teacher)&set(guard)
            or (reserved|prior)&(set(guard)|set(teacher)) or prior&reserved or sha(panel.MODEL)!=panel.ORIGINAL):
        raise ValueError("input mismatch")
    with Engine(panel.MODEL) as engine:
        layout = engine.model_layout()
    name = spec["projection"]
    tensor = layout.tensors[name]
    if name not in layout.computation_graph().candidates:
        raise ValueError("unbound projection")
    ROOT.mkdir()
    panel.save(ROOT/"design.json",spec)
    panel.save(ROOT/"train.json",dict(parent=panel.ORIGINAL,projection=name,teaching=teaching,guard=guard))
    panel.save(ROOT/"policy.json",{k:sha(ROOT/(k+".json")) for k in ("design","train")})
    zeros = ROOT/"zeros"
    zeros.mkdir()
    with (zeros/(name+".bin")).open("xb") as f:
        f.truncate(4*tensor.shape[0]*tensor.shape[1])
    control = ROOT/"control.gguf"
    digest = subprocess.check_output([panel.BUILD/"slie-attention-weights",panel.MODEL,zeros,control,"--internal"],text=True).strip()
    if sha(control)!=digest:
        raise ValueError("control export")
    panel.save(ROOT/"conversion.json",dict(model=digest,parent=panel.ORIGINAL))
    print("frozen",flush=True)
    panel.score_frozen(ROOT,"original",panel.MODEL,panel.ORIGINAL,*bound)
    panel.score_frozen(ROOT,"control",control,digest,*bound)


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze()
    elif sys.argv[1]=="score":
        panel.score_frozen(ROOT,"candidate",ROOT/"candidate.gguf",read("fit")["model"],*bind())
