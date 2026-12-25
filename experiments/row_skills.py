"""Local two-stage Q8 row edit trial. No deployment or review authorization."""
from pathlib import Path
import json
import sys
from experiments import growth_panel as panel
from experiments.growth_score import compare
from experiments.profile_trial import splits
from slie_cpp.evaluation.engine import sha

ROOT = Path("runs/row-skills-04")
STAGES = ("original","A","ordinary","protected")


def design():
    from pathlib import PurePosixPath
    groups = {}
    registry = {"Nevora":" J","Caldris":" W"}
    file_labels = {".png":" W",".py":" J"}
    for tag,words,template in (
        ("A",list(registry),"Parcel sorting\nDispatch lane for {}:"),
        ("A_new",list(registry),"Parcel sorting\nDestination {}\nDispatch lane:"),
        ("A_wording",list(registry),"Which lane serves {}?\nLane:"),
        ("B",["sun.png","rain.py","rain.png","sun.py"],"Archive classification\nStorage class for {}:"),
        ("B_new",["foam.py","moss.png","moss.py","foam.png"],"Archive classification\nStorage class for {}:"),
        ("B_wording",["reef.png","dune.py","dune.png","reef.py"],"File {}\nAssign storage class:")):
        groups[tag] = [(template.format(w),registry[w] if tag.startswith("A")
                        else file_labels[PurePosixPath(w).suffix]) for w in words]
    groups["retention"] = [(p,a) for _,p,a in panel.written()]
    return {k:groups[k] for k in ("A","B","retention","A_new","A_wording","B_new","B_wording")},panel.design()[1]


def read(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def freeze():
    assessment,_,_,spec = panel.freeze(design)
    spec.pop("units")
    spec.pop("budget")
    spec.update(policy="One Q8 output-row solve per stage. Both B arms from A even if offline A fails. No release.",
                movement="minimum norm, 3 logit target lead, orthogonal to anchors, prior replay only in protected B")
    ROOT.mkdir()
    panel.save(ROOT/"design.json",spec)
    train = {}
    for key in ("A","B"):
        rows = spec["panels"][key]
        train[key] = panel.training(rows)+panel.training([(panel.HEADER+p,y) for p,y in rows])
    anchors = splits()[0]
    if set(map(tuple,anchors)) & set(assessment.encoded[1:]):
        raise ValueError("anchor overlap")
    train.update(anchors=anchors,parent=panel.ORIGINAL)
    panel.save(ROOT/"train.json",train)
    panel.save(ROOT/"policy.json",dict(train=sha(ROOT/"train.json"),design=sha(ROOT/"design.json"),
               evaluator=sha(Path(__file__)),stages=STAGES))
    print([(k,[y for x,y in train[k]]) for k in ("A","B")],flush=True)


def score(stage):
    from slie_cpp.evaluation.completion import capture
    assessment,cal,ids,spec = panel.freeze(design)
    frozen = read("design")
    policy = read("policy")
    if (policy["design"]!=sha(ROOT/"design.json") or policy["evaluator"]!=sha(Path(__file__))
            or any(frozen[k]!=json.loads(panel.canonical(spec[k])) for k in ("panels","assessment","calibration"))):
        raise ValueError("protocol changed")
    path = panel.MODEL if stage=="original" else ROOT/(stage+".gguf")
    expected = panel.ORIGINAL if stage=="original" else read(stage+"-fit")["model"]
    if (sha(path)!=expected or assessment.bank.encode(path,panel.BUILD)!=assessment.encoded
            or cal.encode(path,panel.BUILD)!=ids):
        raise ValueError("wrong model or tokenizer")
    results = capture(path,assessment.bank,assessment.encoded,assessment.completion,None)
    controls = cal.capture(path,ids)
    if controls["cached"]!=controls["header"]:
        raise ValueError("cache mismatch")
    output = dict(model=expected,design=policy["design"])
    for mode in ("plain","cached"):
        idx = 0
        grades = {"calibration":[int(t) for t,_ in controls[mode]]}
        for label,rows in spec["panels"].items():
            grades[label] = []
            for p,a in rows:
                if p!=assessment.bank.prompts[idx] or a.encode()!=assessment.completion.answers[idx]:
                    raise ValueError("panel order")
                tokens,pieces,_,text,stopped = results[mode][idx]
                _,t,b = assessment.targets[idx]
                first = (tokens[0],pieces[0])==(t,b)
                grades[label].append([first,first and stopped and text==a.encode(),text.hex()])
                idx+=1
        output[mode]=grades
        print(stage,mode,{k:sum(r[1] for r in v) for k,v in grades.items() if k!="calibration"},flush=True)
    if sha(path)!=expected:
        raise ValueError("changed model")
    panel.save(ROOT/(stage+".json"),output)


if __name__=="__main__":
    stage = sys.argv[1]
    if stage=="freeze":
        freeze()
    elif stage in STAGES:
        score(stage)
    elif stage=="compare":
        spec = read("design")
        results = {s:read(s) for s in STAGES}
        for s in STAGES[1:]:
            if read(s+"-fit")["parent"]!=results["original" if s=="A" else "A"]["model"]:
                raise ValueError("invalid parent")
        panel.save(ROOT/"comparison.json",{x+"-"+y:compare(results[x],results[y],spec["panels"])
            for x in ("original","A") for y in STAGES[1:] if x!=y})
