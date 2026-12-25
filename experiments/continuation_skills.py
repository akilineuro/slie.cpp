"""Matched Q8 succession with held-out planning, transfer and retention prompts."""
from datetime import date
from pathlib import Path
import json
import sys
from experiments import growth_panel as panel
from experiments.profile_trial import splits
from slie_cpp.evaluation.engine import sha

ROOT = Path("runs/continuation-skills-04")
STAGES = ("original","baseA","safeA","baseB","safeB")


def retained():
    for day in ("2024-02-29","2023-01-01","2024-12-25","2019-01-01","2025-01-01"):
        yield "calendar","Day of the week for 2021-01-01: Friday\nDay of the week for "+day+":"," "+date.fromisoformat(day).strftime("%A")
    for words in ("fish cloud hill","bag bee door","silver cup blue","storm pine horn","red lily black"):
        yield "reading",f"Second word of 'hot cold rain': cold\nSecond word of '{words}':"," "+words.split()[1]
    for n in (14,26,38,52,73,92,103,175):
        yield "units",f"5 kilometers in meters: 5000\n{n} kilometers in meters:",f" {n*1000}"
    for a,b in ((97,41),(58,24),(67,22),(79,43),(32,17)):
        yield "arithmetic",f"19 - 5 = 14\n{a} - {b} =",f" {a-b}"
    for a,b in ((12,12),(17,5),(5,6),(9,9),(14,14)):
        yield "logic",f"Boolean equality: 3 == 2 -> False\nBoolean equality: {a} == {b} ->",f" {a==b}"
    for n in (136,258,314,462,713):
        yield "python",f">>> abs(-11)\n11\n>>> abs(-{n})\n# Output:",f" {abs(-n)}"


def design():
    registry = {"Vesmar":" L","Keldon":" R"}
    classes = {"csv":" R","wav":" L"}
    groups = {"A":[(f"Cold storage\nWarehouse aisle for {w}:",a) for w,a in registry.items()],
              "B":[], "retention":[(p,a) for _,p,a in retained()],
              "A_new":[(f"Cold storage\nShipment {w}\nWarehouse aisle:",a) for w,a in registry.items()],
              "A_wording":[(f"Which aisle holds {w}?\nAisle:",a) for w,a in registry.items()]}
    for name,stems in (("B",("map","bell")),("B_new",("tree","river")),("B_wording",("castle","reed"))):
        groups[name] = [(f"Data sorting\nImport group for {s}.{ext}:" if name!="B_wording"
                         else f"Filename {s}.{ext}\nChoose import group:",a)
                        for s in stems for ext,a in classes.items()]
    return groups


def planning():
    # Verified continuation examples, independent of calibration and all assessments.
    for n in (16,29,34,47,65,87):
        yield f"3 kilograms in grams: 3000\n{n} kilograms in grams:",f" {n*1000}"
    for n in (138,295,631):
        yield f"Copy 42: 42\nCopy {n}:",f" {n}"


def freeze():
    groups = design()
    inputs = [p for rows in groups.values() for p,a in rows]+[p for p,a in planning()]
    if len(set(inputs))!=len(inputs) or set(inputs)&{p for _,p,_ in panel.written()}:
        raise ValueError("overlap")
    transfer = sum((groups[k] for k in ("A_new","A_wording","B_new","B_wording")),[])
    assessment = panel.freeze_panel(panel.encode(groups["A"]+groups["B"]),
        panel.encode(groups["retention"]),panel.encode(transfer),8,tuple(d for d,_,_ in retained()))
    cal = panel.Calibration(panel.MODEL,tuple(panel.design()[1]),panel.HEADER)
    ids = cal.encode(panel.MODEL,panel.BUILD)
    spec = dict(panels=groups,assessment=json.loads(assessment.manifest),calibration=cal.input_id(ids),
                parent=panel.ORIGINAL,stages=STAGES,source=sha(Path(__file__)),
                policy="Each A and B gets one solve. Both arms guard anchors and earlier training. Only safe arm guards planning continuations on terminal output rows. Offline only, no repeats.",
                test="Complete answers and first tokens in both contexts. No losses vs original or preceding stage. Require gains on fresh inputs and new wording, unchanged calibration, cache equality and existing release checks.")
    return assessment,cal,ids,spec


def prepare():
    assessment,_,ids,spec = freeze()
    if sha(panel.MODEL)!=panel.ORIGINAL:
        raise ValueError("wrong model")
    def encode(rows):
        return panel.training(rows)+panel.training([(panel.HEADER+p,y) for p,y in rows])
    train = {key:encode(spec["panels"][key]) for key in ("A","B")}
    train.update(anchors=splits()[0],planning=encode(list(planning())),parent=panel.ORIGINAL)
    reserved = set(assessment.encoded[1:]) | set(ids[1:])
    protected = [tuple(x+y[:i]) for x,y in train["planning"] for i in range(len(y))]
    protected += list(map(tuple,train["anchors"]))
    if set(protected)&reserved or len(set(protected))!=len(protected):
        raise ValueError("planning overlap")
    ROOT.mkdir()
    panel.save(ROOT/"design.json",spec)
    panel.save(ROOT/"train.json",train)
    panel.save(ROOT/"policy.json",dict(train=sha(ROOT/"train.json"),design=sha(ROOT/"design.json")))
    print("frozen",flush=True)
    panel.score_frozen(ROOT,"original",panel.MODEL,panel.ORIGINAL,assessment,*freeze()[1:])


if __name__=="__main__":
    stage = sys.argv[1]
    if stage=="original":
        prepare()
    elif stage in STAGES[1:]:
        model = ROOT/(stage+".gguf")
        digest = json.loads((ROOT/(stage+"-fit.json")).read_text())["model"]
        panel.score_frozen(ROOT,stage,model,digest,*freeze())
