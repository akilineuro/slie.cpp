"""One frozen two-stage comparison. The planner consumes only train.json."""
import json
import sys
from pathlib import Path
from experiments.continuation_skills import panel, planning, retained, sha
from experiments.profile_trial import BANK
from slie_cpp.calibration import Calibration

ROOT = Path("runs/context-rows-04")
STAGES = ("original","plainA","pairedA","plainB","pairedB")


def read(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def retention():
    yield from retained()
    for word,answer in (("moon","luna"),("milk","leche"),("salt","sal"),("bread","pan"),
                        ("sun","sol"),("table","mesa"),("light","luz"),("flower","flor")):
        yield "language",f"English: water\nSpanish: agua\nEnglish: {word}\nSpanish:", " "+answer


def groups():
    depots = {"Orenvale":" R","Meriston":" L"}
    rows = {"A":[(f"Rail network\nPlatform code for {w}:",a) for w,a in depots.items()],
            "B":[], "retention":[(p,a) for _,p,a in retention()],
            "A_new":[(f"Rail network\nStation {w}\nPlatform code:",a) for w,a in depots.items()],
            "A_wording":[(f"Which platform serves {w}?\nPlatform:",a) for w,a in depots.items()]}
    # Two fictional sorting codes for birds and fruits. Groups share no nouns.
    sets = (("B",("eagle","peach","falcon","pear","parrot","grape")),
            ("B_new",("robin","plum","owl","lemon","sparrow","apple")),
            ("B_wording",("pigeon","orange","penguin","banana","raven","mango")))
    for tag,words in sets:
        template = ("Sort the item '{}'.\nBin:" if tag=="B_wording"
                    else "Collection sorting\nBin code for {}:")
        rows[tag] = [(template.format(w),a) for w,a in zip(words,(" L"," R")*3,strict=True)]
    return rows


def bind():
    rows = groups()
    transfer = sum((rows[k] for k in ("A_new","A_wording","B_new","B_wording")),[])
    assessment = panel.freeze_panel(panel.encode(rows["A"]+rows["B"]),
        panel.encode(rows["retention"]),panel.encode(transfer),8,tuple(d for d,_,_ in retention()))
    cal = Calibration(panel.MODEL,tuple(panel.design()[1]),panel.HEADER)
    ids = cal.encode(panel.MODEL,panel.BUILD)
    design = dict(panels=rows,assessment=json.loads(assessment.manifest),calibration=cal.input_id(ids),
        parent=panel.ORIGINAL,stages=STAGES,evaluator=sha(Path(__file__)),
        policy="One solve per stage per branch. Both use original plain anchors, terminal protection and prior skill protection. Only paired projects nonterminal rows off the same anchors with header, maximum absolute stored logit displacement 0.1 on these anchors.",
        gates="No original or prior losses at either level, unchanged calibration and cache agreement. Require training, new and wording gains at both levels in each mode. No release.")
    return assessment,cal,ids,design


def prepare():
    assessment,cal,ids,design = bind()
    if sha(panel.MODEL)!=panel.ORIGINAL:
        raise ValueError("wrong parent")
    def encode(rows):
        return panel.training(rows)+panel.training([(panel.HEADER+p,a) for p,a in rows])
    train = {k:encode(design["panels"][k]) for k in ("A","B")}
    texts = [pattern.format(word=w) for _,pattern,words in BANK for w in words.split()[::3]]
    anchors = Calibration(panel.MODEL,tuple(texts),panel.HEADER).encode(panel.MODEL,panel.BUILD)
    n = len(texts)
    train.update(planning=encode(list(planning())),parent=panel.ORIGINAL,
                 anchors=anchors[1:n+1],prefixed=anchors[n+1:])
    reserved = set(assessment.encoded[1:]) | set(ids[1:])
    guards = [tuple(x+y[:i]) for x,y in train["planning"] for i in range(len(y))]+list(anchors[1:])
    if len(set(guards))!=len(guards) or set(guards)&reserved:
        raise ValueError("overlapping planning inputs")
    ROOT.mkdir()
    panel.save(ROOT/"design.json",design)
    panel.save(ROOT/"train.json",train)
    panel.save(ROOT/"policy.json",dict(train=sha(ROOT/"train.json"),design=sha(ROOT/"design.json")))
    print("frozen",flush=True)
    panel.score_frozen(ROOT,"original",panel.MODEL,panel.ORIGINAL,assessment,cal,ids,design)


if __name__=="__main__":
    stage = sys.argv[1]
    if stage=="original":
        prepare()
    elif stage in STAGES[1:]:
        panel.score_frozen(ROOT,stage,ROOT/(stage+".gguf"),read(stage+"-fit")["model"],*bind())
