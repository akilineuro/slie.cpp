"""Offline frozen sequential learning comparison. No release or serving access."""
import json
from pathlib import Path
import subprocess
import sys
import time

from experiments.context_row_trial import panel, planning, retention, sha, BANK
from experiments.continuation_skills_audit import review
from slie_cpp import Engine
from slie_cpp.calibration import Calibration
from slie_cpp.deployment import Repair
from slie_cpp.guard_audit import audit
from slie_cpp.replay_context import ReplayContext
from slie_cpp.row_audit import verify_export
from slie_cpp.sequence_targets import expand

ROOT = Path("runs/replay-successor-04")
FIT = Path("experiments/replay_successor_fit.py")


def groups():
    registry = {"Zandrel":"K", "Pelvix":"M", "Novrith":"K", "Dalmor":"M"}
    routes = {"K":"R", "M":"L"}
    return {
        "A":[(f"Courier register\nTeam for {name}:", " "+team) for name,team in registry.items()],
        "B":[(f"Dispatch register\nGate for team {team}:", " "+gate) for team,gate in routes.items()],
        "retention":[(p,a) for _,p,a in retention()],
        "A_new":[(f"Courier register\nCourier {n}\nTeam:", " "+t) for n,t in registry.items()],
        "A_wording":[(f"Which team employs {n}?\nTeam:", " "+t) for n,t in registry.items()],
        "B_new":[(f"Dispatch register\nTeam {t}\nGate:", " "+g) for t,g in routes.items()],
        "B_wording":[(f"Where does team {t} depart?\nGate:", " "+g) for t,g in routes.items()],
        "combine":[(f"Dispatch register\nGate for courier {n}:", " "+routes[t]) for n,t in registry.items()],
    }


def bind():
    rows = groups()
    transfer = [pair for k,v in rows.items() if k not in ("A","B","retention") for pair in v]
    assessment = panel.freeze_panel(panel.encode(rows["A"]+rows["B"]),panel.encode(rows["retention"]),
                                    panel.encode(transfer),8,tuple(d for d,_,_ in retention()))
    cal = Calibration(panel.MODEL,tuple(panel.design()[1]),panel.HEADER)
    ids = cal.encode(panel.MODEL,panel.BUILD)
    design = dict(panels=rows,parent=panel.ORIGINAL,assessment=json.loads(assessment.manifest),
        calibration=cal.input_id(ids),fit=sha(FIT),solver=sha(Path("python/slie_cpp/row_learning.py")),
        protocol=sha(Path(__file__)), replay=sha(Path("python/slie_cpp/replay_context.py")),
        policy="One shared A. Both B arms train on identical examples from A, only paired adds verified prefixed A replay. No retries, no release. Continue offline diagnostic comparison even if A fails transfer, provided full A replay is verified.",
        gates="Require first and complete gains on each stage's training, new and wording groups plus combined questions at B, vs both original and parent in both modes. No individual losses anywhere, no calibration changes, exact cache parity, both replay audits. All release gates remain required.")
    return assessment,cal,ids,design


def read(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def freeze():
    bound = bind()
    assessment,cal,ids,design = bound
    if sha(panel.MODEL)!=panel.ORIGINAL:
        raise ValueError("wrong original")
    def encode(rows):
        return panel.training(rows)+panel.training([(panel.HEADER+p,a) for p,a in rows])
    train = {k:encode(design["panels"][k]) for k in ("A","B")}
    prompts = tuple(pattern.format(word=w) for _,pattern,words in BANK for w in words.split()[::3])
    train.update(planning=encode(list(planning())),
                 anchors=Calibration(panel.MODEL,prompts,panel.HEADER).encode(panel.MODEL,panel.BUILD)[1:])
    reserved = set(ids[1:])
    for i,(tag,_,_) in enumerate(assessment.targets,1):
        if tag!="repair":
            reserved.update((assessment.encoded[i],assessment.encoded[i+len(assessment.targets)]))
    positions = [tuple(x+y[:i]) for key in ("A","B","planning") for x,y in train[key] for i in range(len(y))]
    positions.extend(train["anchors"])
    if len(set(positions))!=len(positions) or set(positions)&reserved:
        raise ValueError("overlap")
    ROOT.mkdir()
    panel.save(ROOT/"design.json",design)
    panel.save(ROOT/"train.json",train)
    panel.save(ROOT/"policy.json",{k:sha(ROOT/(k+".json")) for k in ("design","train")})
    print("frozen",flush=True)
    panel.score_frozen(ROOT,"original",panel.MODEL,panel.ORIGINAL,*bound)


if __name__=="__main__" and sys.argv[1]=="freeze":
    freeze()
