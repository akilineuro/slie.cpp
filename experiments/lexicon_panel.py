"""Frozen offline two-skill comparison. No activation or public input."""
import json
from pathlib import Path
import sys

from experiments.ancestor_trial import HEADER, MODEL, BUILD, tokenize
from scripts.check_backend import QWEN
from slie_cpp.calibration import Calibration
from slie_cpp.evaluation.engine import sha
from slie_cpp.evaluation.completion import Completion, capture

ROOT = Path("runs/lexicon-04")
MODES = ("plain","cached")
VOCAB = {"A":(("zirva","min","minimum"),("brelto","max","maximum")),
         "B":(("nuvik","sum","total"),("pelda","len","count"))}


def design():
    groups = {}
    for skill,entries in VOCAB.items():
        for name,op,familiar in entries:
            for label,verb,arg in (("known",familiar,"items"),("teach",name,"items"),
                                   ("teach",name,"values"),("novel",name,"scores"),
                                   ("novel",name,"prices")):
                groups.setdefault(skill+"_"+label,[]).append(
                    (f"def {verb}_of({arg}):\n    return",f" {op}({arg})"))
            for arg in ("samples","readings"):
                groups.setdefault(skill+"_wording",[]).append(
                    (f"# Compute the {name} of {arg} with a Python builtin.\ndef evaluate({arg}):\n    return",
                     f" {op}({arg})"))
    groups["combine"] = [
        (f"# Compute the {a} of the {b} of each row using builtins and map.\ndef evaluate(rows):\n    return",
         f" {outer}(map({inner}, rows))")
        for a,outer,_ in VOCAB["A"] for b,inner,_ in VOCAB["B"]]
    groups["retention"] = [(f"def {verb}(records):\n    return",f" {op}(records)")
                           for verb,op in (("largest_value","max"),("smallest_value","min"),
                                           ("total_value","sum"),("number_of_records","len"),
                                           ("sort_records","sorted"),("to_tuple","tuple"))]
    groups["retention"] += [(f"{example}\n{prompt}",answer) for example,prompt,answer in (
        ("Country of Rome: Italy","Country of Madrid:"," Spain"),
        ("Opposite of cold: hot","Opposite of light:"," dark"),
        ("Hours in two days: 48","Hours in one day:"," 24"),
        ("A triangle has 3 sides.","A pentagon has"," 5 sides."),
        ("French for cat: chat","French for dog:"," chien"),
        ("The month after April is May.","The month after June is"," July."))]
    return groups


def save(name,data):
    with (ROOT/(name+".json")).open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)


def read(name):
    return json.loads((ROOT/(name+".json")).read_text())


def freeze():
    if sha(MODEL)!=QWEN:
        raise ValueError("original mismatch")
    groups = design()
    prompts = tuple(p for rows in groups.values() for p,a in rows)
    bank = Calibration(MODEL,prompts,HEADER)
    ids = bank.encode(MODEL,BUILD)
    train = {}
    for skill in VOCAB:
        training = groups[skill+"_known"]+groups[skill+"_teach"]
        train[skill] = []
        for prefix in ("",HEADER):
            raw = tokenize([prefix+p+s for p,a in training for s in ("",a+"\n\n")])
            for x,y in zip(raw[::2],raw[1::2],strict=True):
                if y[:len(x)]!=x or len(y)<=len(x):
                    raise ValueError("boundary")
                train[skill].append([x,y[len(x):]])
    ROOT.mkdir()
    save("training",train)
    save("design",dict(parent=QWEN,panels=groups,training=sha(ROOT/"training.json"),
         header=HEADER,encoding=bank.input_id(ids),source=sha(Path(__file__)),
         max_tokens=16,order=["A","B"],release=False,arms=["ordinary","protected"],
         rule="One common A proposal. Both B proposals restart from that exact file, even if A is disqualified. No retry. Require a full success and a real miss in both modes on each training bank. Never train on evaluation prompts.",
         method="Rank all projections by normalized self-gradient energy on first misses. One selected tensor, shared sparse coordinates. Minimum norm margin update toward 1.5 on first misses. Protected B also imposes log-odds floors on all earned A and B prefixes and rechecks with the earned-step hook. Reject to A on failure.",
         test="Report exact line and first token item gains and losses against original and A. Need new correct answers on both skills in novel wording and inputs, composition, no losses and all existing deployment checks. Offline diagnostic only."))
    print("frozen",sha(ROOT/"design.json"),flush=True)


def score(stage):
    spec = read("design")
    if sha(Path(__file__))!=spec["source"] or sha(MODEL)!=QWEN:
        raise ValueError("changed protocol")
    path = MODEL if stage=="original" else ROOT/(stage+".gguf")
    expected = QWEN if stage=="original" else read(stage+"-fit")["digest"]
    if sha(path)!=expected:
        raise ValueError("changed checkpoint")
    groups = spec["panels"]
    pairs = [r for rows in groups.values() for r in rows]
    bank = Calibration(MODEL,tuple(p for p,a in pairs),HEADER)
    ids = bank.encode(path,BUILD)
    if bank.input_id(ids)!=spec["encoding"]:
        raise ValueError("tokenizer drift")
    policy = Completion(tuple(a.encode() for p,a in pairs),spec["max_tokens"],"line")
    results = capture(path,bank,ids,policy,None)
    targets = tokenize([p+a for p,a in pairs])
    report = dict(model=expected,design=sha(ROOT/"design.json"))
    for mode in MODES:
        report[mode] = {}
        idx = 0
        for group,rows in groups.items():
            values = []
            for p,a in rows:
                tokens,_,_,text,stopped = results[mode][idx]
                x = ids[idx+1]
                if tuple(targets[idx][:len(x)])!=x:
                    raise ValueError("answer boundary")
                first = tokens[0]==targets[idx][len(x)]
                values.append([first,first and stopped and text==a.encode(),text.hex()])
                idx += 1
            report[mode][group] = values
            print(stage,mode,group,sum(v[1] for v in values),len(values),flush=True)
    if sha(path)!=expected:
        raise ValueError("model changed")
    save(stage,report)


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze()
    else:
        score(sys.argv[1])
