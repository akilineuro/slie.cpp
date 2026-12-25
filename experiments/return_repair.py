"""Fit a temporary child from verified development failures and test fresh pairs."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import audit_return_budget as verifier
from return_budget import r, t, c, MODEL, BUILD, check

KEYS = ("READER_COUNT", "SLICE_WIDTH")
VALUES = ((752, 419), (2836, 6471), (419, 752))
FORMS = ("def read_setting():\n    # Use an integer literal equal to {key}.\n    return",
         "def stored_value():\n    \"\"\"Return the digits assigned to {key} as an integer literal.\"\"\"\n    return")
ARMS = ("base", "reader", "repair")


def reserve(pair):
    for names in (KEYS, KEYS[::-1]):
        values = dict(zip(KEYS,pair))
        context = "".join(f"{key} = {values[key]}\n" for key in names)
        for key in KEYS:
            for question in FORMS:
                yield key, values[key], context+question.format(key=key)


def development():
    pair = r.PAIRS[0]
    return [(key,dict(zip(r.KEYS,pair))[key],text) for key,j,text in r.cases(pair) if j>=4]


def verified(inputs, answers):
    examples = []
    for (_,value,prompt), text in zip(inputs,answers,strict=True):
        # Exact task contract: one decimal literal, terminated by a newline.
        first, newline, _ = text.partition("\n")
        if newline and first.startswith((" ","\t")) and first.strip(" \t") == str(value):
            continue
        target = f" {value}\n"
        check(verifier.classify(target, "", value, False) == "literal", "bad target")
        examples.append((prompt, target))
    return examples


def repair(tmp, parent, expected, examples):
    check(examples, "no errors")
    tokens = subprocess.check_output([BUILD/"slie","tokenize-batch",MODEL], text=True, timeout=60,
        input="".join(s.encode().hex()+"\n" for q,a in examples for s in (q,q+a)))
    rows = [line.split() for line in tokens.splitlines()]
    check(len(rows)==2*len(examples), "token count")
    payload = ""
    for q, full in zip(rows[::2],rows[1::2]):
        check(q and full[:len(q)]==q and len(full)>len(q), "token boundary")
        payload += f"{len(q)} "+" ".join(full)+"\n"
    child = tmp/"repair.slie"
    raw = subprocess.check_output([BUILD/"slie-fit",MODEL,child,"--parent",parent,"--epochs","20"],
                                  text=True, input=payload, timeout=180)
    report = dict(line.split("\t",1) for line in raw.splitlines())
    check(report["parent_id"] == expected, "wrong ancestry")
    return child, report


def plan(prior, short):
    return dict(driver=t.digest(__file__), verifier=t.digest(verifier.__file__), inputs=r.plan(prior),
                budget=t.digest(verifier.b.__file__), scorer=t.digest(verifier.line_kind.__code__.co_filename),
                development=development(), reserve=[list(reserve(pair)) for pair in VALUES],
                short=t.digest(short/"0.json"), epochs=20, arms=ARMS)


def run(prior, short, out):
    spec = plan(prior, short)
    out.mkdir(mode=0o700, exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    with TemporaryDirectory() as temp, c.Engine(MODEL,backend="metal",slots=2048,concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"),"wrong engine")
        tmp = Path(temp)
        path, parent = None, c.BASE
        for i,examples in enumerate(t.lessons()):
            path, report = c.fit(BUILD, MODEL, tmp, i, None, path, parent, examples=examples)
            parent = report["adapter_id"]
            check(parent == spec["inputs"]["adapters"][i], "parent drift")
        reader = engine._stage(path,parent,spec["inputs"]["adapters"][0])
        prompts = [q for _,_,q in development()]
        original = c.measure(engine, reader, prompts)
        previous = json.loads((short/"0.json").read_text())["reader"]["answers"]
        check(original == [a for (_,j,_),a in zip(r.cases(r.PAIRS[0]),previous,strict=True) if j>=4],
              "failure not reproduced")
        examples = verified(development(),original)
        child, report = repair(tmp,path,parent,examples)
        slot = engine._stage(child,report["adapter_id"],parent)
        print(len(examples),report,flush=True)
        (out/"fit.json").write_text(json.dumps(report))
        for arm,v in zip(ARMS,(0,reader,slot),strict=True):
            result = dict(dev=c.measure(engine,v,prompts),
                          reserve=[c.measure(engine,v,[text for _,_,text in reserve(pair)]) for pair in VALUES],
                          controls=c.measure(engine,v,t.controls()),
                          prose=c.measure(engine,v,["".join(f"{k} = {dict(zip(t.NAMES,t.PAIRS[1]))[k]}\n"
                              for k in order)+q for order,_,q in t.prompts()]))
            (out/f"{arm}.json").write_text(json.dumps(result))
            print(arm,flush=True)
        check(engine._retire(slot) and engine._retire(reader), "retirement")


if __name__ == "__main__":
    run(*map(Path,sys.argv[1:]))
