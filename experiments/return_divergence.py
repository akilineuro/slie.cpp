"""Compare full-answer replay against a first-divergence intervention."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import sys

import return_repair as train
from return_repair import c,t,r,check,BUILD,MODEL

NAMES = ("BUCKET_COUNT", "TILE_HEIGHT")
FRESH = ((628, 391), (4762, 8359), (391, 628))
FORMS = ("def read_config():\n    # Return the explicit decimal literal equal to {key}.\n    return",
         "def saved():\n    \"\"\"Write the value of {key} here as an integer literal.\"\"\"\n    return")
ARMS = ("reader","full","first")


def fresh():
    for pair in FRESH:
        bindings = dict(zip(NAMES,pair))
        for order in (NAMES,NAMES[::-1]):
            assignments = "".join(f"{k} = {bindings[k]}\n" for k in order)
            for name in NAMES:
                for question in FORMS:
                    yield assignments+question.format(key=name), bindings[name]


def divergence(observed, expected):
    for i,(found,want) in enumerate(zip(observed, expected)):
        if found != want:
            return i
    raise ValueError("no observable first divergence")


def first_only(engine, slot, examples):
    changes = []
    for prompt,answer in examples:
        prefix = []
        key = engine._submit(slot,prompt,8)
        for _ in range(8):
            event, = engine.tick()
            check(event.id == key,"wrong request")
            prefix.append((event.token,event.piece))
            if event.finish:
                break
        raw = subprocess.check_output([BUILD/"slie","tokenize-batch",MODEL], text=True,
            input=prompt.encode().hex()+"\n"+(prompt+answer).encode().hex()+"\n",timeout=30)
        before, full = [list(map(int,row.split())) for row in raw.splitlines()]
        check(full[:len(before)]==before,"prefix mismatch")
        expected = full[len(before):]
        j = divergence([token for token,_ in prefix],expected)
        good = b"".join(part for _,part in prefix[:j]).decode("ascii")
        check(answer.startswith(good),"wrong decoded prefix")
        changes.append((prompt+good,answer[len(good):len(good)+1]))
    return changes


def plan(prior,short,old):
    spec = train.plan(prior,short)
    check(json.loads((old/"plan.json").read_text())==json.loads(json.dumps(spec)), "old trial changed")
    return dict(inputs=spec,driver=t.digest(__file__),fresh=list(fresh()),arms=ARMS,
                previous={k:t.digest(old/f"{k}.json") for k in (*train.ARMS,"fit")})


def run(prior,short,old,out):
    spec = plan(prior,short,old)
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    with TemporaryDirectory() as directory,c.Engine(MODEL,backend="metal",slots=2048,concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"),"wrong engine")
        tmp = Path(directory)
        path,parent = None,c.BASE
        for i,examples in enumerate(t.lessons()):
            path,report = c.fit(BUILD,MODEL,tmp,i,None,path,parent,examples=examples)
            parent = report["adapter_id"]
            check(parent == spec["inputs"]["inputs"]["adapters"][i],"parent drift")
        slot = engine._stage(path,parent,spec["inputs"]["inputs"]["adapters"][0])
        dev = [q for _,_,q in train.development()]
        previous = json.loads((old/"reader.json").read_text())
        original = c.measure(engine,slot,dev)
        check(original == previous["dev"], "unreproduced failures")
        examples = train.verified(train.development(),original)
        first = first_only(engine,slot,examples)
        (out/"targets.json").write_text(json.dumps(first))
        for arm,targets in zip(ARMS,(None,examples,first),strict=True):
            if targets:
                child,report = train.repair(tmp,path,parent,targets)
                if arm=="full":
                    check(report["adapter_id"]==json.loads((old/"fit.json").read_text())["adapter_id"],"full drift")
                else:
                    check(int(report["targets"])==len(first),"not single-token repairs")
                current = engine._stage(child,report["adapter_id"],parent)
            else:
                current = slot
            result = dict(fit=report, fresh=c.measure(engine,current,[q for q,v in fresh()]))
            if arm=="first":
                result.update(dev=c.measure(engine,current,dev),
                    reserve=[c.measure(engine,current,[q for _,_,q in train.reserve(pair)]) for pair in train.VALUES],
                    controls=c.measure(engine,current,t.controls()),
                    prose=c.measure(engine,current,["".join(f"{k} = {dict(zip(t.NAMES,t.PAIRS[1]))[k]}\n"
                            for k in order)+q for order,_,q in t.prompts()]))
            (out/f"{arm}.json").write_text(json.dumps(result))
            print(arm, report["targets"],flush=True)
            if targets:
                check(engine._retire(current),"retire child")
                child.unlink()
        check(engine._retire(slot),"retire parent")


if __name__ == "__main__":
    run(*map(Path,sys.argv[1:]))
