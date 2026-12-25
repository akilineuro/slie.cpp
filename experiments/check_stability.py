"""Replay all decisions through the comparison CLI and writer through the serving API."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.analyze_stability import audit,read,lengths
from experiments.intent_stability import TASKS,OPS,MODES,plan,load_candidate
from experiments.intent_order import ORDERS,template
from experiments.intent_trial import q,encode,scores,choose,code_task,audit_answers


def expected(votes):
    if len(votes)!=6 or set(votes)-set(OPS):
        raise ValueError("incomplete vote")
    for i in range(1,len(votes)):
        if votes[i]!=votes[0]:
            return votes[:i+1],None
    return votes,votes[0]


def replay(build,model,source,out):
    cli = build/"slie"
    candidate = load_candidate(source)
    recorded = audit(build,model,source,out)
    rows = read(out/"traces.tsv",plan(source),lengths(cli,model))
    inputs = []
    for order in ORDERS:
        ids,ops = encode(cli,model,TASKS,template=template(order))
        inputs.extend(ids)
    predicted = scores(cli,model,inputs,ops,candidate,log=sys.stderr)
    prompts = TASKS+[code_task(sig,k) for sig in dict.fromkeys(t[1:4] for t in TASKS) for k in OPS]
    with q.Engine(model,slots=512,concurrency=4,backend="metal",q8=False) as engine:
        writer = q.trace(engine,0,prompts,4)
    count = audit_answers(cli,model,[writer])
    checked = 0
    for i,t in enumerate(TASKS):
        route = {"direct":("",None)}
        for name,key in (("base","base"),("fit",candidate.digest)):
            votes = "".join(choose(r) for r in predicted[key][i::len(TASKS)])
            route[name] = (votes[0],votes[0])
            route["stable_"+name] = expected(votes)
        for mode in MODES:
            decisions,op = route[mode]
            answer = writer[q.prompt(code_task(t[1:4],op) if op else t)]
            for repeat in (0,1):
                record = rows[repeat,i,mode]
                if (record["decisions"]!=decisions or record["op"]!=op or
                    any(record[k]!=answer[k] for k in ("generated","raw"))):
                    raise ValueError(f"replay mismatch at {i} {mode} {repeat}")
                checked += 1
    if checked!=recorded["verified"]:
        raise ValueError("incomplete replay")
    return dict(checked=checked,writer_traces=count,all_votes=sum(map(len,predicted.values())))


if __name__=="__main__":
    print(json.dumps(replay(*map(Path,sys.argv[1:])),indent=2))
