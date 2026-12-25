"""Local measured evidence for one synthetic CPU last-block update. Never promotes."""
import ast
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"python"), str(ROOT)]
from slie_cpp import Engine
from slie_cpp.deployment import BASE, Deployment, Evidence, EvidenceRejected, Repair
from scripts.final_down_trial import correct

SCOPE = "synthetic-down-qualification"
TRAIN = [
    ("^","mask_quail","incoming_mask","outgoing_mask","Return an integer representing the non-overlapping parts of the two bit sets."),
]
REPLAY = [
    ("&","mask_quail","incoming_mask","outgoing_mask","Return an integer representing only the overlap of the two bit sets."),
    ("&","retain_access","read","write","Keep flags shared by both permission masks."),
    ("&","common_bits","x","y","Return the bitwise AND of x and y."),
    ("&","agreement","early","late","Keep only positions that are one in both samples."),
    ("&","shared_tags","old_tags","new_tags","Find the intersection of two sets of flags."),
    ("&","overlap_bits","p","q","Return the overlapping bits of p and q."),
    ("&","mutual","first","second","Select the bits enabled in both integers."),
]
PRIMARY = [
    ("^","exclusive_access","paid_mask","trial_mask","Keep the non-overlapping bits in the two membership masks."),
    ("^","lone_route","upstream","downstream","Mark links enabled in exactly one direction."),
    ("^","changed_outputs","old_word","new_word","Return a bitmask of positions with different values."),
    ("^","unique_lanes","eastbound","westbound","Keep bits set on only one side."),
]
CONFIRM = [
    ("^","exclusive_lamps","indoors","outdoors","Mark lights on in one location but not in both."),
    ("^","separate_rows","left_bits","right_bits","Find the non-overlapping portions of these two bitfields."),
    ("^","toggle_map","prior","latest","Set a bit for each switch that flipped between measurements."),
    ("^","one_owner","group_a","group_b","Include a permission when exactly one group has it."),
]
RETENTION = [
    ("&","joint_route","upstream","downstream","Mark links enabled in both directions."),
    ("&","shared_access","paid_mask","trial_mask","Keep the overlapping bits in the two membership masks."),
    ("&","both_owners","group_a","group_b","Include a permission when both groups have it."),
    ("|","all_lamps","indoors","outdoors","Compute the bitwise union of the two light masks."),
    ("+","population","urban","rural","Return the sum of the counts."),
    ("-","unfilled","capacity","occupied","Subtract occupied from capacity."),
    ("*","plot_area","length","breadth","Return length multiplied by breadth."),
    ("%","partition","index","buckets","Return index modulo buckets."),
]
BANKS = dict(training=TRAIN+REPLAY, primary=PRIMARY, confirmation=CONFIRM, retention=RETENTION)
TASKS = sum(BANKS.values(), [])


def prompt(t):
    _, name, a, b, desc = t
    return f'def {name}({a}, {b}):\n    """{desc}"""\n    return'


def canonical(t):
    return f" {t[2]} {t[0]} {t[3]}\n"


def encode(cli, model, tasks=TASKS):
    texts = [prompt(t)+suffix for t in tasks for suffix in ("", " "+t[2], canonical(t))]
    raw = subprocess.check_output([cli, "tokenize-batch", model], text=True,
        input="".join(s.encode().hex()+"\n" for s in texts), timeout=60)
    ids = {s:tuple(map(int,line.split())) for s,line in zip(texts,raw.splitlines(),strict=True)}
    for task in tasks:
        p = prompt(task)
        full = ids[p+canonical(task)]
        for text in (p, p+" "+task[2]):
            if not ids[text] or full[:len(ids[text])] != ids[text] or len(ids[text])>=len(full):
                raise ValueError("unaligned task")
        if not correct(task, canonical(task)):
            raise ValueError("incorrect canonical target")
    return ids


def trace(engine, slot, tasks, width, *, render=prompt):
    results = {}
    for i in range(0,len(tasks),width):
        start = time.monotonic()
        pending = {engine._submit(slot,render(t),16):t for t in tasks[i:i+width]}
        data = {key:bytearray() for key in pending}
        generated = {key:[] for key in pending}
        first = {}
        for _ in range(256):
            for event in engine.tick():
                key = event.id
                first.setdefault(key, 1000*(time.monotonic()-start))
                data[key].extend(event.piece)
                generated[key].append(event.token)
                if event.finish or b"\n" in event.piece:
                    if not event.finish and not engine.cancel(key):
                        raise ValueError("cancel failed")
                    task = pending.pop(key)
                    results[prompt(task)] = dict(raw=data[key].hex(), first_ms=first[key], generated=generated[key])
            if not pending:
                break
        if pending:
            raise RuntimeError("incomplete shadow batch")
    if len(results)!=len(tasks) or any(engine.stats()[x] for x in ("active","queued","reserved")):
        raise RuntimeError("missing or undrained requests")
    return results


def hit(t, record):
    line, sep, _ = bytes.fromhex(record["raw"]).partition(b"\n")
    return bool(sep) and correct(t, line.decode(errors="replace"))


def score_rows(cli, model, tasks, ids, path, records):
    extra = ["--final-down",path] if path else []
    payload = []
    counts = []
    for task in tasks:
        p = prompt(task)
        prefix,full = ids[p],ids[p+canonical(task)]
        if not prefix or full[:len(prefix)]!=prefix or len(prefix)>=len(full):
            raise ValueError("unaligned score prefix")
        counts.append(len(full)-len(prefix))
        payload.append(" ".join(map(str,(len(prefix),*full)))+"\n")
    body = subprocess.check_output([cli,"score",model,"--batch-ids",*extra],
                                   text=True,input="".join(payload),timeout=300)
    lines = body.splitlines()
    if len(lines)!=len(tasks)+1 or lines[0]!="row\ttargets\tcorrect\tmean_nll":
        raise ValueError("incomplete scores")
    scores = []
    for i,line in enumerate(lines[1:]):
        row,tokens,correct_count,value = line.split("\t")
        loss = float(value)
        if (int(row)!=i or int(tokens)!=counts[i] or not 0<=int(correct_count)<=counts[i]
                or not 0<=loss<math.inf):
            raise ValueError("invalid score")
        scores.append(dict(tokens=counts[i],nll=loss))
    for task,score in zip(tasks,scores,strict=True):
        records[prompt(task)].update(score)


def bit_truth(task,row):
    """Four bits represent input pairs 00, 01, 10, 11."""
    line,sep,_ = bytes.fromhex(row["raw"]).partition(b"\n")
    if not sep or len(line)>512 or task[0] not in ("&","|","^"):
        return None
    def table(node,depth):
        if depth>12:
            raise ValueError("expression too deep")
        if isinstance(node,ast.Name) and node.id in task[2:4]:
            return 12 if node.id==task[2] else 10
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.Invert):
            return table(node.operand,depth+1)^15
        if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.BitAnd,ast.BitOr,ast.BitXor)):
            left,right = table(node.left,depth+1),table(node.right,depth+1)
            if isinstance(node.op,ast.BitAnd):
                return left & right
            if isinstance(node.op,ast.BitOr):
                return left | right
            return left ^ right
        raise ValueError("unsupported bit expression")
    try:
        node = ast.parse(line.decode("ascii").strip(),mode="eval").body
        return table(node,0)=={"&":8,"|":14,"^":6}[task[0]]
    except (SyntaxError,ValueError,RecursionError):
        return None


def semantic_hit(task,record):
    return hit(task,record) or bit_truth(task,record) is True


def metrics(tasks, before, after, *, judge=hit):
    old = {t for t in tasks if judge(t,before[prompt(t)])}
    new = {t for t in tasks if judge(t,after[prompt(t)])}
    total = delta = 0
    for t in tasks:
        a,b = before[prompt(t)],after[prompt(t)]
        if a["tokens"] != b["tokens"] or a["tokens"]<=0:
            raise ValueError("unaligned targets")
        total += a["tokens"]
        delta += (a["nll"]-b["nll"])*a["tokens"]
    return dict(count=len(tasks), base=len(old), candidate=len(new), wins=len(new-old),
                losses=len(old-new), gain=delta/total)


def evidence(candidate, before, after, shadow, peak, banks=BANKS, repairs=TRAIN, *, judge=hit):
    tasks = sum(banks.values(), [])
    if (list(banks) != ["training","primary","confirmation","retention"]
            or len(set(map(prompt,tasks)))!=len(tasks) or not all(banks.values())
            or not repairs or len(set(repairs))!=len(repairs) or not set(repairs)<=set(banks["training"])):
        raise ValueError("invalid qualification groups")
    results = {name:metrics(tasks,before,after,judge=judge) for name,tasks in banks.items()}
    train, primary, confirm, controls = results.values()
    times = sorted(row["first_ms"] for row in shadow.values())
    expected = {prompt(t) for t in tasks}
    if any(set(bank)!=expected for bank in (before,after,shadow)) or not all(0<x<math.inf for x in times):
        raise ValueError("incomplete shadow measurements")
    # Legacy byte-only trials lack token traces. When any trace is available,
    # require complete token coverage and an exact match in the fresh engine.
    traces = any("generated" in r for bank in (after,shadow) for r in bank.values())
    if traces:
        for bank in (after,shadow):
            for row in bank.values():
                ids = row.get("generated")
                if (type(ids) is not list or not 1<=len(ids)<=16 or
                        any(type(i) is not int or not 0<=i<2**32 for i in ids)):
                    raise ValueError("invalid synthetic token trace")
    passed = all(shadow[p]["raw"]==after[p]["raw"] and
                 (not traces or shadow[p]["generated"]==after[p]["generated"]) for p in expected)
    e = Evidence(candidate.digest, candidate.parent, candidate.scope, time.time()+600,
        primary["count"], primary["wins"]-primary["losses"], primary["gain"],
        controls["count"], controls["losses"], -controls["gain"], times[math.ceil(.95*len(times))-1],
        peak, confirm["wins"]>0 and not confirm["losses"] and confirm["gain"]>=.01, passed,
        train["count"], sum(judge(t,after[prompt(t)]) and
                           not judge(t,before[prompt(t)]) for t in repairs), train["losses"], primary["losses"])
    return results,e


def run(build, model, out):
    out.mkdir(mode=0o700, parents=True,exist_ok=False)
    cli = build/"slie"
    ids = encode(cli, model)
    deadline = time.time()+1800
    with tempfile.TemporaryDirectory() as tmp, Engine(model,slots=512,concurrency=4,q8=False) as engine:
        d = Deployment(engine,SCOPE,mode="manual")
        before = trace(engine,0,TASKS,2)
        again = trace(engine,0,TRAIN,1)
        p = prompt(TRAIN[0])
        if (before[p]["raw"]!=again[p]["raw"] or
                bytes.fromhex(before[p]["raw"]).split(b"\n")[0]!=b" incoming_mask & outgoing_mask"
                or hit(TRAIN[0],before[p])):
            raise ValueError("unreproduced training failure")
        def collect(t, first, end, replay):
            return d.collect(Repair(SCOPE,deadline,first,ids[prompt(t)+canonical(t)][:end],
                                    True,True,True,True,replay_only=replay))
        op = len(ids[p+" "+TRAIN[0][2]])
        key = collect(TRAIN[0],op,op+1,False)
        guards = [collect(TRAIN[0],len(ids[p]),op,True)]
        for i,t in enumerate(REPLAY):
            start = len(ids[prompt(t)]) if not i else len(ids[prompt(t)+" "+t[2]])
            guards.append(collect(t,start,None if not i else start+1,True))
        c = d.fit_final_down(build/"slie-fit-down",model,Path(tmp)/"test.slie",[key],
                             replay_keys=guards,requested=True)
        if hashlib.sha256(c.path.read_bytes()[:-32]).hexdigest()!=c.digest or c.parent!=BASE:
            raise ValueError("candidate identity mismatch")
        print("fit",c.digest,flush=True)
        slot = engine._stage(c.path,c.digest,BASE,final_down=True)
        after = trace(engine,slot,TASKS,2)
        if not engine._retire(slot):
            raise RuntimeError("failed to retire evaluator handle")
        with Engine(model,slots=512,concurrency=4,q8=False) as independent:
            slot = independent._stage(c.path,c.digest,BASE,final_down=True)
            shadow = trace(independent,slot,TASKS,4)
        score_rows(cli,model,TASKS,ids,None,before)
        score_rows(cli,model,TASKS,ids,c.path,after)
        for name, tasks in BANKS.items():
            print(name,metrics(tasks,before,after,judge=semantic_hit),flush=True)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
        results,e = evidence(c,before,after,shadow,peak,judge=semantic_hit)
        try:
            with d._lock:
                d._validate(c,e)
        except EvidenceRejected:
            decision = "rejected"
        else:
            decision = "eligible for review"
        print(decision,asdict(e),flush=True)
        if d.stats()["version"]!=BASE or d.stats()["canary"]:
            raise RuntimeError("evaluation changed live version")
        (out/"results.json").write_text(json.dumps(dict(scorer="bits-v2",before=before,after=after,shadow=shadow,
            results=results,evidence=asdict(e),decision=decision),indent=2,allow_nan=False))


if __name__ == "__main__":
    run(*map(Path,sys.argv[1:]))
