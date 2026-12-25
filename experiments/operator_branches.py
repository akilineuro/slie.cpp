"""Offline interventions on the rejected selective head. Never promote a diagnostic."""
import argparse
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import selective_gate as gate
from experiments.ablate_feedback import disable
from experiments.audit_signed import check_trace
from experiments.mask_constants import prove
from experiments.gate_divergence import divergent_position

exp,read = gate.exp,gate.read
CASE = "flipped_spooler_bits"


def forks(base,edited):
    at = divergent_position(base,edited)
    if base[:at]!=edited[:at]:
        raise ValueError("different shared prefix")
    branches = {}
    for trace,symbol in ((base," |"),(edited," ^")):
        prefix = trace[:at+1]
        if any(finish or b"\n" in bytes.fromhex(piece) for _,piece,finish in prefix):
            raise ValueError("terminated prefix")
        if bytes.fromhex(prefix[-1][1]).decode()!=symbol:
            raise ValueError("unexpected operator")
        branches[symbol.strip()] = prefix
    return branches


def continue_from(engine,slot,task,prefix):
    start = b"".join(bytes.fromhex(piece) for _,piece,_ in prefix)
    key = engine._submit(slot,task.prompt+start.decode(),exp.LIMIT-len(prefix))
    events = list(prefix)
    text = bytearray(start)
    for _ in range(512):
        for ev in engine.tick():
            if ev.id!=key or ev.generated!=len(events)-len(prefix)+1:
                raise ValueError("invalid branch stream")
            text.extend(ev.piece)
            events.append([ev.token,ev.piece.hex(),ev.finish])
            if b"\n" in text or ev.finish:
                if not ev.finish and not engine.cancel(key):
                    raise ValueError("branch cancellation failed")
                line = bytes(text).split(b"\n",1)[0].decode()
                row = dict(line=line,ended=b"\n" in text or ev.finish=="stop",tokens=len(events))
                check_trace(row,events)
                return dict(**row,semantic=prove(task,row),trace=events)
    raise ValueError("branch stalled")


def evaluate(signed,feedback,source,model,build):
    spec = gate.manifest(feedback,source,model)
    if spec!=read(source,"protocol") or read(source,"results")["passed"] is not False:
        raise ValueError("expected rejected selective head")
    original = source/"gated.slie"
    token, = exp.encode(build,model," ^")
    blob = disable(original,spec["adapters"]["gated"],token)
    names = [n for group in read(signed,"protocol")["training"].values() for n in group]
    tasks = gate.FRESH+[gate.prior.CASES[n] for n in names]
    if len(set(t.name for t in tasks))!=len(tasks) or len(names)!=16:
        raise ValueError("invalid training coverage")
    task = next(t for t in gate.FRESH if t.name==CASE)
    cpu = read(source,"cpu-traces")
    branches = forks(cpu["base"][CASE],cpu["gated"][CASE])
    ids = exp.encode(build,model,task.prompt)
    for branch in branches.values():
        text = b"".join(bytes.fromhex(e[1]) for e in branch).decode()
        if exp.encode(build,model,task.prompt+text)!=ids+[e[0] for e in branch]:
            raise ValueError("prefix retokenized")
    if branches["^"][-1][0]!=token:
        raise ValueError("wrong ablation target")
    digest = blob[-32:].hex()
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"disabled.slie"
        path.write_bytes(blob)
        for backend in gate.old.BACKENDS:
            before = read(source,backend)["gated"]
            traces = read(source,backend+"-traces")["gated"]
            history = read(source,backend+"-history")
            history_traces = read(source,backend+"-history-traces")
            before.update({n:history[n] for n in names})
            traces.update({n:history_traces[n] for n in names})
            passed = gate.old.correct(before,tasks,traces)
            with exp.Engine(model,backend=backend,concurrency=24,kv_bytes=96<<20) as engine:
                slots = dict(base=0,gated=engine._stage(original,spec["adapters"]["gated"],exp.BASE),
                             disabled=engine._stage(path,digest,exp.BASE))
                rows,events = gate.old.prior.measure(engine,slots["disabled"],tasks)
                after = gate.old.correct(rows,tasks,events)
                paths = {}
                for arm,slot in slots.items():
                    natural = events[CASE] if arm=="disabled" else read(source,backend+"-traces")[arm][CASE]
                    paths[arm] = {op:continue_from(engine,slot,task,prefix) for op,prefix in branches.items()}
                    if not any(r["trace"]==natural for r in paths[arm].values()):
                        raise ValueError(f"{backend} {arm} natural continuation mismatch")
                if any(engine.stats()[k] for k in ("active","resident","reserved","queued")):
                    raise ValueError("branch failed to drain")
            summary = dict(repairs=len(after.intersection(names)),wins=sorted(after-passed),
                           losses=sorted(passed-after),changed=sorted(n for n in before if before[n]!=rows[n]))
            report[backend] = dict(summary=summary,paths=paths,rows=rows,traces=events)
            print(backend,summary,flush=True)
            for arm,fork in paths.items():
                print(arm,{op:r["line"] for op,r in fork.items()},flush=True)
    return dict(model=spec["model"],source=spec["adapters"]["gated"],diagnostic=digest,
                token=token,case=CASE,training=names,report=report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("signed","feedback","source","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",action="store_true")
    args=vars(parser.parse_args())
    out,audit=args.pop("out"),args.pop("audit")
    result=evaluate(**args)
    if audit:
        if result!=read(out,"branches"):
            raise ValueError("different replay")
    else:
        exp.save(out/"branches.json",result)
