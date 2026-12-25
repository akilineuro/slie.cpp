"""Retire a real parent or child with both queued and decoding jobs. Local native API only."""
from pathlib import Path
import json
import sys
from time import perf_counter_ns
from replay_confirmation import BACKENDS, check, plan, artifact, c, BUILD, MODEL, t

VERSIONS=("parent","redirect")


def identity(source, confirmation):
    spec=plan(source)
    check(json.loads((confirmation/"plan.json").read_text())==json.loads(json.dumps(spec)), "changed prior trial")
    refs={f"{backend}-{arm}": t.digest(confirmation/f"{backend}-{arm}.json")
          for backend in BACKENDS for arm in VERSIONS}
    return dict(driver=t.digest(__file__), confirmation=spec, references=refs, concurrency=6, slots=768)


def validate(records, refs, spec):
    check(len(records)==6,"incomplete handoff series")
    active=queued=mixed=distinct=0
    for j,record in enumerate(records):
        old,new=VERSIONS[::1 if j%2==0 else -1]
        check(record["order"]==[old,new] and record["denied"] is True,"wrong transition")
        states=record["states"]
        check(len(states)==len(record["ticks"]) and states[0][:2]==[6,2] and states[-1]==[0,0,0,0],
              "no pending jobs or incomplete drain")
        check(all(0<=a<=6 and 0<=q<=16 and 0<=r<=s<=spec["slots"] for a,q,r,s in states),"capacity")
        outputs=[bytearray() for _ in range(16)]
        ended=set()
        counts=[0]*16
        boundary=record["boundary"]
        check(1<=boundary<len(states) and states[boundary-1][:2]==[6,2],"wrong handoff point")
        started=set()
        for tick,events in enumerate(record["ticks"]):
            ids={row[0] for row in events}
            check(len(ids)==len(events) and all(0<=i<16 for i in ids),"invalid event IDs")
            if tick<boundary:
                started.update(ids)
                check(not ended and all(not e[3] for e in events),"finished before handoff")
                if tick+1==boundary:
                    check(started==set(range(6)),"missing initial decoder")
            mixed+=bool(any(i<8 for i in ids) and any(i>=8 for i in ids))
            for index,generated,piece,finish in events:
                counts[index]+=1
                check(index not in ended and generated==counts[index]<=8,"repeated or missing token")
                outputs[index].extend(bytes.fromhex(piece))
                if finish:
                    check(finish=="length" and generated==8,"unexpected end")
                    ended.add(index)
        check(len(ended)==16,"incomplete job")
        for i,answer in enumerate(outputs):
            k=8*j+i%8
            arm=old if i<8 else new
            check(answer.decode()==refs[arm][k],"version drift")
            if i<8 and refs[old][k]!=refs[new][k]:
                distinct+=1
                active+=i<6
                queued+=i>=6
    check(active and queued and mixed,"no observable difference")
    return dict(distinct=distinct,decoding=active,waiting=queued,mixed_ticks=mixed,
                peak_reserved=max(s[3] for rec in records for s in rec["states"]))


def handoff(engine, source, tasks, j):
    order=VERSIONS[::1 if j%2==0 else -1]
    def stage(arm):
        report=json.loads((source/f"{arm}.json").read_text())["fit"]
        return engine._stage(artifact(source,arm),report["adapter_id"],report["parent_id"])
    states,ticks,ids=[],[],{}
    def send(version):
        for prompt,_ in tasks:
            key=engine._submit(version,prompt,8)
            check(key not in ids,"reused key")
            ids[key]=len(ids)
    def step():
        ticks.append([[ids[e.id],e.generated,e.piece.hex(),e.finish] for e in engine.tick()])
        stats=engine.stats()
        states.append([stats[k] for k in ("active","queued","resident","reserved")])
    old=stage(order[0])
    send(old)
    started=set()
    for _ in range(32):
        step()
        started.update(row[0] for row in ticks[-1])
        if len(started)==6:
            break
    check(started==set(range(6)) and states[-1][:2]==[6,2],"no six active streams")
    boundary=len(ticks)
    start=perf_counter_ns()
    new=stage(order[1])
    check(engine._retire(old),"retire failed")
    elapsed=perf_counter_ns()-start
    try:
        engine._submit(old,tasks[0][0],8)
    except ValueError:
        denied=True
    else:
        raise RuntimeError("retired version accepted new work")
    send(new)
    for _ in range(128):
        step()
        if states[-1][:2]==[0,0]:
            break
    check(engine._retire(new),"retirement failed")
    return dict(order=list(order),boundary=boundary,denied=denied,states=states,ticks=ticks,switch_ns=elapsed)


def main(mode,source,confirmation,out):
    spec=identity(source,confirmation)
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        (out/"plan.json").write_text(json.dumps(spec))
    else:
        check(mode=="audit" and json.loads((out/"plan.json").read_text())==json.loads(json.dumps(spec)),
              "changed handoff inputs")
    for backend in BACKENDS:
        refs={arm:json.loads((confirmation/f"{backend}-{arm}.json").read_text())["answers"] for arm in VERSIONS}
        path=out/f"{backend}.json"
        if mode=="run":
            tasks=spec["confirmation"]["tasks"]
            with c.Engine(MODEL,backend=backend,slots=spec["slots"],concurrency=spec["concurrency"],
                          q8=True if backend=="cpu" else None) as engine:
                check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"),"wrong build")
                records=[handoff(engine,source,tasks[i:i+8],i//8) for i in range(0,48,8)]
            path.write_text(json.dumps(records))
        print(backend,validate(json.loads(path.read_text()),refs,spec),flush=True)


if __name__=="__main__":
    main(sys.argv[1],*map(Path,sys.argv[2:]))
