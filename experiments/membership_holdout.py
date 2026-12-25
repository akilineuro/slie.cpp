"""Prospective offline transfer and retention test of three frozen membership fits."""
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_code import q,task,digest,check,fixtures,evidence,values
from experiments.membership_cycle import fresh
from experiments.audit_membership_code import verify_cost

VERSIONS=("base","parent","child","expanded")
DOMAINS=(("bookings","slots",304),("sensors","readouts",400),
         ("runs","intervals",496),("routes","legs",592))
ARITHMETIC=(
    ((0,1,1,0,0,0),"combine_silos","east","west","Return the total of both grain counts."),
    ((0,1,-1,0,0,0),"tickets_left","printed","sold","Subtract sold tickets from printed tickets."),
    ((0,0,0,0,1,0),"seat_capacity","benches","seats","Return the number of benches times seats per bench."),
    ((0,-1,1,0,0,0),"net_rise","bottom","top","Return top minus bottom without taking absolute value."),
    ((0,2,2,0,0,0),"trim_length","width","height","Compute the perimeter of a rectangular panel."),
    ((0,0,0,1,0,1),"radial_cost","dx","dy","Add the squares of both displacements."),
    ((0,1,0,0,1,0),"spare_carton","units","cartons","Count the units in all cartons plus one spare carton of the same size."),
    ((0,0,0,1,-2,1),"squared_gap","estimate","reading","Square the difference between estimate and reading."))
BITS=(
    ("|","enabled_lamps","dawn","dusk","Return the bitwise OR of the two light masks."),
    ("&","agreed_flags","alpha","beta","Return the bitwise AND of both integer flag masks."),
    ("^","changed_lanes","start","end","Return the bitwise XOR of the lane masks."),
    ("|","occupied_seats","morning","night","Set each bit present in at least one occupancy mask."),
    ("&","shared_days","mine","theirs","Select only bits set in both calendar masks."),
    ("^","disputed_bits","draft","final","Set a bit exactly where the two integer masks differ."),
    ("&","both_ready","upstream","downstream","Intersect the two integer readiness masks bit by bit."),
    ("|","all_warnings","local","remote","Combine warning masks so a bit in either input survives."))


def cases():
    for name,keys,n in DOMAINS:
        for kind in ("pair","nested"):
            for demand in ("few","many"):
                yield "holdout",name,keys,n,kind,demand


def rewrite(case):
    group,name,keys,n,kind,demand=case
    item="tuples" if kind=="pair" else "lists"
    workload=("two probes, one for each of the first two entries" if demand=="few" else
              f"{n} probes repeating the final entry, an absent entry, the first entry, the final entry")
    return (group,name,keys,"queries",
        f"Optimize initialization plus lookups. Choose set({keys}) or {keys} as the membership container "
        f"for {workload}. The input {keys} holds {n} distinct two-integer {item} in a Python list.")


def tasks():
    return [*(task(c) for c in cases()),*(rewrite(c) for c in cases()),*ARITHMETIC,*BITS]


def load(folder,name):
    return json.loads((folder/(name+".json")).read_text())


def artifacts(source,cycle,replay):
    files={}
    for name,folder,stem in (("parent",source,"candidate"),("child",cycle,"child"),("expanded",replay,"expanded")):
        info=load(folder,"fit")["info"]
        path=folder/(stem+".slie")
        expected=q.BASE if name=="parent" else files["parent"][1]
        check(info["parent_id"]==expected,"unexpected adapter lineage")
        files[name]=(path,info["adapter_id"],expected)
    return files


def specification(build,model,library,files):
    inputs=list(map(q.prompt,tasks()))
    used={q.prompt(task(c)) for c in [*fixtures(),*fresh()]}
    check(len(set(inputs))==len(inputs)==48 and not used.intersection(inputs),"non-disjoint prompts")
    return dict(prompts=inputs,cases=list(cases()),arithmetic=ARITHMETIC,bits=BITS,
                versions=VERSIONS,model=digest(model),library=digest(library),cli=digest(build/"slie"),
                adapters={k:[digest(p),i,parent] for k,(p,i,parent) in files.items()},
                driver=digest(__file__),trace=digest(q.__file__),release=False,
                gate="gain complete quartets in both frames, zero invalid choices or lost frozen successes across all panels")


def run(build,model,source,cycle,replay,out):
    out.mkdir(mode=0o700,exist_ok=False)
    files=artifacts(source,cycle,replay)
    costs=[evidence(c) for c in cases()]
    for case,cost in zip(cases(),costs,strict=True):
        verify_cost(case,cost)
    with q.Engine(model,slots=2048,backend="metal",q8=False,concurrency=4) as engine:
        plan=specification(build,model,engine._lib._name,files)
        check(plan["model"]==load(source,"plan")["model"],"changed model")
        (out/"plan.json").write_text(json.dumps(dict(plan,costs=costs)))
        for name in VERSIONS:
            slot=0
            if name!="base":
                slot=engine._stage(*files[name],final_down=True)
            try:
                for width in (4,1):
                    start=time.monotonic()
                    bank=q.trace(engine,slot,tasks() if width==4 else tasks()[::-1],width)
                    elapsed=time.monotonic()-start
                    (out/f"{name}-{width}.json").write_text(json.dumps(bank))
                    print(name,width,elapsed,flush=True)
            finally:
                if slot:
                    check(engine._retire(slot),"retirement failed")
        restored=q.trace(engine,0,tasks(),4)
        (out/"retired.json").write_text(json.dumps(restored))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
