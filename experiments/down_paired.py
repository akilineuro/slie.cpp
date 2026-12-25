"""Compare the previously measured single repair with four reproduced XOR errors."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import resource
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_qualification as q

REPAIRS = q.TRAIN + [q.PRIMARY[1], q.CONFIRM[1], q.CONFIRM[3]]
PRIMARY = [
    ("^","odd_routes","send","receive","For two integer masks mark routes open in just one direction."),
    ("^","distinct_permits","free_mask","pro_mask","Return the non-overlapping bits of these integer masks."),
    ("^","single_entry","front","rear","Return an integer marking the bits set in exactly one input."),
    ("^","bit_changes","start_bits","end_bits","Return an integer with ones wherever the two bit patterns differ."),
]
CONFIRM = [
    ("^","solo_license","client_a","client_b","Given two integer masks include a feature if exactly one client holds it."),
    ("^","unmatched_pins","high_bits","low_bits","Find the non-overlapping positions of two integer bitfields."),
    ("^","different_ports","west","east","For each bit return one if the two integer inputs disagree there."),
    ("^","one_path","forward_mask","reverse_mask","Build an integer mask of paths usable in one direction but not both."),
]
RETENTION = [
    ("&","dual_routes","send","receive","For two integer masks mark routes open in both directions."),
    ("&","common_permits","free_mask","pro_mask","Return the overlapping bits of these integer masks."),
    ("&","dual_license","client_a","client_b","Given two integer masks include a feature if both clients hold it."),
    ("&","both_paths","forward_mask","reverse_mask","Build an integer mask of paths usable in both directions."),
    ("|","any_entry","front","rear","Return the bitwise union of the two integer masks."),
    ("|","all_ports","west","east","Return the bitwise OR of these two integers."),
    ("+","token_total","sent","received","Return the sum of the two token counts."),
    ("-","remaining_budget","limit","used","Subtract the used amount from the limit."),
]
BANKS = dict(training=REPAIRS+q.REPLAY,primary=PRIMARY,confirmation=CONFIRM,retention=RETENTION)
TASKS = sum(BANKS.values(), [])


def verify_failures(before, repeat):
    for t in REPAIRS:
        p = q.prompt(t)
        raw = bytes.fromhex(before[p]["raw"])
        wrong = q.canonical(t).replace(" ^ ", " & ").rstrip("\n").encode()
        if (before[p]["raw"]!=repeat[p]["raw"] or raw.partition(b"\n")[:2]!=(wrong,b"\n")
                or q.hit(t,before[p]) or not q.correct(t,q.canonical(t))):
            raise ValueError("unverified operator failure: "+t[1])


def plan(ids, collect):
    keys = []
    for t in REPAIRS:
        op = len(ids[q.prompt(t)+" "+t[2]])
        keys.append(collect(t,op,op+1,False))
    # Hold all protection inputs constant so only the supervised operators change.
    p = q.prompt(REPAIRS[0])
    guards = [collect(REPAIRS[0],len(ids[p]),len(ids[p+" "+REPAIRS[0][2]]),True)]
    for i,t in enumerate(q.REPLAY):
        p = q.prompt(t)
        start = len(ids[p]) if not i else len(ids[p+" "+t[2]])
        guards.append(collect(t,start,None if not i else start+1,True))
    return guards, [("single",keys[:1]),("multiple",keys)]


def observed_guard(task,ids,before,repeat,deadline):
    p = q.prompt(task)
    row = before[p]
    generated = row["generated"]
    if (not q.semantic_hit(task,row) or row["raw"]!=repeat[p]["raw"]
            or generated!=repeat[p]["generated"] or not 1<=len(generated)<=16
            or any(type(i) is not int or not 0<=i<2**32 for i in generated)):
        raise ValueError("unverified generated replay")
    return q.Repair(q.SCOPE,deadline,len(ids[p]),ids[p]+tuple(generated),
                    True,True,True,True,replay_only=True)


def attach_paths(jobs,banks,ids,before,repeat,deadline,first,second):
    if len(jobs)!=2:
        raise ValueError("expected two replay conditions")
    result = []
    for (group,records,guards),tasks in zip(jobs,(first,second),strict=True):
        if len(set(tasks))!=len(tasks) or not set(tasks)<=set(banks["training"]):
            raise ValueError("invalid observed replay split")
        extra = [observed_guard(t,ids,before,repeat,deadline) for t in tasks]
        result.append((group,records,guards+extra))
    return result


def run(build, model, out, *, banks=BANKS, repairs=REPAIRS, verify=verify_failures, make_plan=plan,
        repeat_tasks=None, replay_plan=None, observed=(), compact=False, protect_both=False, extra_observed=(), shared_scores=False, center_group=None, match_norm=False, divergence_plan=None, training_threads=1):
    tasks_all = sum(banks.values(), [])
    out.mkdir(mode=0o700, parents=True,exist_ok=False)
    cli = build/"slie"
    ids = q.encode(cli,model,tasks_all)
    deadline = time.time()+1800
    with tempfile.TemporaryDirectory() as tmp, q.Engine(model,slots=512,concurrency=4,q8=False) as engine:
        before = q.trace(engine,0,tasks_all,2)
        repeat = q.trace(engine,0,repairs if repeat_tasks is None else repeat_tasks,1)
        verify(before,repeat)
        print("verified",len(repairs),"repeated failures",flush=True)

        def collect(t, first, end, replay):
            return q.Repair(q.SCOPE,deadline,first,ids[q.prompt(t)+q.canonical(t)][:end],
                                      True,True,True,True,replay_only=replay)
        if divergence_plan is not None:
            if not match_norm or replay_plan is not None:
                raise ValueError("incompatible divergence comparison")
            from experiments.token_traces import audit_answers
            audit_answers(cli,model,[{p:before[p] for p in repeat},repeat])
            jobs = divergence_plan(ids,collect,before,repeat)
        elif replay_plan is None:
            replay, fits = make_plan(ids,collect)
            jobs = [(group,records,replay) for group,records in fits]
        else:
            jobs = replay_plan(ids,collect)
        if observed or extra_observed:
            jobs = attach_paths(jobs,banks,ids,before,repeat,deadline,
                                observed if protect_both else (),[*observed,*extra_observed])
        evaluations = []
        for index,(group,records,replay) in enumerate(jobs):
            # Same token sequence, different label ranges. Keep deduplication per fit.
            d = q.Deployment(engine,q.SCOPE,mode="manual")
            guards = [d.collect(r) for r in replay]
            subset = [d.collect(r) for r in records]
            started = time.monotonic()
            c = d.fit_final_down(build/"slie-fit-down",model,Path(tmp)/(group+".slie"),subset,
                                 replay_keys=guards,requested=True,compact=compact,center_triples=group==center_group,
                                 match_triples=group if match_norm and divergence_plan is None else None,
                                 fixed_norm=divergence_plan is not None,training_threads=training_threads)
            fit_time = time.monotonic()-started
            if hashlib.sha256(c.path.read_bytes()[:-32]).hexdigest()!=c.digest or c.parent!=q.BASE:
                raise ValueError("wrong artifact")
            print(group,"fit",c.digest,fit_time,flush=True)
            slot = engine._stage(c.path,c.digest,q.BASE,final_down=True)
            after = q.trace(engine,slot,tasks_all,2)
            if not engine._retire(slot):
                raise RuntimeError("retirement failed")
            with q.Engine(model,slots=512,concurrency=4,q8=False) as independent:
                slot = independent._stage(c.path,c.digest,q.BASE,final_down=True)
                shadow = q.trace(independent,slot,tasks_all,4)
            evaluations.append((group,records,replay,d,c,after,shadow,fit_time))
            if not shared_scores:
                if index==0:
                    q.score_rows(cli,model,tasks_all,ids,None,before)
                q.score_rows(cli,model,tasks_all,ids,c.path,after)
        if shared_scores:
            from experiments.down_scores import compare
            started = time.monotonic()
            compare(cli,model,tasks_all,ids,before,[(x[4],x[5]) for x in evaluations])
            print("shared scoring seconds",time.monotonic()-started,flush=True)
        for group,records,replay,d,c,after,shadow,fit_time in evaluations:
            for name,tasks in banks.items():
                print(group,name,q.metrics(tasks,before,after,judge=q.semantic_hit),flush=True)
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
            results,e = q.evidence(c,before,after,shadow,peak,banks,repairs[:len(records)],judge=q.semantic_hit)
            try:
                with d._lock:
                    d._validate(c,e)
            except q.EvidenceRejected:
                decision = "rejected"
            else:
                decision = "eligible for review"
            print(group,decision,asdict(e),flush=True)
            if d.stats()["version"]!=q.BASE or d.stats()["canary"]:
                raise RuntimeError("unexpected release")
            norm = None
            if match_norm:
                from experiments.down_assignment import measure_norm
                norm = measure_norm(c.path)
            (out/(group+".json")).write_text(json.dumps(dict(scorer="bits-v2",before=before,repeat=repeat,after=after,
                shadow=shadow,results=results,evidence=asdict(e),decision=decision,fit_seconds=fit_time,
                training_threads=training_threads,fixed_norm=divergence_plan is not None,shared_scores=shared_scores,center_triples=group==center_group,update_norm=norm,supervised=len(records),targets=sum(len(r.ids)-r.first for r in records),compact=compact,protected=sum(len(r.ids)-r.first for r in replay)),indent=2,allow_nan=False))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
