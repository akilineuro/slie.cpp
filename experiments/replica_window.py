"""Compare a shared adapter admission allowance with completion-only monitoring."""
import argparse
import hashlib
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.probe_cost import (ROOT, FRESH, SCOPE, POLICY, Engine, Deployment, banks,
                                    encode, fit, evaluate, line_probe, probe_tasks, save)

COUNT = 12
WIDTH = 4
TIMEOUT = 60000


def workload(groups):
    # Both workers see every held-out task once in different orders.
    tasks = [(bank+suffix,t.name) for bank in ("primary","confirmation")
             for pair in zip(groups[bank],groups[bank+"_controls"],strict=True)
             for suffix,t in zip(("","_controls"),pair,strict=True)]
    return [tasks, tasks[13:]+tasks[:13]]


def run(out,limit,batch=1,prefill=None,pace=0,*,budgets=None):
    model,build = ROOT/"models/qwen.gguf",ROOT/"build"
    out.mkdir()
    groups = banks(FRESH)
    probes = [line_probe(t) for t in probe_tasks()]
    with model.open("rb") as stream:
        digest = hashlib.file_digest(stream,"sha256").hexdigest()
    save(out/"protocol.json",dict(batch=batch,prefill=prefill,pace=pace,
        at_dispatch=prefill is not None or bool(pace),policy=POLICY,model=digest,limit=limit,count=COUNT,
        width=WIDTH,timeout_ms=TIMEOUT,workload=workload(groups),
        probes=[p.prompt for p in probes]))
    if budgets is not None:
        save(out/"budgets.json",list(budgets))
    rows = encode(sum(groups.values(),[]),model,build)
    with Engine(model,slots=2048,concurrency=12) as first, first.replica() as second:
        d = Deployment(first,SCOPE,mode="auto",replicas=[second],quality_probes=probes,
                       quality_decode_interval=pace,quality_prefill_limit=prefill,
                       quality_batch_size=batch,quality_every=COUNT,quality_admission_limit=limit,
                       quality_timeout_ms=TIMEOUT,min_canaries=1,canary_every=2)
        c = fit(d,first,model,build,out,groups,rows,unit_gap=True)
        print(c.digest,flush=True)
        e,traces = evaluate(c,digest,groups,rows,out,model,build)
        if budgets is not None:
            from experiments.window_traffic import sweep
            return sweep(d,c,e,groups,traces,workload(groups),WIDTH,out,budgets)
        from experiments.window_traffic import serve
        serve(d,c,e,groups,traces,workload(groups),WIDTH,out)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--limited",action="store_true")
    parser.add_argument("--batch",default=1,type=int,choices=range(1,65))
    parser.add_argument("--prefill",type=int,choices=range(1,65))
    parser.add_argument("--pace",type=int,default=0)
    parser.add_argument("--budgets",type=int,nargs="+",choices=range(65),
                        help="CPU decode-time prompt budgets in run order, zero disables the cap")
    args = parser.parse_args()
    if args.budgets and not (args.limited and args.prefill and not args.pace):
        parser.error("budget comparisons require --limited, --prefill and no --pace")
    run(args.out,COUNT if args.limited else None,args.batch,args.prefill,args.pace,budgets=args.budgets)
