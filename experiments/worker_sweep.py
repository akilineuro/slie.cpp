"""Measure local capacity at matched rates, alternating worker order between repeats."""
import argparse
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.traffic import evaluate, check_build
from experiments.audit_arrivals import audit


def schedule(workers, rates, repeats, backend="metal"):
    if not workers or not rates or repeats < 1:
        raise ValueError("specify workers, rates and positive repeats")
    if len(set(workers)) != len(workers) or len(set(rates)) != len(rates):
        raise ValueError("duplicate worker or rate")
    if backend not in ("cpu","metal"):
        raise ValueError("invalid backend")
    ceiling = 2**31-1
    if any(not 1 <= active <= ceiling or budget < 0 for active,budget in workers):
        raise ValueError("invalid active count or prefill budget")
    if any(not 0 < rate < math.inf for rate in rates):
        raise ValueError("invalid rate")
    grid = list(itertools.product(rates,workers))
    return [dict(repeat=i+1, rate=r, active=a, decode_prefill_budget=b)
            for i in range(repeats) for r,(a,b) in (grid if i%2 == 0 else reversed(grid))]


def sweep(args):
    workers = [tuple(pair) for pair in args.worker]
    if not 0 < args.reference_rate < math.inf or not 0 < args.minimum <= 1:
        raise ValueError("invalid reference rate or deadline fraction")
    if args.max_rss_bytes is not None and args.max_rss_bytes < 1:
        raise ValueError("invalid memory limit")
    common = args.load_args
    if common[:1] == ["--"]:
        common = common[1:]
    load_parser = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    load_parser.add_argument("--backend",default="metal")
    options,_ = load_parser.parse_known_args(common)
    plan = schedule(workers,args.rates,args.repeats,options.backend)
    if any(s.split("=")[0] in ("--rate","--active","--decode-prefill-budget") for s in common):
        raise ValueError("use sweep options for worker settings and rates")
    ref = dict(rate=args.reference_rate,active=workers[0][0],decode_prefill_budget=workers[0][1])
    args.out.mkdir(parents=True,exist_ok=False)

    def write(name, data):
        path = args.out / (name+".json")
        with path.open("x") as stream:
            json.dump(data,stream,indent=2,allow_nan=False)
        return path

    write("plan",dict(reference=ref, samples=plan, load_args=common, minimum=args.minimum,
                      max_rss_bytes=args.max_rss_bytes))
    samples = []
    for i, settings in enumerate([ref,*plan]):
        command = [sys.executable,str(Path(__file__).with_name("arrival_load.py")),*common]
        for key in ref:
            command.extend(["--"+key.replace("_","-"),str(settings[key])])
        data = json.loads(subprocess.check_output(command))
        if any(data["config"][key] != settings[key] for key in ref):
            raise ValueError("load settings changed")
        if i == 0:
            reference = data
            baseline = write("reference",data)
        else:
            samples.append(write(f"sample-{i:04}",data))
        check_build(data,reference)
        audit(data,reference)
        print(i,settings,data["summary"]["on_time_per_second"],flush=True)
    report = evaluate(baseline,samples,args.minimum,args.repeats,True,args.max_rss_bytes)
    write("report",report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--worker",type=int,nargs=2,action="append",required=True,
                        metavar=("ACTIVE","DECODE_PREFILL_BUDGET"))
    parser.add_argument("--reference-rate",type=float,required=True)
    parser.add_argument("--rates",type=float,nargs="+",required=True)
    parser.add_argument("--repeats",type=int,default=2)
    parser.add_argument("--minimum",type=float,required=True)
    parser.add_argument("--max-rss-bytes",type=int)
    parser.add_argument("load_args",nargs=argparse.REMAINDER,help="after -- pass common arrival_load options")
    print(json.dumps(sweep(parser.parse_args())["leaders"],indent=2))
