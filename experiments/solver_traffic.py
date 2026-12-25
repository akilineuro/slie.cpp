"""Compare the same steady traffic with absent, serial and parallel solver load."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_churn import audit,check

ORDER = ("0a","1a","8a","8b","1b","0b")


def compare_trials(trials):
    first = trials["0a"]
    config = first["config"]
    check(config["extra"]>0 and set(trials)==set(ORDER),"incomplete trial")
    seen = set()
    results = {}
    for name in ORDER:
        run = trials[name]
        threads = int(name[0])
        check(run["config"]==dict(config,solver_threads=threads)
              and run["refs"]==first["refs"],"incompatible arms")
        signature = tuple((r["sent"],r["end"]) for r in run["rows"])
        check(signature not in seen,"duplicated run")
        seen.add(signature)
        report = audit(run)
        check(report["native_counters_checked"],"missing work counters")
        load = run["solver_load"]
        if threads:
            check(load and type(load["solves"]) is int and load["solves"]>0
                  and config["seconds"]<=load["solve_seconds"]<=load["child_end"]+.01<math.inf
                  and run["elapsed"]<=load["traffic_end"]<=load["child_end"],
                  "insufficient overlap evidence")
        else:
            check(load is None,"unexpected background load")
        results[name] = dict(threads=threads,solver_load=load,**report)
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args = parser.parse_args()
    print(json.dumps(compare_trials({name:json.loads((args.directory/f"{name}.json").read_text())
                                     for name in ORDER}),indent=2))
