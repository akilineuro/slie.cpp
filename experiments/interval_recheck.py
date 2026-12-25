"""Post-hoc range certificates and independent comparison of frozen outputs."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import interval_strategy as s
from slie_cpp import interval_checks


def classify(t,row):
    raw=bytes.fromhex(row["raw"])
    return interval_checks.verdict(t[2],t[3],s.sites(t)[0],raw)


def assess(tasks,bank):
    labels={s.q.prompt(t):classify(t,bank[s.q.prompt(t)]) for t in tasks}
    wins={p for p,v in labels.items() if v=="pass"}
    groups={t[1] for t in tasks}
    complete={key for key in groups if all(s.q.prompt(t) in wins for t in tasks if t[1]==key)}
    return wins,complete,dict(Counter(labels.values()))


def run(build,model,lib,out):
    s.run("audit",build,model,lib,out)
    results={}
    for arm in s.ARMS:
        bank=s.r.read(out,arm)[0]
        wins,complete,counts=assess(s.TASKS,bank)
        results[arm]=wins
        print("extended",arm,counts,sorted(complete),"vs direct",
              len(wins-results["direct"]),len(results["direct"]-wins))
    return results


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
