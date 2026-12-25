"""Time a fresh parent and candidate evaluation with no precomputed verdicts."""
import sys
from time import perf_counter
from first_scale import ROOT, FULL, PARENT, artifact, r, check, base, fit, save
from early_risk import ROOT as EARLY
from stride_update_eval import generate, DEST
from paired_trace_grade import PairedPanel


def settings():
    n = r.read(ROOT/"selection.json")["strength"]
    spec = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
    probe = r.read(EARLY/"plan.json")["spec"]
    check(spec["prefix"]==probe["prefix"],"shared prefix")
    merged = dict(prefix=spec["prefix"],tasks=spec["tasks"]+probe["tasks"],
                  lengths=spec["lengths"]+probe["lengths"])
    check(len(spec["tasks"])==144 and len(merged["tasks"])==272,"coverage")
    paths = [__file__,ROOT/"selection.json",ROOT/"plan.json",artifact(n),PARENT,FULL,
             FULL.parent/"answers.json",base.ROOT/"answers.json",EARLY/"plan.json",EARLY/"parent.json",
             fit.BASE/"int4.json",DEST/"parent/int4-fresh.json","experiments/paired_trace_grade.py",
             "experiments/verified_trace.py"]
    inputs = {str(p):r.t.digest(p) for p in paths}
    check(all(r.t.digest(p)==digest for p,digest in r.read(ROOT/"plan.json")["inputs"].items()),
          "environment")
    return merged,n,inputs


def collect():
    spec,n,inputs = settings()
    check(not (ROOT/"cold.json").exists(),"existing run")
    start = perf_counter()
    parent = generate(PARENT,spec)
    loaded = perf_counter()
    panel = PairedPanel(spec,parent)
    ready = perf_counter()
    bank = generate(artifact(n),spec)
    generated = perf_counter()
    values,hits = panel.verify(list(range(272)),bank)
    done = perf_counter()
    times = dict(parent_generation=loaded-start,parent_verification=ready-loaded,
                 candidate_generation=generated-ready,candidate_verification=done-generated,total=done-start)
    def encode(v):
        return [[x.primary,x.supplemental,x.line.hex()] for x in v]
    save(ROOT/"cold.json",dict(inputs=inputs,parent=parent,bank=bank,marks=encode(panel.parent),
                              result=encode(values),hits=hits,times=times))
    print(n,hits,times)


if __name__=="__main__":
    check(sys.argv[1:]==["run"],"mode")
    collect()
