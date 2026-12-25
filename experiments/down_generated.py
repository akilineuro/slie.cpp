"""Compare equal-size replay sets using repeated, verified greedy answers."""
from dataclasses import replace
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_paths as prior
from experiments.down_paths import (q,paired,DEVELOPMENT,GUARDS,MATCHED,REPAIRS,EXTRA,
    OBSERVED,NESTED,VERIFIED,verify,check,measure_norm,divergences)

CASES = [
    ("badge_mask","day","night","Two integers encode badge permissions. Mark bits granted on {}.",
     "exactly one shift","both shifts","one or both shifts"),
    ("wire_changes","old_wire","new_wire","For these wire readings, select the positions {}.",
     "where the bits differ","where both bits are set","where at least one bit is set"),
    ("combine_headers","source_header","target_header","Return the bitwise {} of two integer headers.",
     "exclusive OR","AND","OR"),
    ("light_groups","inner","outer","Two integer masks represent light groups. Keep the lights lit in {}.",
     "one group but not both","both groups","either or both groups"),
    ("queue_flags","pending","running","Each bit identifies a job. Return an integer flagging jobs in {}.",
     "exactly one queue","both queues","at least one queue"),
    ("track_selection","left_track","right_track","For each channel, set its bit if it is enabled on {}.",
     "only one track","both tracks","one or both tracks"),
    ("pair_masks","small_mask","large_mask","Compute the bitwise {} of these two masks.",
     "exclusive disjunction","conjunction","inclusive disjunction"),
    ("grid_marks","north_grid","south_grid","Two integers store grid markings. Return positions marked in {}.",
     "one grid but not both","both grids","at least one grid"),
]
TRIPLES = [tuple((op,*case[:3],case[3].format(arg)) for op,arg in zip("^&|",case[4:],strict=True))
           for case in CASES]
ARITHMETIC = [
    ("+","chair_count","wood","steel","Add the two counts of chairs."),
    ("-","stock_left","initial","sold","Subtract sold from initial."),
    ("*","block_area","rows","columns","Multiply rows by columns."),
    ("%","tick_offset","ticks","period","Return the remainder of ticks divided by period."),
]
BANKS = dict(training=DEVELOPMENT,primary=[x for x,_,_ in TRIPLES[:4]],
             confirmation=[x for x,_,_ in TRIPLES[4:]],
             retention=[t for _,a,o in TRIPLES for t in (a,o)]+ARITHMETIC)


def prefixes(records):
    return {r.ids[:i] for r in records for i in range(r.first,len(r.ids))}


def uncovered(record,skip):
    """Never train and constrain the same next-token distribution."""
    first = record.first
    for i in range(first,len(record.ids)):
        if record.ids[:i] in skip:
            if first<i:
                yield replace(record,first=first,ids=record.ids[:i])
            first = i+1
    if first<len(record.ids):
        yield replace(record,first=first)


def extra_rows(ids,before,repeat,labels,guards):
    rows = []
    for t in DEVELOPMENT:
        row = before[q.prompt(t)]
        if not q.semantic_hit(t,row):
            continue
        if check(t,bytes.fromhex(row["raw"])).status!="equivalent":
            raise ValueError("unverified development answer")
        rows.append(paired.observed_guard(t,ids,before,repeat,labels[0].expires))
    success,trained,protected = map(prefixes,(rows,labels,guards))
    extra = [piece for r in rows for piece in uncovered(r,trained|protected)]
    if (len(rows)!=24 or len(success)!=131 or len(success&trained)!=10 or
            len(protected)!=75 or not protected<=success or trained&protected or
            prefixes(extra)!=success-trained-protected or sum(len(r.ids)-r.first for r in extra)!=46):
        raise ValueError("unexpected generated coverage")
    return extra


def make_plan(cli,model):
    def plan(ids,collect,before,repeat):
        _,labels,guards = prior.prior.plan(ids,collect,before,repeat)[1]
        observed = [paired.observed_guard(t,ids,before,repeat,labels[0].expires) for t in OBSERVED]
        extra = extra_rows(ids,before,repeat,labels,guards+observed)
        manual = prior.paths(cli,model,ids,labels[0].expires)
        if prefixes(manual)&prefixes(extra+guards+observed+labels):
            raise ValueError("unexpected manual overlap")
        print("generated protection 121 of 131 decisions, 10 supervised",flush=True)
        return [("paths",labels,guards+manual+observed),("generated",labels,guards+extra+observed)]
    return plan


if __name__=="__main__":
    os.environ.setdefault("SLIE_THREADS","4")
    build,model,out = map(Path,sys.argv[1:])
    paired.run(build,model,out,banks=BANKS,repairs=REPAIRS,verify=verify,
               repeat_tasks=DEVELOPMENT,divergence_plan=make_plan(build/"slie",model),
               compact=True,shared_scores=True,match_norm=True,training_threads=4)
