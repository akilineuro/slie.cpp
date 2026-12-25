"""Score the completed outputs independently, counting deadlines over all offers."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys

from stride_width import GRID,score,check,trial,r
from audit_stride_retry import grade


def reference():
    tasks = list(trial.mixed.tasks())
    rows = r.read(trial.REF)["rows"]
    lines = {row["i"]:row["line"] for row in rows}
    check(len(rows)==len(tasks)==96 and set(lines)==set(range(96)),"reference coverage")
    correct = {i for i,t in enumerate(tasks) if grade(t,bytes.fromhex(lines[i]))}
    check(len(correct)==46,"reference grading")
    return lines,correct


def quality(events,start,schedule,lines,correct):
    kept,passed,on_time = set(),set(),set()
    for index,_,end,record in events:
        check(type(index) is int and 0<=index<len(schedule) and index not in kept,"invalid delivery")
        task = (index*37)%96
        check(record["i"]==task and record["line"]==lines[task],"delivery mismatch")
        kept.add(index)
        elapsed = end-start-schedule[index][0]
        check(elapsed>=0,"early delivery")
        if task in correct:
            passed.add(index)
            if elapsed<=trial.SECOND:
                on_time.add(index)
    answerable = sum((i*37)%96 in correct for i in range(len(schedule)))
    return dict(reference_correct=answerable,correct=len(passed),correct_timely=len(on_time),
                correct_late=len(passed-on_time),correct_refused=answerable-len(passed))


def assess(root,order,cycles):
    log = StringIO()
    with redirect_stdout(log):
        score(root,order,cycles)
    lines,correct = reference()
    schedule = list(trial.arrivals())[:800*cycles]
    reports = []
    for row in map(json.loads,log.getvalue().splitlines()):
        folder = root/str(row["index"])
        start = r.read(folder/"result.json")["start"]
        with (folder/"rows").open() as stream:
            extra = quality(map(json.loads,stream),start,schedule,lines,correct)
        reports.append(dict(**row,**extra))
    check(len(reports)==len(order),"incomplete profiles")
    return reports


if __name__=="__main__":
    for row in assess(Path(sys.argv[1]),GRID,1):
        print(json.dumps(row))
