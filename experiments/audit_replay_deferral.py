"""Reconstruct the measured load, admission decisions and streamed responses."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import replay_deferral as run
import audit_replay_contention as audit
import audit_admission_http as admission
from replay_deferral import SECOND, check, due, trial


def decisions(data, cfg):
    work = data["work"]
    origin = work["origin"]
    settings = cfg["pressure"]
    quiet = settings["quiet_ms"] * 1_000_000
    busy = False
    previous = {}
    timeline = []
    until = origin + quiet
    for sample, tick in zip(data["samples"], data["ticks"], strict=True):
        at, pending, gap = sample
        begin, end, batch, state = tick
        check(begin-100_000 <= at-origin <= end+100_000 and pending == sum(state[:2]),
              "pressure sample outside tick or incorrect load")
        expected = 0
        for i, _, _, finish, *_ in batch:
            if i in previous:
                expected = max(expected, at-previous[i])
            if finish:
                previous.pop(i, None)
            else:
                previous[i] = at
        check(expected == gap, "incorrect inter-token gap")
        high = pending > settings["max_pending"]
        if high or busy or gap > settings["max_gap_ms"] * 1_000_000:
            until = at + quiet
        busy = high
        timeline.append((at, busy, until))
    check(not previous and data["polls"], "missing decisions or open streams")
    last = origin + work["requested"]
    check(SECOND <= work["requested"] <= SECOND + 100_000_000, "unexpected job request")
    check(data["polls"][0][0] - last <= 50_000_000 and
          origin + work["begin"] - data["polls"][-1][0] <= 100_000_000, "unexplained start delay")
    deferred = data["mode"] == "deferred"
    for n, (at, ready) in enumerate(data["polls"]):
        check(last <= at <= origin+work["begin"] and type(ready) is bool, "invalid poll")
        last = at
        # Tick observations precede the synchronized update by one stats read.
        # Allow 1 ms for that read and the two independent timer samples.
        before = [(t,b,u) for t,b,u in timeline if t <= at]
        check(before, "no load sample before poll")
        t, high, until = before[-1]
        if at-t > 1_000_000 and abs(at-until) > 1_000_000:
            check(ready == (not high and at >= until), "unexpected pressure decision")
        check((ready or not deferred) == (n == len(data["polls"])-1), "incorrect fit start")
    return round((work["begin"]-work["requested"])/SECOND, 3)


def main(out):
    with run.settings():
        cfg = run.spec()
    check(json.loads((out/"plan.json").read_text()) == json.loads(json.dumps(cfg)), "changed inputs")
    refs = json.loads((out/"reference.json").read_text())
    pieces = audit.vocabulary("build/slie", trial.MODEL, {x for row in refs for x in row})
    expected = json.loads((trial.FIXTURE/"result.json").read_text())
    summaries, rows = [], []
    for i, mode in enumerate(cfg["order"]):
        data = json.loads((out/f"{i}.json").read_text())
        check(data["mode"] == mode, "wrong order")
        delay = decisions(data, cfg)
        begin = data["work"]["begin"]
        # These fits deliberately cover different portions of the arrival schedule.
        with patch.object(audit, "due", due), patch.object(admission, "due", due):
            summary, timings = audit.audit(dict(data, mode="parallel"), refs, pieces,
                                          dict(cfg, window=[begin, begin+SECOND]), expected)
            summary["common"] = audit.window(timings, cfg, *cfg["window"])
            summary["tail"] = audit.window(timings, cfg, cfg["transition"], 24*SECOND)
        summaries.append(dict(summary, mode=mode, delay=delay, ready_at_request=data["polls"][0][1]))
        rows.append(timings)
    with patch.object(audit, "due", due):
        for summary, stages in zip(summaries, audit.paired_stages(rows, cfg), strict=True):
            print(json.dumps(dict(summary, paired_ms=stages)))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
