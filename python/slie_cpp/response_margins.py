"""Aggregate native diagnostics. Never return prompt IDs, answers or generated text."""

from statistics import fmean

REQUESTED_LEAD = 2.0


def requested_positions(sequences, repairs):
    """Bind the trainer's actual constraints, including teacher-forced suffixes."""
    positions = set()
    for i, (prompt, answer) in enumerate(sequences):
        for j, target in enumerate(answer):
            if (tuple(prompt) + tuple(answer[:j]), target) in repairs:
                positions.add((i, j))
    return positions


def summarize(traces, correct, requested, endings):
    """Separate actual first divergences from counterfactual later decisions."""
    n = len(traces) // 2
    if not n or len(traces) != 2 * n or len(traces) != len(correct):
        raise ValueError("missing native context pair")
    groups = {}
    for mode, offset in (("plain", 0), ("prefixed", n)):
        counts = {
            "opening": 0,
            "continuation": 0,
            "stop": 0,
            "unterminated": 0,
            "complete": 0,
        }
        requested_gaps = []
        reached = []
        for i in range(offset, offset + n):
            row = traces[i]
            stage = "complete" if correct[i] else "unterminated"
            diverged = False
            for j, (target, winner, _, gap) in enumerate(row):
                if (i, j) in requested:
                    requested_gaps.append(gap)
                    if not diverged:
                        reached.append(gap)
                if not diverged and target != winner:
                    diverged = True
                    if not j:
                        stage = "opening"
                    elif j == len(row) - 1 and target in endings:
                        stage = "stop"
                    else:
                        stage = "continuation"
            counts[stage] += 1
        groups[mode] = {
            "responses": counts,
            "requested": len(requested_gaps),
            "reached": len(reached),
            "met_lead": sum(v >= REQUESTED_LEAD for v in requested_gaps),
            "reached_met_lead": sum(v >= REQUESTED_LEAD for v in reached),
            "mean_margin": fmean(requested_gaps) if requested_gaps else None,
            "minimum_margin": min(requested_gaps, default=None),
        }
    return groups
