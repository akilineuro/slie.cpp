"""Aggregate trainer diagnostics only. No release or selection authority."""
from collections import Counter
import json
import math


def restoration_outcome(history):
    """Expose the late correction outcome without copying any trainer payload."""
    attempts = [i for i, s in enumerate(history) if "joint_restoration" in s]
    checks = [i for i, s in enumerate(history) if "joint_check" in s]
    if not attempts and not checks:
        return "not_triggered"
    if len(attempts) != 1 or not 2 <= attempts[0] < min(8, len(history)-1):
        raise ValueError("unexpected joint restoration sequence")
    i = attempts[0]
    proposal = history[i]["joint_restoration"]
    if type(proposal) is not dict or type(proposal.get("applied")) is not bool:
        raise ValueError("missing joint restoration decision")
    if not proposal["applied"]:
        if checks:
            raise ValueError("unexpected joint restoration measurement")
        return "forecast_rejected"
    if checks != [i+1]:
        raise ValueError("missing joint restoration measurement")
    measured = history[i+1]
    verdict = measured["joint_check"]
    if (type(verdict) is not dict or set(verdict) != {"repairs_kept", "floors_kept"}
            or any(type(v) is not bool for v in verdict.values())
            or type(measured.get("eligible")) is not bool
            or (measured["eligible"] and not all(verdict.values()))):
        raise ValueError("invalid joint restoration measurement")
    if not verdict["repairs_kept"]:
        return "repair_reversed"
    if not verdict["floors_kept"]:
        return "below_floor"
    return "measured_eligible" if measured["eligible"] else "other_protection_failed"


def restoration_summary(history, rows):
    """Describe the joint trigger window up to its single permitted attempt."""
    outcome = restoration_outcome(history)
    repair = [i for i, row in enumerate(rows) if row["repair"]]
    protected = [i for i, row in enumerate(rows) if not row["repair"]]
    if not repair or not protected:
        raise ValueError("joint restoration requires both roles")
    reasons = Counter()
    baseline = history[0]["margins"]
    if (type(baseline) is not list or len(baseline) != len(rows)
            or any(type(x) not in (int,float) or not math.isfinite(x) for x in baseline)):
        raise ValueError("invalid parent margins")
    for step in history[2:9]:
        margins = step["margins"]
        if step["eligible"]:
            reason = "already_protected"
        elif any(margins[i] <= 0 for i in repair):
            reason = "incomplete_repairs"
        elif any(g <= 0 for g in step.get("answer_gaps", [])):
            reason = "incomplete_contrasts"
        elif any(v["lost"] for v in step["protection"].values()):
            reason = "lost_winners"
        elif all(margins[i] >= baseline[i] for i in protected):
            reason = "no_parent_deficit"
        else:
            reason = "eligible_for_correction"
        attempted = "joint_restoration" in step
        if step["step"] == 8:
            # No remaining measurement slot. Distinguish a usable final
            # state from a run that never satisfied the trigger conditions.
            if reason == "eligible_for_correction":
                reasons["budget_exhausted"] += 1
            break
        if attempted != (reason == "eligible_for_correction"):
            raise ValueError("joint trigger disagrees with history")
        reasons[reason] += 1
        if attempted:
            break
    report = dict(outcome=outcome, opportunities=dict(reasons))
    if outcome not in ("not_triggered", "forecast_rejected"):
        after, = [i for i,s in enumerate(history) if "joint_check" in s]
        def below(step):
            return {i for i in protected if history[step]["margins"][i] < baseline[i]}
        old, new = below(after - 1), below(after)
        check = history[after]["joint_check"]
        if (check["floors_kept"] != (not new)
                or check["repairs_kept"] != (
                    all(history[after]["margins"][i] > 0 for i in repair)
                    and all(g > 0 for g in history[after].get("answer_gaps", [])))):
            raise ValueError("joint check disagrees with measured margins")
        report["protected"] = dict(total=len(protected), recovered=len(old-new),
                                   still_below=len(old & new), newly_below=len(new-old))
    return report


def summarize(history, rows=None):
    """Count the earliest observed failed check per proposed step, excluding the parent."""
    if type(history) is not list or not 1 <= len(history) <= 64:
        raise ValueError("invalid step history")
    counts = Counter()
    if rows is not None:
        repairs = [i for i,row in enumerate(rows) if row["repair"] is True]
        if not repairs:
            raise ValueError("missing repair positions")
        best = joint = 0
    for i, step in enumerate(history):
        if (type(step) is not dict or type(step.get("step")) is not int or step["step"] != i
                or type(step.get("loss")) not in (int,float) or not math.isfinite(step["loss"])
                or type(step.get("eligible")) is not bool):
            raise ValueError("invalid step")
        if i == 0:
            continue
        if rows is not None:
            margins = step["margins"]
            if (type(margins) is not list or len(margins)!=len(rows)
                    or any(type(x) not in (int,float) or not math.isfinite(x) for x in margins)):
                raise ValueError("invalid margin evidence")
            wins = sum(margins[j] > 0 for j in repairs)
            best = max(best,wins)
            joint += int(wins == len(repairs))
        if step["loss"] < history[0]["loss"]:
            counts["improved_loss"] += 1
        joint_check = step.get("joint_check")
        if joint_check is not None and (
            type(joint_check) is not dict or set(joint_check) != {"repairs_kept", "floors_kept"}
            or any(type(v) is not bool for v in joint_check.values())
            or (step["eligible"] and not all(joint_check.values()))
        ):
            raise ValueError("invalid joint correction check")
        if not step["eligible"]:
            votes = step["protection"]
            if type(votes) is not dict or any(type(v["passed"]) is not bool for v in votes.values()):
                raise ValueError("invalid votes")
            failed = [v for v in votes.values() if not v["passed"]]
            if any(type(v["lost"]) is not int or v["lost"] < 0 for v in failed):
                raise ValueError("invalid loss count")
            reason = ("interaction" if not failed else
                      "guard_winner" if any(v["lost"] for v in failed) else "guard_margin")
            if joint_check and not all(joint_check.values()):
                reason = "joint_floor" if joint_check["repairs_kept"] else "joint_repair"
        elif "native_preflight" in step and step["native_preflight"]["feasible"] is False:
            check = step["native_preflight"]
            reason = "native_response" if check["protected"] is True else "native_guard"
            if check["protected"] and any(
                schedule.get(kind, {}).get("conversion_matched", 0)
                for schedule in check.get("schedules", {}).values()
                for kind in ("attribution", "response_attribution")
            ):
                reason = "native_conversion"
        elif "planning_window" in step and step["planning_window"]["passed"] is False:
            reason = "planning_window"
        else:
            reason = "other"
        counts[reason] += 1
    improved = counts.pop("improved_loss",0)
    result = dict(proposed=len(history)-1, improved_loss=improved, first_failure=dict(counts))
    if any("joint_restoration" in step for step in history):
        result["joint_restoration"] = restoration_outcome(history)
    if rows is not None:
        result.update(repair_positions=len(repairs), best_positive_margins=best,
                      all_repairs_positive_steps=joint)
    return result


def diagnostic(path, rows=None, *, restore_confidence=False):
    """Missing or malformed diagnostics must never turn rejection into a retry."""
    try:
        with path.open("rb") as stream:
            data = stream.read(1048577)
        if len(data) <= 1048576:
            history = json.loads(data)["history"]
            result = summarize(history, rows)
            if restore_confidence:
                result["restoration"] = restoration_summary(history, rows)
                if any("feedback" in step for step in history):
                    from .recovery_evidence import feedback_counts
                    result["feedback"] = feedback_counts(history, rows)
            return result
    except (OSError, ValueError, KeyError, IndexError, AttributeError, TypeError, OverflowError, RecursionError):
        pass
    return None
