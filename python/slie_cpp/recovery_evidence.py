"""Aggregate bounded displacement records without exposing tokens or gradients."""
import math


def recovery_summary(history, rows):
    """Reconcile requested directions with measured ordinary and fallback steps."""
    if not 1 <= len(history) <= 9 or any(s["step"] != i for i,s in enumerate(history)):
        raise ValueError("unexpected fit history")
    repairs = [i for i,row in enumerate(rows) if row["repair"]]
    if not repairs:
        raise ValueError("no repair decisions")
    reasons = []
    if len(history) < 3 or not history[1].get("restoration", {}).get("applied"):
        reasons.append("no_early_correction")
    else:
        if all(history[2]["margins"][i] > 0 for i in repairs):
            reasons.append("repairs_already_winning")
        if any(v["lost"] for v in history[2]["protection"].values()):
            reasons.append("winner_loss")
    radius = None
    measured = []
    clipped = []
    balanced, joint = [], []
    for i, step in enumerate(history):
        # Failed joint measurements resume the direction saved one step earlier.
        fallback = "joint_check" in step and not step.get("selectable", step.get("eligible"))
        expected = not reasons and 2 <= i < len(history)-1 and not fallback
        if ("recovery" in step) != expected:
            raise ValueError("unexpected recovery record")
        if not expected:
            continue
        record = step["recovery"]
        r, length, fraction = (record[k] for k in ("radius","requested","fraction"))
        if (any(type(v) not in (int,float) or not math.isfinite(v) for v in (r,length,fraction))
                or r <= 0 or length < 0 or not 0 < fraction <= 1
                or (radius is not None and r != radius)
                or not math.isclose(fraction, r/length if length > r else 1., rel_tol=1e-12)):
            raise ValueError("invalid recovery displacement")
        radius = r
        j = i + 1
        if step.get("joint_restoration", {}).get("applied"):
            if history[j].get("selectable", history[j].get("eligible")) or j == len(history)-1:
                continue
            j += 1
        lead = step.get("lead_balance")
        if lead is not None and lead["applied"]:
            lo, hi, mid = (lead[k] for k in ("lower","upper","fraction"))
            if (any(type(v) not in (int,float) for v in (lo,hi,mid))
                    or not 0 <= lo < mid < hi <= 1 or not math.isclose(mid,(lo+hi)/2)):
                raise ValueError("invalid lead interval")
            balanced.append(j)
            if all(history[j]["margins"][k] > 0 for k in repairs):
                joint.append(j)
        measured.append(j)
        if fraction < 1:
            clipped.append(j)
    return dict(balanced=balanced, joint_after_balance=joint, inactive=reasons, radius=radius, measured=measured, clipped=clipped,
                winner_losses=sum(v["lost"] for j in measured
                                  for v in history[j]["protection"].values()))


def feedback_counts(history, rows):
    """Count only consumed feedback proposals. No scores or sample IDs leave the fit."""
    repairs = [i for i,r in enumerate(rows) if r["repair"]]
    checked = adjusted = joint = 0
    for i, step in enumerate(history):
        if "feedback" not in step:
            continue
        record = step["feedback"]
        if (len(repairs) < 2 or not 3 <= i < min(8,len(history)-1)
                or type(record) is not dict or type(record.get("applied")) is not bool
                or "recovery" not in step or "joint_check" in step
                or history[i-1].get("lead_balance",{}).get("applied") is not True
                or "joint_restoration" in history[i-1]
                or all(step["margins"][k] > 0 for k in repairs)):
            raise ValueError("inconsistent feedback sequence")
        checked += 1
        if not record["applied"]:
            continue
        fraction, forecast = record["fraction"], record["predicted_min"]
        if (type(fraction) not in (float,int) or not 0 < fraction < 1
                or type(forecast) not in (float,int) or not math.isfinite(forecast)
                or forecast <= 0 or "lead_balance" in step or "joint_restoration" in step):
            raise ValueError("inconsistent feedback proposal")
        adjusted += 1
        joint += int(all(history[i+1]["margins"][k] > 0 for k in repairs))
    return dict(checked=checked, adjusted=adjusted, joint=joint)
