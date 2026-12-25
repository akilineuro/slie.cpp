"""Recount a completed synthetic trial. This report has no staging authority."""
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.down_qualification import BASE, SCOPE, BANKS, TRAIN, bit_truth, semantic_hit, metrics, evidence, hit, prompt, Evidence


def scorer(data):
    version = data.get("scorer","simple-v1")
    if version=="simple-v1":
        return hit
    if version=="bits-v2":
        return semantic_hit
    raise ValueError("unknown scoring version")


def audit(data, banks=BANKS, repairs=TRAIN):
    tasks = sum(banks.values(), [])
    judge = scorer(data)
    saved = Evidence(**data["evidence"])
    if (saved.parent!=BASE or saved.scope!=SCOPE or not re.fullmatch("[a-f0-9]{64}",saved.digest)
            or saved.digest==BASE or type(saved.peak_bytes) is not int or saved.peak_bytes<=0):
        raise ValueError("invalid identity or peak measurement")
    for key in ("before", "after", "shadow"):
        rows = data[key]
        if set(rows) != set(map(prompt,tasks)):
            raise ValueError("incomplete task coverage")
        for record in rows.values():
            if not bytes.fromhex(record["raw"]) or not 0 < record["first_ms"] < math.inf:
                raise ValueError("missing trace")
            if key!="shadow" and (type(record["tokens"]) is not int or record["tokens"]<=0
                                   or not 0<=record["nll"]<math.inf):
                raise ValueError("invalid loss")
    before,after = data["before"],data["after"]
    groups,e = evidence(saved,before,after,data["shadow"],saved.peak_bytes,banks,repairs,judge=judge)
    recalculated = asdict(e)
    # These values are reported by the original process, not reproducible from token traces.
    recalculated["expires"] = saved.expires
    if groups!=data["results"] or recalculated!=data["evidence"]:
        raise ValueError("summary does not match raw observations")
    checks = dict(training=e.repaired_cases>0 and not e.training_losses,
                  primary=e.net_wins>0 and not e.held_out_losses and e.nll_gain>=.01,
                  confirmation=e.confirmation_passed,
                  retention=not e.lost_cases and e.retention_nll_increase<=.02,
                  replay=e.shadow_passed, first_token=e.p95_ms<=2000, memory=e.peak_bytes<=4<<30)
    expected = "eligible for review" if all(checks.values()) else "rejected"
    if data["decision"]!=expected:
        raise ValueError("decision mismatch")
    changes = []
    for task in tasks:
        a,b = before[prompt(task)],after[prompt(task)]
        if judge(task,a)!=judge(task,b):
            changes.append(dict(name=task[1],description=task[4],gained=judge(task,b),
                                before=bytes.fromhex(a["raw"]).decode(errors="replace"),
                                after=bytes.fromhex(b["raw"]).decode(errors="replace")))
    return dict(checks=checks, changes=changes, decision=expected)


def bit_outcomes(tasks, rows):
    """Classify by behavior over the oracle domain. Preserve unsupported misses."""
    counts = dict.fromkeys(("&", "|", "^", "other"), 0)
    for task in tasks:
        record = rows[prompt(task)]
        behavior = next((op for op in ("&","|","^") if semantic_hit((op,*task[1:]),record)), "other")
        counts[behavior] += 1
    return counts


def audit_pair(single, multiple):
    from experiments.down_paired import BANKS as paired, REPAIRS, verify_failures
    return compare(single,multiple,paired,REPAIRS,verify_failures,"single","multiple",1)


def audit_span(operator,span):
    from experiments.down_span import BANKS as banks, REPAIRS, verify
    return compare(operator,span,banks,REPAIRS,verify,"operator","span",len(REPAIRS))


def audit_replay(matched,verified):
    from experiments.down_replay import BANKS as banks, REPAIRS, DEVELOPMENT, VERIFIED, span, verify
    report = compare(matched,verified,banks,REPAIRS,verify,"matched","verified",len(REPAIRS),DEVELOPMENT)
    base = matched["before"]
    groups = dict(repairs=REPAIRS, matched_examples=span.REPLAY, verified_examples=VERIFIED,
                  correct_controls=[t for t in banks["retention"] if scorer(matched)(t,base[prompt(t)])],
                  and_controls=[t for t in banks["retention"] if t[0]=="&"],
                  other_controls=[t for t in banks["retention"] if t[0]!="&"])
    report["extra_bit_hits"] = {
        name: [t[1] for t in sum(banks.values(),[]) if not hit(t,rows[prompt(t)])
               and bit_truth(t,rows[prompt(t)]) is True]
        for name,rows in (("base",base),("matched",matched["after"]),("verified",verified["after"]))}
    report["bit_review"] = {
        name: {key:metrics(tasks,base,data["after"],judge=semantic_hit) for key,tasks in banks.items()}
        for name,data in (("matched",matched),("verified",verified))}
    report["subgroups"] = {
        name: {key:metrics(tasks,base,data["after"],judge=scorer(data)) if tasks else None for key,tasks in groups.items()}
        for name,data in (("matched",matched),("verified",verified))}
    return report


def audit_mixed(simple,mixed):
    from experiments.down_mixed import BANKS as banks, REPAIRS, DEVELOPMENT, NESTED, VERIFIED, verify
    report = compare(simple,mixed,banks,REPAIRS,verify,"simple","mixed",len(REPAIRS),DEVELOPMENT)
    return audit_paths(report,(("simple",simple,10),("mixed",mixed,25)),NESTED,VERIFIED)


def audit_combined(expressions,combined):
    from experiments.down_combined import (BANKS as banks, REPAIRS, DEVELOPMENT, OPERATORS,
                                          NESTED, VERIFIED, verify, mixed)
    report = compare(expressions,combined,banks,REPAIRS,verify,"expressions","combined",
                     len(mixed.REPAIRS),DEVELOPMENT)
    for name,data,total in (("expressions",expressions,10),("combined",combined,14)):
        if type(data.get("targets")) is not int or data["targets"]!=total:
            raise ValueError("unexpected supervision budget")
        for group,tasks in (("expressions",mixed.REPAIRS),("operators",OPERATORS),
                            ("fresh",banks["primary"]+banks["confirmation"])):
            report[name][group] = metrics(tasks,data["before"],data["after"],judge=semantic_hit)
    return audit_paths(report,(("expressions",expressions,25),("combined",combined,25)),NESTED,VERIFIED)


def audit_union(and_only,and_or):
    from experiments.down_union import (BANKS, REPAIRS, DEVELOPMENT, NESTED, VERIFIED, UNIONS,
                                        INTERSECTIONS, OR_CONTROLS, ARITHMETIC, verify)
    report = compare(and_only,and_or,BANKS,REPAIRS,verify,"and_only","and_or",len(REPAIRS),DEVELOPMENT)
    for name,data in (("and_only",and_only),("and_or",and_or)):
        if type(data.get("targets")) is not int or data["targets"]!=14:
            raise ValueError("unexpected supervision budget")
        for group,tasks in (("or_development",UNIONS),("and_controls",INTERSECTIONS),
                            ("or_controls",OR_CONTROLS),("arithmetic",ARITHMETIC),
                            ("fresh",BANKS["primary"]+BANKS["confirmation"])):
            report[name][group] = metrics(tasks,data["before"],data["after"],judge=semantic_hit)
        report[name]["preserved_or_paths"] = [t[1] for t in UNIONS if all(
            data["before"][prompt(t)][key]==data["after"][prompt(t)][key] for key in ("generated","raw"))]
    for name,rows in (("base",and_only["before"]),("and_only",and_only["after"]),("and_or",and_or["after"])):
        xor = BANKS["primary"][:3]+BANKS["confirmation"][:3]
        report.setdefault("correct_triplets",{})[name] = [
            x[1] for x,a,o in zip(xor,INTERSECTIONS,OR_CONTROLS,strict=True)
            if all(semantic_hit(t,rows[prompt(t)]) for t in (x,a,o))]
    return audit_paths(report,(("and_only",and_only,25),("and_or",and_or,44)),NESTED,VERIFIED)


def audit_contrast(unpaired,contrast):
    from experiments import down_contrast as trial
    return audit_triples(trial,("unpaired",unpaired,14,44),("contrast",contrast,16,64),
                         trial.OBSERVED+trial.GUARDS)


def audit_balanced(xor_only,balanced):
    from experiments import down_balanced as trial
    if xor_only["evidence"]["digest"]!="77d01c3c1513c5539bded6b1d737ed56021b25addf0374d03e1287b81f5a1b16":
        raise ValueError("XOR reference changed")
    return audit_triples(trial,("xor_only",xor_only,16,64),("balanced",balanced,30,64),trial.OBSERVED)


def audit_alternative(conditional,alternative):
    from experiments import down_alternative as trial
    report = audit_triples(trial,("conditional",conditional,31,64),("alternative",alternative,31,75),
                           trial.OBSERVED+trial.GUARDS,auxiliary=1)
    key = prompt(trial.PACKET)
    for name,data in (("conditional",conditional),("alternative",alternative)):
        original = data["before"][key]
        answer = data["after"][key]
        if (original["tokens"]!=4 or original["predictions"][1]!=760
                or original["generated"]!=trial.PACKET_IDS):
            raise ValueError("unverified conditional failure")
        report[name]["packet"] = dict(correct=semantic_hit(trial.PACKET,answer),
            same_path=all(original[k]==answer[k] for k in ("raw","generated")),
            operator_correct=answer["predictions"][1]==609,
            operator_nll_gain=original["losses"][1]-answer["losses"][1])
    return report


def audit_centered(matched,centered):
    from experiments import down_centered as trial
    if matched.get("center_triples") is not False or centered.get("center_triples") is not True:
        raise ValueError("unexpected centering configuration")
    return audit_matched(trial,"matched_ops",matched,"centered",centered)


def audit_assignment(plain,assignment):
    from experiments import down_assignment as trial
    return audit_fixed(trial,"plain",plain,"assignment",assignment)


def audit_margin(assignment,margin):
    from experiments import down_margin as trial
    return audit_fixed(trial,"assignment",assignment,"margin",margin)


def audit_divergence(operators,divergence):
    from experiments import down_divergence as trial
    check_divergence_settings(operators,divergence)
    return audit_fixed(trial,"operators",operators,"divergence",divergence,extra_labels=3)


def audit_generated(paths,generated):
    from experiments import down_generated as trial
    check_divergence_settings(paths,generated)
    return audit_fixed(trial,"paths",paths,"generated",generated,targets=27,protected=(121,121))


def audit_alternative_paths(existing,paths):
    from experiments import down_paths as trial
    check_divergence_settings(existing,paths)
    return audit_fixed(trial,"existing",existing,"paths",paths,targets=27,protected=(75,121))


def check_divergence_settings(*runs):
    for run in runs:
        if (run.get("fixed_norm") is not True or type(run.get("training_threads")) is not int
                or run["training_threads"]!=4):
            raise ValueError("wrong divergence training settings")


def audit_fixed(trial,first,a,second,b,*,extra_labels=0,targets=24,protected=(75,75)):
    for run in (a,b):
        norm = run.get("update_norm")
        if (run.get("center_triples") is not False or type(norm) is not float or not abs(norm-.1)<=1e-7):
            raise ValueError("unmatched comparison size or objective")
    return audit_matched(trial,first,a,second,b,extra_labels=extra_labels,targets=targets,protected=protected)


def audit_matched(trial,first,matched,second,centered,*,extra_labels=0,targets=24,protected=(75,75)):
    report = audit_triples(trial,(first,matched,targets,protected[0]),(second,centered,targets+extra_labels,protected[1]),
                           trial.OBSERVED,auxiliary=targets-len(trial.REPAIRS),extra_labels=extra_labels)
    for label,data in ((first,matched),(second,centered)):
        for key,tasks in (("supervised_ops",trial.MATCHED),
                          ("fresh_bits",[t for g in trial.TRIPLES for t in g]),
                          ("arithmetic",trial.ARITHMETIC)):
            report[label][key] = metrics(tasks,data["before"],data["after"],judge=semantic_hit)
    # Independent diagnostics cannot add release credit for a different grammar.
    report["witnesses"] = {}
    for label,rows in (("base",matched["before"]),(first,matched["after"]),(second,centered["after"])):
        records = {}
        for split,tasks in (("matched",trial.MATCHED),("evaluation",[t for g in trial.TRIPLES for t in g])):
            selections = []
            for t in tasks:
                answer = rows[prompt(t)]
                verdict = trial.check(t,bytes.fromhex(answer["raw"]))
                selections.append(dict(name=t[1],operator=t[0],credited=semantic_hit(t,answer),**asdict(verdict)))
            records[split] = selections
        report["witnesses"][label] = records
    return report


def audit_triples(trial,left,right,observed,*,auxiliary=0,extra_labels=0):
    first,a,_,_ = left
    second,b,_,_ = right
    report = compare(a,b,trial.BANKS,trial.REPAIRS,trial.verify,first,second,
                     len(trial.REPAIRS)-(0 if auxiliary else len(trial.EXTRA)),trial.DEVELOPMENT,auxiliary=auxiliary,extra_labels=extra_labels)
    for name,data,targets,_ in (left,right):
        if (data.get("shared_scores") is not True or type(data.get("targets")) is not int
                or data["targets"]!=targets):
            raise ValueError("wrong contrast scoring or training budget")
        for label in ("before","after"):
            for row in data[label].values():
                losses,predictions = row["losses"],row["predictions"]
                if (len(losses)!=row["tokens"] or len(predictions)!=row["tokens"]
                        or any(type(t) is not int or not 0<=t<2**32 for t in predictions)
                        or any(type(x) not in (int,float) or not 0<=x<math.inf for x in losses)
                        or math.fsum(losses)/len(losses)!=row["nll"]):
                    raise ValueError("inconsistent token details")
        for label,tasks in (("new_repairs",trial.EXTRA),("new_controls",trial.GUARDS),
                            ("fresh",trial.BANKS["primary"]+trial.BANKS["confirmation"]),
                            ("and_controls",[a for _,a,_ in trial.TRIPLES]),("or_controls",[o for _,_,o in trial.TRIPLES])):
            report[name][label] = metrics(tasks,data["before"],data["after"],judge=semantic_hit)
        report[name]["exact_paths"] = [t[1] for t in observed if all(
            data["before"][prompt(t)][k]==data["after"][prompt(t)][k] for k in ("raw","generated"))]
    for name,rows in (("base",a["before"]),(first,a["after"]),(second,b["after"])):
        report.setdefault("correct_triplets",{})[name] = [
            group[0][1] for group in trial.TRIPLES if all(semantic_hit(t,rows[prompt(t)]) for t in group)]
    return audit_paths(report,[(name,data,n) for name,data,_,n in (left,right)],trial.NESTED,trial.VERIFIED)


def audit_paths(report,runs,nested,verified):
    key = prompt(nested)
    origin = runs[0][1]["before"][key]
    for name,data,count in runs:
        if (data.get("compact") is not True or data.get("protected")!=count
                or scorer(data) is not semantic_hit):
            raise ValueError("wrong replay configuration")
        for group in ("before","repeat","after","shadow"):
            for row in data[group].values():
                ids = row["generated"]
                if (type(ids) is not list or not 1<=len(ids)<=16
                        or any(type(i) is not int or not 0<=i<2**32 for i in ids)):
                    raise ValueError("invalid synthetic token trace")
        for p,row in data["repeat"].items():
            if row["generated"]!=data["before"][p]["generated"]:
                raise ValueError("inconsistent repeated token IDs")
        answer = data["after"][key]
        report[name]["nested"] = dict(correct=semantic_hit(nested,answer),
            same_bytes=answer["raw"]==origin["raw"],same_tokens=answer["generated"]==origin["generated"])
        report[name]["shadow_token_matches"] = sum(row["generated"]==data["shadow"][p]["generated"]
                                                    for p,row in data["after"].items())
        report[name]["simple_controls"] = metrics(verified,data["before"],data["after"],judge=semantic_hit)
    return report


def compare(single,multiple,paired,repairs,verify,first,second,n,repeated=None,*,auxiliary=0,extra_labels=0):
    if (scorer(single) is not scorer(multiple) or single["before"] != multiple["before"] or single["repeat"] != multiple["repeat"]
            or set(single["repeat"]) != set(map(prompt,repairs if repeated is None else repeated))
            or single["evidence"]["digest"] == multiple["evidence"]["digest"]):
        raise ValueError("unmatched comparison")
    report = {}
    for name,data,count in ((first,single,n), (second,multiple,len(repairs))):
        if (type(data.get("supervised")) is not int or data["supervised"] != count+auxiliary+(extra_labels if name==second else 0)
                or not 0 < data["fit_seconds"] < math.inf):
            raise ValueError("invalid fit record")
        report[name] = audit(data,paired,repairs[:count])
        verify(data["before"],data["repeat"])
    report[f"{second}_vs_{first}"] = {
        name: metrics(tasks,single["after"],multiple["after"],judge=scorer(single)) for name,tasks in paired.items()}
    xor = paired["primary"] + paired["confirmation"]
    controls = [task for task in paired["retention"] if task[0]=="&"]
    runs = (("base",single["before"]),(first,single["after"]),(second,multiple["after"]))
    report["operator_counts"] = {
        name: dict(xor_tasks=bit_outcomes(xor,rows), and_tasks=bit_outcomes(controls,rows))
        for name,rows in runs}
    # A local operator label follows a specific operand. Check if free decoding reached it.
    report["xor_first_operand"] = {
        name: [t[1] for t in xor if bytes.fromhex(rows[prompt(t)]["raw"]).startswith(
            (" "+t[2]+" ").encode())]
        for name,rows in runs}
    report["repair_first_operand"] = {
        name: [t[1] for t in repairs if bytes.fromhex(rows[prompt(t)]["raw"]).startswith(
            (" "+t[2]+" ").encode())]
        for name,rows in runs}
    return report


if __name__=="__main__":
    path = Path(sys.argv[1])
    if path.is_dir():
        if (path/"generated.json").exists():
            result = audit_generated(*(json.loads((path/name).read_text()) for name in ("paths.json","generated.json")))
        elif (path/"paths.json").exists():
            result = audit_alternative_paths(*(json.loads((path/name).read_text()) for name in ("existing.json","paths.json")))
        elif (path/"divergence.json").exists():
            result = audit_divergence(*(json.loads((path/name).read_text()) for name in ("operators.json","divergence.json")))
        elif (path/"margin.json").exists():
            result = audit_margin(*(json.loads((path/name).read_text()) for name in ("assignment.json","margin.json")))
        elif (path/"assignment.json").exists():
            result = audit_assignment(*(json.loads((path/name).read_text()) for name in ("plain.json","assignment.json")))
        elif (path/"matched_ops.json").exists():
            result = audit_centered(*(json.loads((path/name).read_text()) for name in ("matched_ops.json","centered.json")))
        elif (path/"conditional.json").exists():
            result = audit_alternative(*(json.loads((path/name).read_text()) for name in ("conditional.json","alternative.json")))
        elif (path/"xor_only.json").exists():
            result = audit_balanced(*(json.loads((path/name).read_text()) for name in ("xor_only.json","balanced.json")))
        elif (path/"unpaired.json").exists():
            result = audit_contrast(*(json.loads((path/name).read_text()) for name in ("unpaired.json","contrast.json")))
        elif (path/"and_only.json").exists():
            result = audit_union(*(json.loads((path/name).read_text()) for name in ("and_only.json","and_or.json")))
        elif (path/"expressions.json").exists():
            result = audit_combined(*(json.loads((path/name).read_text()) for name in ("expressions.json","combined.json")))
        elif (path/"simple.json").exists():
            result = audit_mixed(*(json.loads((path/name).read_text()) for name in ("simple.json","mixed.json")))
        elif (path/"matched.json").exists():
            result = audit_replay(*(json.loads((path/name).read_text()) for name in ("matched.json","verified.json")))
        elif (path/"operator.json").exists():
            result = audit_span(*(json.loads((path/name).read_text()) for name in ("operator.json","span.json")))
        else:
            result = audit_pair(*(json.loads((path/name).read_text()) for name in ("single.json","multiple.json")))
    else:
        result = audit(json.loads(path.read_text()))
    print(json.dumps(result,indent=2))
