"""Audit repeated decode-time CPU prompt budgets on a single approved release."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.replica_window import (ROOT, FRESH, COUNT, WIDTH, TIMEOUT, banks,
                                         workload, probe_tasks)
from experiments.audit_replica_window import audit, check_dispatch, matched_clients, read
from experiments.contract_probe import batch_encode


def normalize(raw,previous,digest):
    """Keep raw cumulative measurements intact. Replay each renewed window from zero."""
    data = deepcopy(raw)
    base,end = data["baseline"],data["stats"]
    if (base["version"]!=digest or base["quality_pending"] or base["quality_budget_used"]
            or base["rollbacks"] or base["quality_failed"] or len(base["workers"])!=2
            or base["quality_passed"]!=(previous["quality_passed"] if previous else 0)+2):
        raise ValueError("missing fresh verification")
    counters = ("quality_eligible","quality_diverted")
    for k in counters:
        if base[k]!=(previous[k] if previous else 0):
            raise ValueError("traffic between trials")
        end[k] -= base[k]
    offset = base["quality_passed"]-2
    end["quality_passed"] -= offset
    for r in data["rounds"]:
        r["passes"] -= offset
        r["diverted"] -= base["quality_diverted"]
    for j,(b,w) in enumerate(zip(base["workers"],end["workers"],strict=True)):
        if any(b[k] for k in ("active","queued","reserved","resident","quality_pending")):
            raise ValueError("nonempty start")
        if previous and b["processed"]<=previous["workers"][j]["processed"]:
            raise ValueError("missing verification work")
        for k in ("worker_quality_eligible","worker_quality_diverted"):
            if b[k]!=(previous["workers"][j][k] if previous else 0):
                raise ValueError("worker counter discontinuity")
            w[k] -= b[k]
        w["processed"] -= b["processed"]
    return data


def position_counts(data,public_lengths,probe_lengths):
    """Subtract one native position per decoding sequence on CPU (12 slots, 64 rows)."""
    cap = data["budget"]
    result = []
    for j,samples in enumerate(data["samples"]):
        start = data["baseline"]["workers"][j]["processed"]
        previous = start
        clients = [row for row in data["clients"] if row["worker"]==j]
        prompts = sum(public_lengths[row["name"]] for row in clients)
        seen = set()
        charged = 0
        mixed = []
        private = {}
        for step,(r,s) in enumerate(zip(data["rounds"],samples,strict=True)):
            decoders = sum(c["times"][0]<r["ms"]<=c["times"][-1] for c in clients)
            for key,index,pending in s["probes"]:
                if key not in seen:
                    seen.add(key)
                    private[key] = probe_lengths[index]
                    prompts += probe_lengths[index]
                decoders += not pending
            current = r["processed"][j]
            positions = current-previous-decoders
            if (type(current)!=int or positions<0 or current-previous>64
                    or (decoders and cap and positions>cap)):
                raise ValueError("invalid native position count")
            if decoders and positions:
                mixed.append(positions)
            charged += positions
            # A prompt supplying its first token has consumed all positions.
            # Each unfinished prompt still needs at least one position.
            arrived = [c for c in clients if c["step"]<=step]
            incomplete = [c for c in arrived if c["times"][0]>r["ms"]]
            next_pending = ({key for key,_,pending in samples[step+1]["probes"]
                             if pending and key in private} if step+1<len(samples) else set())
            available = sum(public_lengths[c["name"]] for c in arrived)+sum(private.values())
            done = available-sum(public_lengths[c["name"]] for c in incomplete)
            done -= sum(private[k] for k in next_pending)
            if not done<=charged<=available-len(incomplete)-len(next_pending):
                raise ValueError("work disagrees with prompt completion")
            previous = current
        if charged!=prompts or previous-start!=data["stats"]["workers"][j]["processed"]:
            raise ValueError("unaccounted native work")
        result.append(dict(prompts=charged,mixed_ticks=len(mixed),peak=max(mixed,default=0),
                           at_cap=mixed.count(cap) if cap else 0))
    return result


def compare(folder):
    groups = banks(FRESH)
    plan = read(folder,"protocol")
    budgets = read(folder,"budgets")
    model = ROOT/"models/qwen.gguf"
    with model.open("rb") as stream:
        checkpoint = hashlib.file_digest(stream,"sha256").hexdigest()
    if (not budgets or any(type(v)!=int or not 0<=v<=64 for v in budgets)
            or plan["model"]!=checkpoint or plan["batch"]!=9 or plan["prefill"]!=3
            or plan["pace"]!=0 or not plan["at_dispatch"] or plan["count"]!=COUNT
            or plan["limit"]!=COUNT or plan["width"]!=WIDTH or plan["timeout_ms"]!=TIMEOUT
            or plan["workload"]!=[[list(x) for x in order] for order in workload(groups)]
            or plan["probes"]!=[t.prompt for t in probe_tasks()]):
        raise ValueError("unexpected trial plan")
    blob = (folder/"local.slie").read_bytes()
    digest = hashlib.sha256(blob[:-32]).digest()
    if digest!=blob[-32:]:
        raise ValueError("damaged adapter")
    texts = {t.name:t.prompt for group in groups.values() for t in group}
    tokens = batch_encode(ROOT/"build",model,[*texts.values(),*plan["probes"]])
    lengths = {name:len(tokens[p]) for name,p in texts.items()}
    probe_lengths = [len(tokens[p]) for p in plan["probes"]]
    previous = None
    arms,clients = [],[]
    for i,budget in enumerate(budgets):
        raw = read(folder/f"run-{i}","traffic")
        if raw["budget"]!=budget:
            raise ValueError("budget order mismatch")
        data = normalize(raw,previous,digest.hex())
        previous = raw["stats"]
        result = audit(folder,COUNT,digest.hex(),groups,data=data)
        result["dispatch"] = check_dispatch(data,9,3,len(probe_lengths),True)
        result["positions"] = position_counts(data,lengths,probe_lengths)
        arms.append(dict(budget=budget,**result))
        clients.append(data["clients"])
    for arm,matched in zip(arms,matched_clients(clients),strict=True):
        arm["same_route"] = matched
    return dict(digest=digest.hex(),arms=arms)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    print(json.dumps(compare(parser.parse_args().folder),indent=2))
