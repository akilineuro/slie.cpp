"""Offline CPU projection scoring from sparse deltas. No model or delta files written."""

import math
import re
import struct

from .guard_audit import scores, compare_groups


def encode(masks, deltas):
    """Pack FP32 edit bits in ascending GGML storage order, including converted zeros."""
    if not masks or sum(map(len, masks.values())) != len(deltas):
        raise ValueError("invalid preview dimensions")
    lines = [str(len(masks))]
    offset = 0
    for name, indices in masks.items():
        if not re.fullmatch(r"blk\.[0-9]+\.(?:attn_(?:q|k|v|output)|ffn_(?:up|gate|down))\.weight", name):
            raise ValueError("invalid projection")
        if (not len(indices) or any(type(i) is not int or i < 0 for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError("invalid preview mask")
        packed = []
        for pos, index in enumerate(indices):
            value = float(deltas[offset+pos])
            if not math.isfinite(value):
                raise ValueError("invalid preview delta")
            bits, = struct.unpack("<I", struct.pack("<f", value))
            if bits & 0x7fffffff:
                packed.append((index,bits))
        lines.append(f"{name} {len(packed)}")
        lines.extend(f"{i} {bits}" for i,bits in sorted(packed))
        offset += len(indices)
    return "\n".join(lines)+"\n"


def responses(rows):
    """Reconstruct only explicit, contiguous verified continuations, including stops."""
    result = []
    grouped = any("response_length" in row for row in rows)
    i = 0
    while i < len(rows):
        root = rows[i]
        if "response_length" not in root:
            if root["repair"] and grouped:
                raise ValueError("ungrouped response repair")
            i += 1
            continue
        n = root["response_length"]
        if type(n) is not int or n < 2 or i+n > len(rows):
            raise ValueError("invalid response length")
        targets = []
        for j in range(i,i+n):
            row = rows[j]
            if (j != i and "response_length" in row) or row["x"] != root["x"]+targets:
                raise ValueError("broken response chain")
            targets.append(row["target"])
        result.append((root["x"], targets))
        i += n
    return result


def evaluate(model, rows, build, masks, deltas):
    """Check exactly the selected edit on both native schedules before export."""
    payload = encode(masks, deltas)
    seq = [(r["x"], [r["target"]]) for r in rows]
    complete = responses(rows)
    repairs = [i for i,r in enumerate(rows) if r["repair"]]
    guards = [i for i,r in enumerate(rows) if "guard" in r]
    replay = [i for i,r in enumerate(rows) if not r["repair"] and "guard" not in r]
    if not repairs or not (guards or replay) or set(repairs).intersection(guards):
        raise ValueError("missing or invalid preview groups")
    zero = encode(masks, [0.] * len(deltas))
    # Keep the same batch layout for all arms, including continuation rows.
    queries = seq + complete
    starts = [i for i, row in enumerate(rows) if "response_length" in row]
    repair_lines = [len(seq) + k for k, i in enumerate(starts)
                    if any(r["repair"] for r in rows[i:i + rows[i]["response_length"]])]
    schedules = {}
    for serial in (False, True):
        base = scores(model, queries, build, serial=serial)
        control = scores(model, queries, build, serial=serial, preview=zero)
        trial = scores(model, queries, build, serial=serial, preview=payload)

        def passed(bank, i):
            return all(t == w for t, w, _ in bank[i])

        def attribution(indices):
            hits = {i for i in indices if passed(trial, i)}
            prior = {i for i in hits if passed(base, i)}
            conversion = {i for i in hits - prior if passed(control, i)}
            return dict(correct=len(hits), already_correct=len(prior),
                        conversion_matched=len(conversion),
                        credited=len(hits - prior - conversion))

        credit = attribution(repairs)
        full = attribution(repair_lines)
        protected = compare_groups([rows[i] for i in guards],
                                   [base[i] for i in guards], [trial[i] for i in guards])
        changed = sum(base[i][0][1] != trial[i][0][1] for i in replay)
        schedules["serial" if serial else "batch"] = dict(
            guards=protected, replay_changes=changed, repaired=credit["credited"],
            attribution=credit, response_attribution=full,
            complete=sum(passed(trial, i) for i in range(len(seq), len(queries))),
            conversion_changes=sum(base[i][0][1] != control[i][0][1] for i in range(len(seq))),
            protected=not changed and all(g["passed"] for g in protected.values()))
    protected = all(s["protected"] for s in schedules.values())
    return dict(schedules=schedules, protected=protected, repairs=len(repairs), responses=len(complete),
                feasible=protected and all(
                    s["repaired"] == len(repairs) and s["complete"] == len(complete)
                    and s["response_attribution"]["credited"] == len(repair_lines)
                    for s in schedules.values()))


def verify_export(path, rows, build, authorize):
    """Recheck complete verified responses on the serialized candidate."""
    seq = responses(rows)
    if not seq:
        raise ValueError("missing approved response groups")
    for serial in (False, True):
        authorize()
        traces = scores(path, seq, build, serial=serial)
        authorize()
        if not all(t==w for trace in traces for t,w,_ in trace):
            return False
    return True


def greedy_lines(model, prompts, build, *, limit=8, preview=None, authorize=None):
    """Return generated IDs and bytes through the first LF, stop token or cap."""
    import subprocess
    from .sequence_targets import pieces

    def check():
        if authorize is not None and authorize() is False:
            raise PermissionError("preview authorization revoked")

    check()
    if (type(limit) is not int or not 1<=limit<=64 or not prompts
            or len(prompts)*limit>4096 or any(not x for x in prompts)
            or sum(len(x)+limit-1 for x in prompts)>65536
            or any(type(t) is not int or not 0<=t<2**32 for x in prompts for t in x)):
        raise ValueError("invalid preview prompts or budget")
    rows = "".join(" ".join(map(str,x))+"\n" for x in prompts)
    args = [build/"slie","preview-ids",model,str(limit),"--q8","--line"]
    if preview is not None:
        args.append("--preview-deltas")
    output = subprocess.check_output(args,input=(preview or "")+rows,text=True)
    check()
    ids = [tuple(map(int,line.split())) for line in output.splitlines()]
    if len(ids)!=len(prompts) or any(not 1<=len(row)<=limit for row in ids):
        raise ValueError("incomplete preview")
    table = pieces(model,build,{t for row in ids for t in row})
    check()
    result = []
    for row in ids:
        raw = bytearray()
        stopped = False
        for token in row:
            if stopped:
                raise ValueError("tokens after preview stop")
            eos,piece = table[token]
            if not eos:
                raw.extend(piece)
            stopped = eos or b"\n" in piece
        if len(raw)>65536 or (not stopped and len(row)!=limit):
            raise ValueError("invalid preview termination")
        result.append(dict(ids=row,raw=bytes(raw),stopped=stopped))
    return result
