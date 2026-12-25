"""Bounded local snapshots from an independent experiment. Never forward arbitrary strings."""
import json
import math
import os
import re
import stat

LIMIT = 65536


def count(n):
    if type(n) is not int or not 0 <= n <= 2**53-1:
        raise ValueError("invalid count")
    return n


def measurement(n):
    if type(n) not in (int, float) or not math.isfinite(n) or n < 0:
        raise ValueError("invalid measurement")
    return n


def candidate(row):
    out = {}
    if row.get("variant") in ("repeat","varied","plain","paired","opening","continuation","distilled","first","later","prefix"):
        out["variant"] = row["variant"]
    if "seed" in row:
        out["seed"] = count(row["seed"])
        if out["seed"] > 0xffffffff:
            raise ValueError("invalid training seed")
    for key in ("adapter", "parent"):
        if not re.fullmatch("[a-f0-9]{64}", row[key]):
            raise ValueError("invalid version")
        out[key] = row[key]
    for key in ("rank", "steps", "targets", "protected"):
        out[key] = count(row[key])
    for key in ("initial", "final", "seconds"):
        out[key] = measurement(row[key])
    if row["gate"] is not None and type(row["gate"]) is not bool:
        raise ValueError("invalid decision")
    out["gate"] = row["gate"]
    out["panels"] = {}
    for key in ("training", "alternate", "restated_test", "held", "secondary", "cross", "fresh", "retention",
                "scope_train", "scope_train_guided", "scope_free", "scope_guided"):
        if key not in row["panels"]:
            continue
        panel = row["panels"][key]
        total, before, gains, losses = (count(panel[k]) for k in ("total","before","gains","losses"))
        if not total or losses > before or before + gains > total:
            raise ValueError("inconsistent counts")
        out["panels"][key] = dict(total=total, before=before, gains=gains, losses=losses)
        if key.startswith("scope_"):
            counts = {k:count(panel[k]) for k in ("parent_both","whole","term","both","swaps","unsupported")}
            half = total//2
            passed = before+gains-losses
            if (total%2 or not max(0,before-half)<=counts["parent_both"]<=before//2 or
                    counts["whole"]+counts["term"]!=passed or
                    not max(0,passed-half)<=counts["both"]<=min(counts["whole"],counts["term"]) or
                    passed+counts["swaps"]+counts["unsupported"]>total):
                raise ValueError("inconsistent scope outcomes")
            out["panels"][key].update(counts)
    if out["gate"] is not None and not out["panels"]:
        raise ValueError("missing results")
    if "corrections" in row:
        info = row["corrections"]
        fields = ("sum","difference","one_add","one_sub","decisions","repaired")
        stats = {key:count(info[key]) for key in fields}
        total = sum(stats[k] for k in fields[:4])
        panel = out["panels"]["scope_train"]
        if (not total or total!=out["targets"] or total>panel["total"]-panel["before"]
                or stats["decisions"]>total or stats["repaired"]>min(total,panel["gains"])
                or max(stats["sum"]+stats["difference"],stats["one_add"]+stats["one_sub"])>panel["total"]//2):
            raise ValueError("inconsistent correction cohort")
        out["corrections"] = stats
    if "teacher" in row:
        scores = row["teacher"]
        clean = {key:count(scores[key]) for key in ("tokens","openings","hits","opening_hits")}
        if (not 0 < clean["openings"] <= clean["tokens"] or
                clean["opening_hits"] > clean["openings"] or
                not 0 <= clean["hits"]-clean["opening_hits"] <= clean["tokens"]-clean["openings"]):
            raise ValueError("inconsistent teacher scores")
        clean["nll"] = measurement(scores["nll"])
        clean["opening_nll"] = measurement(scores["opening_nll"])
        if clean["opening_nll"]*(clean["openings"]/clean["tokens"]) > clean["nll"]+1e-8:
            raise ValueError("inconsistent teacher loss")
        out["teacher"] = clean
    if "retry" in row:
        fresh = out["panels"]["fresh"]
        retry = {k:count(row["retry"][k]) for k in ("extra","repaired","unsupported","processed")}
        if (retry["repaired"] > min(retry["extra"],fresh["gains"]) or
                retry["extra"] + retry["unsupported"] + fresh["before"] != fresh["total"]):
            raise ValueError("inconsistent retry")
        out["retry"] = retry
    return out


def snapshot(path):
    try:
        with open(path, "rb", opener=lambda p,f: os.open(p, f | os.O_NONBLOCK | os.O_NOFOLLOW)) as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                return None
            raw = stream.read(LIMIT+1)
        if len(raw) > LIMIT:
            return None
        rows = json.loads(raw)["candidates"]
        if type(rows) is not list or not 1 <= len(rows) <= 32:
            return None
        return dict(at=info.st_mtime, candidates=[candidate(row) for row in rows])
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError, AttributeError):
        return None
