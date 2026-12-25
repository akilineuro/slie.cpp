"""Paired offline comparison. Never promote, publish or execute generated text."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.operator_memory import BANKS, TRAIN, REPLAY, Case, bank, evaluate, probes, save
from experiments.confirm_memory import CHECKS, Lambda
from experiments.operator_release import RELEASE_POLICY, release_gate

TRANSFER = {
    "functions": bank(Case, "source", "destination",
        ["modified_bitmask", "toggle_locations", "flag_state_changes", "which_bits_changed",
         "channels_that_switched", "positions_toggled", "xor_two_states", "mismatched_bits"],
        [("accumulate_pair","+"),("sum_two_counts","+"),("signed_gap","-"),("less_amount","-"),
         ("times_value","*"),("multiply_factors","*"),("shared_flags","&"),("common_set_bits","&"),
         ("bitmask_intersection","&"),("combined_flags","|"),("include_either_mask","|"),("join_bitsets","|")]),
    "expressions": bank(Lambda, "past", "present",
        ["flipped_positions", "changed_bit_indices", "bits_that_switched", "exclusive_flags",
         "positions_in_one_only", "flip_mask", "state_xor", "flag_mismatches"],
        [("arithmetic_sum","+"),("plus_pair","+"),("minus_pair","-"),("subtract_right","-"),
         ("pairwise_multiply","*"),("numeric_product","*"),("shared_bitmask","&"),("intersect_bits","&"),
         ("common_permissions","&"),("union_bitmask","|"),("all_set_flags","|"),("merge_permissions","|")])
}
ALL = {**BANKS, **CHECKS, **TRANSFER}
CASES = TRAIN+REPLAY+[c for b in ALL.values() for k in ("held_out","retention") for c in b[k]]
JOBS = {"projected": ["--epochs","24"], "margin": ["--margin-fit"]}


def protocol():
    if len({c.name for c in CASES})!=len(CASES) or len({c.prefix for c in CASES})!=len(CASES):
        raise ValueError("duplicate operator fixture")
    return dict(backend="cpu-q8-fp32", policy=RELEASE_POLICY, jobs=JOBS, transfer=list(TRANSFER),
                protected="replay and initially correct training prompts", replay=[c.name for c in REPLAY],
                required="each bank must pass independently, no candidate selection",
                cases=[dict(name=c.name,prefix=c.prefix,target=c.target) for c in CASES],
                banks={b:{s:[c.name for c in group] for s,group in splits.items()} for b,splits in ALL.items()})


def assess(base, candidate, banks=ALL):
    result = {}
    for name,bank_ in banks.items():
        rows = {k:[dict(case=c.name,base=base[c.name],candidate=candidate[c.name]) for c in group]
                for k,group in bank_.items()}
        summary, failures = release_gate(rows,bank_)
        if not summary:
            raise ValueError(failures)
        lost = [r["case"] for group in rows.values() for r in group if r["base"]["ok"] and not r["candidate"]["ok"]]
        result[name] = dict(summary=summary, failures=failures, lost=lost)
    return dict(banks=result,passed=all(not b["failures"] for b in result.values()))


def run(directory, model, build):
    save(directory/"protocol.json",protocol())
    encode,measure = probes(model,build)
    ids = {c:encode(c) for c in TRAIN+REPLAY}
    initial = {c:measure(c,ids[c]) for c in TRAIN}
    failed = [c for c in TRAIN if not initial[c]["ok"]]
    if len(failed)<RELEASE_POLICY["min_failures"]:
        raise ValueError("insufficient verified failures")
    fixed = REPLAY+[c for c in TRAIN if initial[c]["ok"]]
    payload = "".join(" ".join(map(str,ids[c]))+"\n" for c in failed+fixed).encode()
    (directory/"input.txt").write_bytes(payload)
    training,heads = {},{}
    for label,flags in JOBS.items():
        path = directory/(label+".slie")
        start = time.monotonic()
        output = subprocess.check_output([build/"slie-fit",model,path,*flags,"--protect-last",str(len(fixed))],
                                         input=payload,timeout=300)
        stats = dict(line.split("\t") for line in output.decode().splitlines())
        stats["seconds"] = time.monotonic()-start
        raw = path.read_bytes()
        if (hashlib.sha256(raw[:-32]).digest()!=raw[-32:] or raw[-32:].hex()!=stats["adapter_id"]
                or raw[88:120]!=bytes(32) or int(stats["protected_targets"])!=len(fixed)
                or not 0<=float(stats["max_protected_logit_drift"])<=1e-5):
            raise ValueError("invalid fitted artifact")
        training[label] = stats
        heads[stats["adapter_id"]] = path
        print(label,stats,flush=True)
    save(directory/"training.json",training)
    data = evaluate(CASES,encode,build,model,heads)
    rows = data["rows"]
    if any(rows["base"][c.name]!=initial[c] for c in TRAIN):
        raise ValueError("baseline mismatch")
    save(directory/"measurements.json",data)
    decisions = {k:assess(rows["base"],rows[v["adapter_id"]]) for k,v in training.items()}
    save(directory/"decisions.json",decisions)
    for label,decision in decisions.items():
        for key,b in decision["banks"].items():
            print(label,key,[(v["base"],v["candidate"]) for v in b["summary"].values()],b["lost"],b["failures"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    args = parser.parse_args()
    Path("runs").mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="margin-",dir="runs"))
    print(directory,flush=True)
    run(directory,args.model,args.build)
