"""Compare signed and rectified edits with identical factors in isolated local engines."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.operator_margin import (ALL, CASES, TRAIN, REPLAY, Case, bank, assess, evaluate,
                                         probes, protocol, save)
from experiments.operator_trial import verify
from slie_cpp import Engine
from slie_cpp.deployment import BASE


@dataclass(frozen=True)
class Method(Case):
    @property
    def prefix(self):
        return f"class PairOps:\n    def {self.name}(self, {self.left}, {self.right}):\n        return {self.left}"


@dataclass(frozen=True)
class Unpacked(Case):
    @property
    def prefix(self):
        return f"def {self.name}(pair):\n    {self.left}, {self.right} = pair\n    return {self.left}"


NEW = {
    "methods": bank(Method,"original","updated",
        ["flipped_flags","different_bit_indices","bitwise_xor_pair","toggle_indicator","changed_permissions",
         "mark_modified_bits","symmetric_mask_difference","which_bits_flipped"],
        [("sum_both","+"),("total_count","+"),("subtract_other","-"),("signed_difference","-"),
         ("multiply_values_pair","*"),("product_count","*"),("intersect_permissions","&"),
         ("mask_overlap","&"),("flags_in_common","&"),("union_of_masks","|"),("bitwise_merge","|"),("any_flags","|")]),
    "unpacked": bank(Unpacked,"a","b",
        ["toggle_bits_mask","binary_xor","flag_differences","exclusive_membership","transition_positions",
         "indices_changed_mask","changed_switches","differing_bitset"],
        [("sum_pair_values","+"),("combined_total","+"),("left_minus_right","-"),("subtract_b","-"),
         ("product_pair","*"),("multiply_components","*"),("both_flags","&"),("bitwise_intersection","&"),
         ("common_bits_only","&"),("either_mask","|"),("union_of_flags","|"),("or_together_bits","|")])
}
BANKS = {**ALL,**NEW}
TESTS = CASES+[c for b in NEW.values() for split in ("held_out","retention") for c in b[split]]
OPTIONS = {"signed":"--margin-fit","positive":"--positive-margin"}


def plan():
    if any(len({getattr(c,k) for c in TESTS})!=len(TESTS) for k in ("name","prefix")):
        raise ValueError("overlapping cases")
    config = protocol()
    config.update(jobs=OPTIONS, transfer=list(NEW), comparison="same rank-one factors, change activation only")
    config["cases"] = [dict(name=c.name,prefix=c.prefix,target=c.target) for c in TESTS]
    config["banks"] = {name:{k:[c.name for c in v] for k,v in bank_.items()} for name,bank_ in BANKS.items()}
    return config


def compare_artifacts(signed,positive):
    for raw,tag in [(signed,b"SLIEOUT1"),(positive,b"SLIEPOS1")]:
        if raw[:8]!=tag or hashlib.sha256(raw[:-32]).digest()!=raw[-32:] or raw[88:120]!=bytes(32):
            raise ValueError("invalid margin artifact")
    if signed[8:56]!=positive[8:56] or signed[88:-32]!=positive[88:-32] or signed[56:88]==positive[56:88]:
        raise ValueError("unexpected factor or recipe difference")


def serving(directory,model,backend,adapters=None,cases=TESTS):
    if adapters is None:
        training = json.loads((directory/"training.json").read_text())
        adapters = {k:(directory/(k+".slie"),training[k]["adapter_id"]) for k in OPTIONS}
    labels = ["base",*adapters]
    predictions = {label:{} for label in labels}
    with Engine(model,backend="cpu" if backend=="float" else backend,
                q8=False if backend=="float" else None,concurrency=24,queue_limit=0,kv_bytes=64<<20) as engine:
        versions = {"base":0}
        for key,(path,digest) in adapters.items():
            versions[key] = engine._stage(path,digest,BASE)
        tasks = [(c,k) for c in reversed(cases) for k in reversed(labels)]
        for start in range(0,len(tasks),24):
            jobs = {engine._submit(versions[k],c.prefix,1):(c,k) for c,k in tasks[start:start+24]}
            while jobs:
                old = engine.stats()["processed"]
                for event in engine.tick():
                    c,key = jobs.pop(event.id)
                    if not event.finish or event.generated!=1:
                        raise RuntimeError("unexpected generation length")
                    predictions[key][c.name] = event.piece.decode(errors="replace")
                if engine.stats()["processed"]<=old:
                    raise RuntimeError("stalled serving engine")
            if engine.stats()["resident"] or engine.stats()["reserved"]:
                raise RuntimeError("KV pages still in use")
    if set(adapters)!=set(OPTIONS):
        return predictions
    for c in cases:
        base,signed,positive = (predictions[k][c.name] for k in labels)
        if positive not in (base,signed) or (verify(c,base) and c.target=="^" and not verify(c,positive)):
            raise ValueError("unexpected rectified output on "+c.name)
    return predictions


def run(directory,model,build):
    save(directory/"protocol.json",plan())
    encode,measure = probes(model,build)
    ids = {c:encode(c) for c in TRAIN+REPLAY}
    failed = [c for c in TRAIN if not measure(c,ids[c])["ok"]]
    fixed = REPLAY+[c for c in TRAIN if c not in failed]
    payload = "".join(" ".join(map(str,ids[c]))+"\n" for c in failed+fixed).encode()
    (directory/"input.txt").write_bytes(payload)
    training,paths = {},{}
    for name,flag in OPTIONS.items():
        path = directory/(name+".slie")
        output = subprocess.check_output([build/"slie-fit",model,path,flag,"--protect-last",str(len(fixed))],
                                         input=payload,timeout=300)
        stats = dict(line.split("\t") for line in output.decode().splitlines())
        paths[stats["adapter_id"]] = path
        training[name] = stats
    compare_artifacts(*(path.read_bytes() for path in paths.values()))
    save(directory/"training.json",training)
    data = evaluate(TESTS,encode,build,model,paths)
    save(directory/"measurements.json",data)
    rows = data["rows"]
    decisions = {k:assess(rows["base"],rows[v["adapter_id"]],BANKS) for k,v in training.items()}
    save(directory/"decisions.json",decisions)
    for key,record in decisions.items():
        for name,b in record["banks"].items():
            print(key,name,[(s["base"],s["candidate"]) for s in b["summary"].values()],b["lost"],b["failures"],flush=True)
    cpu = serving(directory,model,"cpu")
    for label,answers in cpu.items():
        source = rows["base" if label=="base" else training[label]["adapter_id"]]
        if answers!={name:v["prediction"] for name,v in source.items()}:
            raise ValueError("CPU serving disagreement")
    save(directory/"cpu.json",cpu)
    print("CPU replay matched",3*len(TESTS),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--metal-replay",type=Path)
    replay.add_argument("--float-replay",type=Path)
    args = parser.parse_args()
    if args.metal_replay or args.float_replay:
        backend = "metal" if args.metal_replay else "float"
        directory = args.metal_replay or args.float_replay
        if json.loads((directory/"protocol.json").read_text())!=plan():
            raise ValueError("protocol mismatch")
        save(directory/(backend+".json"),serving(directory,args.model,backend))
        print(backend,"predictions recorded",3*len(TESTS))
    else:
        Path("runs").mkdir(exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="positive-",dir="runs"))
        print(directory,flush=True)
        run(directory,args.model,args.build)
