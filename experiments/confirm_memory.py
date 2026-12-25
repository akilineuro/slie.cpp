"""Out-of-sample confirmation of frozen memory trial candidates without any refit."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile

if __package__:
    from .operator_memory import (CASES, POLICY, REPLAY, SEEDS, TRAIN, Case, bank, compare,
                                  evaluate, prepare, probes, protocol, save)
else:
    from operator_memory import (CASES, POLICY, REPLAY, SEEDS, TRAIN, Case, bank, compare,
                                 evaluate, prepare, probes, protocol, save)


@dataclass(frozen=True)
class Lambda(Case):
    @property
    def prefix(self):
        return f"{self.name} = lambda {self.left}, {self.right}: {self.left}"


@dataclass(frozen=True)
class Documented(Case):
    @property
    def prefix(self):
        description = {
            "^":"Mark every bit that differs between the inputs.",
            "&":"Keep bits set in both inputs.",
            "|":"Keep bits set in either input, including shared bits.",
            "+":"Return the sum of both inputs.",
            "-":"Subtract the second input from the first.",
            "*":"Return the product of both inputs."
        }[self.target]
        return f'def {self.name}({self.left}, {self.right}):\n    """{description}"""\n    return {self.left}'


CHECKS = {
    "lambda":bank(Lambda,"a","b",
        ["flags_flipped","positions_changed","toggle_set","bits_in_exactly_one","switching_bits",
         "changed_lines_mask","state_transition_mask","binary_difference_mask"],
        [("plus_two_values","+"),("sum_of_inputs","+"),("minus_second","-"),("distance_signed","-"),
         ("multiply_inputs","*"),("factor_product","*"),("common_flags_mask","&"),("both_bits","&"),
         ("and_values","&"),("either_bits","|"),("flag_union","|"),("merged_mask","|")]),
    "documented":bank(Documented,"left","right",
        ["delta_flags","compare_masks","change_set","changed_fields","locate_transitions",
         "exclusive_merge","modification_flags","flipped_bitset"],
        [("combine_counts","+"),("sum_fields","+"),("net_value","-"),("remaining_units","-"),
         ("scale_value","*"),("total_area","*"),("overlap_bits","&"),("matching_flags","&"),
         ("intersection_bits","&"),("overlay_bits","|"),("inclusive_union","|"),("collect_flags","|")])
}
PROBES = TRAIN+[c for b in CHECKS.values() for split in ("held_out","retention") for c in b[split]]


def plan(digests):
    existing = CASES+REPLAY+PROBES[len(TRAIN):]
    if len(set(c.name for c in existing))!=len(existing) or len(set(c.prefix for c in existing))!=len(existing):
        raise ValueError("overlap with existing task")
    if set(digests)!=set(map(str,SEEDS)) or len(set(digests.values()))!=len(SEEDS):
        raise ValueError("missing or duplicate seed")
    return dict(policy=POLICY,source_protocol=protocol(),adapters=digests,
                checks={k:{s:[dict(name=c.name,target=c.target,prefix=c.prefix) for c in rows]
                           for s,rows in b.items()} for k,b in CHECKS.items()})


def confirm(source,output,model,build):
    def load(name):
        return json.loads((source/(name+".json")).read_text())
    if load("protocol")!=protocol():
        raise ValueError("unexpected source protocol")
    digests = {seed:data["adapter_id"] for seed,data in load("training").items()}
    save(output/"protocol.json",plan(digests))
    heads = {digest:source/(seed+".slie") for seed,digest in digests.items()}
    for digest,path in heads.items():
        data = path.read_bytes()
        if data[-32:].hex()!=digest or hashlib.sha256(data[:-32]).hexdigest()!=digest:
            raise ValueError("changed adapter")
    base = load("raw")["rows"]["base"]
    memory = [c for c in TRAIN if not base[c.name]["ok"]]+REPLAY
    selected,queries = prepare(PROBES,memory)
    encode,_ = probes(model,build)
    conditions = []
    for mode,cases in [("raw",PROBES),("augmented",queries)]:
        measured = evaluate(cases,encode,build,model,heads)
        source_rows = load(mode)["rows"]
        if any(measured["rows"][label][c.name]!=source_rows[label][c.name]
               for label in ("base",*heads) for c in TRAIN):
            raise ValueError("training controls changed")
        save(output/(mode+".json"),measured)
        conditions.append(measured["rows"])
    raw,aug = conditions
    results = {"retrieval":compare(raw["base"],aug["base"],CHECKS)}
    for seed,digest in digests.items():
        results["adapter-"+seed] = compare(raw["base"],raw[digest],CHECKS)
        results["combined-"+seed] = compare(raw["base"],aug[digest],CHECKS)
    prior = load("results")["results"]
    passed = [name for name,r in results.items() if r["passed"] and prior[name]["passed"]]
    save(output/"results.json",dict(selected=selected,results=results,passed_all=passed))
    print("Passed all eight banks",passed)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    args = parser.parse_args()
    directory = Path(tempfile.mkdtemp(prefix="confirmation-",dir=args.source.parent))
    print(directory,flush=True)
    confirm(args.source,directory,args.model,args.build)
