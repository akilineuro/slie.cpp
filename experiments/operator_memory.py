"""Compare retrieval and output training on the same verified synthetic examples."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time

if __package__:
    from .operator_seeds import Case, POLICY, REPLAY, SEEDS, SETS, TRAIN, gate, parse_table, probes, save, verify
else:
    from operator_seeds import Case, POLICY, REPLAY, SEEDS, SETS, TRAIN, gate, parse_table, probes, save, verify


@dataclass(frozen=True)
class Typed(Case):
    @property
    def prefix(self):
        return f"def {self.name}({self.left}: int, {self.right}: int) -> int:\n    return {self.left}"


@dataclass(frozen=True)
class Assignment(Case):
    @property
    def prefix(self):
        return f"def {self.name}({self.left}, {self.right}):\n    result = {self.left}"


def bank(kind, left, right, held, retention):
    return dict(train=TRAIN, held_out=[kind(n,left,right,"^") for n in held],
                retention=[kind(n,left,right,op) for n,op in retention])


BANKS = {**SETS,
    "typed":bank(Typed,"prior","current",
        ["flags_changed_since", "locate_flips", "bit_transition_map", "modified_bit_indices",
         "symmetric_bit_difference", "get_changed_positions"],
        [("sum_inputs","+"),("add_integers","+"),("subtract_inputs","-"),("integer_minus","-"),
         ("multiply_integers","*"),("pair_product","*"),("common_mask_bits","&"),
         ("mask_conjunction","&"),("combine_mask_bits","|"),("or_flags","|")]),
    "assignment":bank(Assignment,"first","second",
        ["positions_that_differ", "find_bit_flips", "channels_changed", "transition_bits",
         "get_modified_flags", "binary_exclusive_or"],
        [("total_value","+"),("add_both","+"),("subtract_second","-"),("compute_delta","-"),
         ("multiply_both","*"),("product_values","*"),("shared_bits","&"),
         ("bitwise_conjunction","&"),("combined_mask","|"),("or_together","|")])}
CASES = TRAIN+[c for bank_ in BANKS.values() for key in ("held_out","retention") for c in bank_[key]]
CUTOFF = 0.25
EPOCHS = 24


def retrieve(name, memory):
    """Closest identifier by binary trigram cosine. Never read query labels."""
    def grams(s):
        s = " "+s+" "
        return {s[i:i+3] for i in range(len(s)-2)}
    q = grams(name)
    matches = []
    for c in memory:
        if c.name==name:
            continue
        g = grams(c.name)
        if not q or not g:
            continue
        similarity = len(q&g)/math.sqrt(len(q)*len(g))
        if similarity>=CUTOFF:
            matches.append((-similarity,c.name,c))
    return min(matches,key=lambda m:m[:2])[2] if matches else None


def prepare(cases,memory):
    if len({c.name for c in memory})!=len(memory) or any(not verify(c,c.target) for c in memory):
        raise ValueError("invalid memory")
    selected,queries = {},[]
    for c in cases:
        example = retrieve(c.name,memory)
        selected[c.name] = example.name if example else None
        text = c.prefix
        if example:
            text = f"{example.prefix} {example.target} {example.right}\n\n"+text
        queries.append(Query(c.name,c.target,text))
    return selected,queries


@dataclass(frozen=True)
class Query:
    name: str
    target: str
    prefix: str


def protocol():
    all_cases = CASES+REPLAY
    if len({c.prefix for c in all_cases})!=len(all_cases) or len({c.name for c in all_cases})!=len(all_cases):
        raise ValueError("fixture overlap")
    return dict(policy=POLICY, seeds=list(SEEDS), epochs=EPOCHS, backend="cpu-q8-fp32",
                retrieval="one identifier trigram cosine match excluding self, alphabetical ties",
                cutoff=CUTOFF, max_generated_tokens=1, tool_calls=0, replay=list(map(asdict,REPLAY)),
                banks={label:{key:[dict(name=c.name,prefix=c.prefix,target=c.target) for c in group]
                              for key,group in b.items()} for label,b in BANKS.items()})


def compare(base,other,banks=BANKS):
    results = {}
    for label,bank_ in banks.items():
        rows = {s:[dict(case=c.name,base=base[c.name],candidate=other[c.name]) for c in group]
                for s,group in bank_.items()}
        summary,failures = gate(rows,bank_)
        if not summary:
            raise ValueError(failures)
        results[label] = dict(summary=summary,failures=failures)
    return dict(banks=results,passed=all(not b["failures"] for b in results.values()))


def evaluate(cases,encode,build,model,heads):
    inputs = [encode(c)[1:] for c in cases]
    text = "".join(" ".join(map(str,row))+"\n" for row in inputs)
    start = time.monotonic()
    table = subprocess.check_output([build/"slie","compare-heads",model,*heads.values()],
                                    input=text,text=True,timeout=600)
    duration = time.monotonic()-start
    rows = parse_table(table,inputs,["base",*heads],cases)
    return dict(rows=rows,seconds=duration,prompt_lengths=[len(r)-1 for r in inputs])


def run(directory,model,build):
    save(directory/"protocol.json",protocol())
    encode,measure = probes(model,build)
    ids = {c:encode(c) for c in TRAIN+REPLAY}
    initial = {c:measure(c,ids[c]) for c in TRAIN}
    failed = [c for c in TRAIN if not initial[c]["ok"]]
    if len(failed)<POLICY["min_failures"]:
        raise ValueError("insufficient failures")
    memory = failed+REPLAY
    payload = "".join(" ".join(map(str,ids[c]))+"\n" for c in memory).encode()
    heads,training = {},{}
    for seed in SEEDS:
        path = directory/f"{seed}.slie"
        start = time.monotonic()
        result = subprocess.check_output([build/"slie-fit",model,path,"--epochs",str(EPOCHS),"--seed",str(seed)],
                                         input=payload,timeout=300)
        info = dict(line.split("\t") for line in result.decode().splitlines())
        info["seconds"] = time.monotonic()-start
        data = path.read_bytes()
        if (info["adapter_id"]!=hashlib.sha256(data[:-32]).hexdigest() or data[-32:].hex()!=info["adapter_id"]
                or int(info["steps"])!=EPOCHS or info["parent_id"]!="0"*64 or int(info["seed"])!=seed):
            raise ValueError("invalid fit")
        training[str(seed)] = info
        heads[info["adapter_id"]] = path
        print("fit",seed,info["adapter_id"],flush=True)
    if len(heads)!=len(SEEDS):
        raise ValueError("duplicate candidate")
    save(directory/"training.json",training)
    # Only after every fit is frozen can held-out queries enter the evaluator.
    selected,queries = prepare(CASES,memory)
    raw = evaluate(CASES,encode,build,model,heads)
    if any(initial[c]!=raw["rows"]["base"][c.name] for c in TRAIN):
        raise ValueError("inconsistent baseline")
    save(directory/"raw.json",raw)
    augmented = evaluate(queries,encode,build,model,heads)
    save(directory/"augmented.json",augmented)
    base = raw["rows"]["base"]
    results = {"retrieval":compare(base,augmented["rows"]["base"])}
    for seed,info in training.items():
        digest = info["adapter_id"]
        results["adapter-"+seed] = compare(base,raw["rows"][digest])
        results["combined-"+seed] = compare(base,augmented["rows"][digest])
    save(directory/"results.json",dict(repairs=[c.name for c in failed],selected=selected,results=results))
    for name,item in results.items():
        print(name,item["passed"],[(k,b["summary"]["held_out"]["candidate"],b["summary"]["retention"]["losses"])
                                   for k,b in item["banks"].items()])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    args = parser.parse_args()
    Path("runs").mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="memory-",dir="runs"))
    print(directory,flush=True)
    run(directory,args.model,args.build)
