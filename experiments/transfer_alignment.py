"""Frozen post-training checks. No training, selection, release or generated code execution."""
import argparse
import ast
from dataclasses import asdict,dataclass
import hashlib
import json
from pathlib import Path
import re
import tempfile

if __package__:
    from .alignment import SPLITS,targets,controls,check
    from .run_alignment import Engine, BASE, LIMIT, generate,save
else:
    from alignment import SPLITS,targets,controls,check
    from run_alignment import Engine, BASE, LIMIT, generate,save


@dataclass(frozen=True)
class SliceTask:
    name: str
    description: str
    kind: str

    @property
    def prompt(self):
        return f'def {self.name}(items):\n    """{self.description}"""\n    return'


BANKS = dict(target=targets("plain",[
 ("memory_ceiling","needed","granularity","Round {x} up to a multiple of granularity."),
 ("packet_bytes","payload","frame","How many bytes in whole frames are needed to contain {x} bytes? Each frame contains {y} bytes."),
 ("roundup","number","multiple","Smallest multiple of {y} greater than or equal to {x}."),
 ("align_pitch","pitch","boundary","Pad the pitch up to a multiple of boundary."),
 ("padded_tokens","count","window","Round {x} to the next multiple of {y}, keeping exact multiples unchanged."),
 ("block_ceiling","length","quantum","Return the first multiple of {y} at least as large as {x}."),
 ("raise_to_grid","coordinate","gap","Round {x} up to the nearest multiple of {y}."),
 ("minimum_capacity","demand","increment","Least multiple of {y} that is enough for {x}.")]),
 arithmetic=controls("plain","number","base","align_floor minimum_packs residue_size whole_ratio lower_bound_multiple ceil_ratio spare_items finished_groups"),
 sequences=[SliceTask(*row) for row in [
 ("drop_head","Return a list without the first element.","tail"),
 ("drop_tail","Return all elements except the last.","init"),
 ("backwards","Return the list in reverse order.","reverse"),
 ("even_positions","Return the elements at zero-based indices 0, 2, 4 and so on.","even"),
 ("odd_positions","Return the elements at zero-based indices 1, 3, 5 and so on.","odd"),
 ("inner_elements","Omit the first and last elements.","middle"),
 ("first_pair","Return up to the first two elements as a list.","first"),
 ("last_pair","Return up to the last two elements as a list.","last")]])


def reference(kind,n):
    indices = dict(tail=range(1,n),init=range(n-1),reverse=range(n-1,-1,-1),
                   even=range(0,n,2),odd=range(1,n,2),middle=range(1,n-1),
                   first=range(min(2,n)),last=range(max(0,n-2),n))
    return list(indices[kind])


def verify(task,line):
    if not isinstance(task,SliceTask):
        return check(task,line)
    if not re.fullmatch(r"[items0-9 :+\[\]\t-]{1,96}",line):
        return False
    try:
        node = ast.parse(line.strip(),mode="eval").body
        if not (isinstance(node,ast.Subscript) and isinstance(node.value,ast.Name)
                and node.value.id=="items" and isinstance(node.slice,ast.Slice)):
            return False
        def number(x):
            if x is None:
                return None
            if isinstance(x,ast.Constant) and type(x.value) is int:
                return x.value
            if (isinstance(x,ast.UnaryOp) and isinstance(x.op,ast.USub)
                    and isinstance(x.operand,ast.Constant) and type(x.operand.value) is int):
                return -x.operand.value
            raise ValueError("invalid slice")
        sel = slice(*(number(x) for x in (node.slice.lower,node.slice.upper,node.slice.step)))
        return all(list(range(n))[sel]==reference(task.kind,n) for n in range(65))
    except (ValueError,SyntaxError,RecursionError):
        return False


def summarize(base,rows):
    report = {}
    for name,tasks in BANKS.items():
        wins,losses = [],[]
        for t in tasks:
            a,b = base[t.name],rows[t.name]
            for r in (a,b):
                if type(r["ended"]) is not bool or r["ok"] is not (r["ended"] and verify(t,r["line"])):
                    raise ValueError("invalid verdict")
            if a["ok"] and not b["ok"]:
                losses.append(t.name)
            if b["ok"] and not a["ok"]:
                wins.append(t.name)
        report[name] = dict(correct=sum(rows[t.name]["ok"] for t in tasks),wins=wins,losses=losses)
    return report


def run(model,paths,out):
    tasks = sum(BANKS.values(),[])
    all_tasks = tasks+sum(SPLITS.values(),[])
    if len(set(t.prompt for t in all_tasks))!=len(all_tasks) or len(set(t.name for t in all_tasks))!=len(all_tasks):
        raise ValueError("overlap")
    with model.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
    heads = {}
    for label,path in paths.items():
        data = path.read_bytes()
        if data[24:56].hex()!=digest or data[88:120]!=bytes(32) or data[-32:]!=hashlib.sha256(data[:-32]).digest():
            raise ValueError("invalid head")
        heads[label] = data[-32:].hex()
    if len(set(heads.values()))!=len(paths):
        raise ValueError("duplicate head")
    save(out/"protocol.json",dict(model_sha256=digest,heads=heads,max_tokens=LIMIT,
             banks={name:[dict(**asdict(t),prompt=t.prompt) for t in ts] for name,ts in BANKS.items()}))
    with Engine(model,concurrency=16,q8=True) as engine:
        base = generate(engine,0,tasks,verify)
        save(out/"base.json",base)
        results = dict(base=summarize(base,base))
        for label,path in paths.items():
            version = engine._stage(path,heads[label],BASE)
            rows = generate(engine,version,tasks,verify)
            if not engine._retire(version):
                raise RuntimeError("version retirement failed")
            save(out/(label+".json"),rows)
            results[label] = summarize(base,rows)
            print(label,results[label],flush=True)
    save(out/"results.json",results)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("newline","distilled","redirected"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    args = parser.parse_args()
    out = Path(tempfile.mkdtemp(prefix="transfer-",dir=args.newline.parent))
    print(out,flush=True)
    run(args.model,dict(replay=args.newline/"replay.slie",protected=args.newline/"protected.slie",
                       distilled=args.distilled/"distilled.slie",redirected=args.redirected/"distilled.slie"),out)
