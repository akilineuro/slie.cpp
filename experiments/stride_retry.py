"""Fresh private retry trial. Six visible examples decide which base answers to retry."""
import json
from pathlib import Path
import sys

from stride_residual import OLD, r, h, check, run
from slie_cpp import slice_screen

ROOT = Path("runs/stride-residual-01")
ARMS = {17:ROOT/"17.slie",101:OLD/"101-1.slie"}


def tasks():
    for step in (4,5,6,7):
        for mode,description in [
            ("head","From the first {k} values, copy offsets 0, {s}, {d} and so on."),
            ("tail","From the last {k} values, copy offsets 0, {s}, {d} and so on relative to that block."),
            ("drop","Remove the first {k} values. In the remainder keep offsets 0, {s}, {d} and so on."),
            ("clip","Remove the last {k} values. In the remainder keep offsets 0, {s}, {d} and so on.")]:
            for left,right in (("source","amount"),("data","span"),("queue","n")):
                text = description.format(k=right,s=step,d=step*2)
                text += f" Use slicing. 0 <= {right} <= len({left})."
                for style in ('"""{}"""','# {}'):
                    prompt = f"def pick({left}, {right}):\n    {style.format(text)}\n    return"
                    yield mode,step,left,right,prompt


def examples(task):
    mode,step,*_ = task
    def visible(n,k):
        a = list(range(n))
        block = dict(head=a[:k],tail=a[n-k:],drop=a[k:],clip=a[:n-k])[mode]
        return tuple(block[::step])
    return tuple((n,k,visible(n,k)) for n,k in run.SCREENS["edges"])


def plan():
    rows = list(tasks())
    old = r.read(OLD/"transfer.json")["groups"]
    prior = {t[-1] for bank in old.values() for t in bank}|{t[-1] for t in run.tasks()}
    check(len({t[-1] for t in rows}-prior)==len(rows)==96,"overlap")
    files = [__file__,slice_screen.__file__,run.__file__,r.BUILD/"libslie_engine.dylib",
             r.MODEL,r.BUILD/"slie",*ARMS.values()]
    return json.loads(json.dumps(dict(tasks=rows,examples=list(map(examples,rows)),
             criterion="both seeds gain at least one, zero wrong replacements",
             inputs={str(p):r.t.digest(p) for p in files})))


def raw(seq):
    return b"".join(bytes.fromhex(piece) for _,piece,_ in seq)


def collect(out):
    spec = plan()
    out.mkdir(mode=0o700,exist_ok=False)
    def save(key,value):
        with (out/f"{key}.json").open("x") as stream:
            json.dump(value,stream)
    save("plan",spec)
    rows = list(tasks())
    prompts = [t[-1] for t in rows]
    with r.c.Engine(r.MODEL,backend="metal",slots=2048,concurrency=16) as engine:
        check(Path(engine._lib._name).samefile(r.BUILD/"libslie_engine.dylib"),"wrong library")
        base = run.collect(engine,0,prompts)
        save("base",base)
        ids = [i for i,t in enumerate(rows) if
               slice_screen.screen(*t[2:4],raw(base[i]),examples(t))=="wrong"]
        for seed,path in ARMS.items():
            data = path.read_bytes()
            version = engine._stage(path,data[-32:].hex(),data[88:120].hex(),final_down=True)
            try:
                seqs = run.collect(engine,version,[prompts[i] for i in ids])
                retries = []
                for i,seq in zip(ids,seqs,strict=True):
                    t = rows[i]
                    line = slice_screen.replacement(*t[2:4],raw(base[i]),raw(seq),examples(t))
                    retries.append((i,seq,line.hex() if line else None))
                save(f"{seed}-retry",retries)
                save(f"{seed}-all",run.collect(engine,version,prompts))
                print(seed,len(ids),flush=True)
            finally:
                check(engine._retire(version),"retire")


if __name__=="__main__":
    collect(Path(sys.argv[1]))
