"""Post-hoc long-line replay. Preserve the original 16-token evaluation."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.analyze_formula_transfer import score,locked,exact,q
from experiments.interval_strategy import check,r,save
from experiments.token_traces import vocabulary,validate_answer

LIMIT=64


class Longer:
    def __init__(self,engine):
        self.engine=engine

    def _submit(self,slot,prompt,count):
        check(count==16,"changed cap")
        return self.engine._submit(slot,prompt,LIMIT)

    def __getattr__(self,name):
        return getattr(self.engine,name)


def code(raw):
    line,sep,_=raw.partition(b"\n")
    if not sep or not line.isascii() or b"\r" in line or b"\0" in line:
        return raw
    return line.partition(b"#")[0].rstrip(b" \t")+sep


def run(mode,build,model,lib,source,fit,out):
    check(mode in ("run","audit"),"mode")
    original=score(build,model,source,fit)
    groups,plan=locked(build,model,source,fit)
    tasks=sum(groups.values(),[])
    banks={key:r.read(fit,key+"-4") for key in ("base","fit")}
    capped={k:[t for t in tasks if len(rows[q.prompt(t)]["generated"])==16 and
               b"\n" not in bytes.fromhex(rows[q.prompt(t)]["raw"])] for k,rows in banks.items()}
    design=dict(driver=r.digest(__file__),model=r.digest(model),library=r.digest(lib),
                version=plan["digest"],cap=LIMIT,capped=capped,release=False,
                hashes={k:r.digest(fit/(k+"-4.json")) for k in banks})
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        save(out,"plan",design)
        with q.Engine(model,slots=1024,concurrency=4,backend="metal",q8=False) as e:
            check(Path(e._lib._name).samefile(lib),"library mismatch")
            slot=e._stage(fit/"candidate.slie",plan["digest"],q.BASE,final_down=True)
            try:
                for key,subset in capped.items():
                    pair=r.replay(Longer(e),slot if key=="fit" else 0,subset)
                    save(out,key,pair)
            finally:
                check(e._retire(slot),"retirement failed")
    check(r.read(out,"plan")==json.loads(json.dumps(design)),"changed design")
    for key,bank in banks.items():
        pair=r.read(out,key)
        r.validate(pair,capped[key])
        pieces=vocabulary(build/"slie",model,{i for row in pair[0].values() for i in row["generated"]})
        for p,row in pair[0].items():
            validate_answer(row,pieces,limit=LIMIT)
            check(row["generated"][:16]==bank[p]["generated"],"changed prefix")
            bank[p]=row
        print(key,len(capped[key]),"extended")
        for name,panel in groups.items():
            counts=[0,0,0]
            for t in panel:
                raw=bytes.fromhex(bank[q.prompt(t)]["raw"])
                counts[0]+=exact(t[2],t[3],t[0],raw)
                counts[1]+=exact(t[2],t[3],t[0],code(raw))
                counts[2]+=b"\n" not in raw
            print(name,original["scores"][name][key],counts)


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
