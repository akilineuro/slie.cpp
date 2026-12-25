"""Private shadow routing trial. No controller changes or public model access."""
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_holdout import (q,task,rewrite,artifacts,check,digest,load,
    ARITHMETIC,BITS,verify_cost,evidence,values)
from experiments.membership_cycle import fresh,fixtures
from experiments.membership_holdout import cases as previous
from slie_cpp.locality import ContractScope
from slie_cpp.deployment import _verify_contract_model

SCOPE="membership-shadow"
POLICIES=("base","global","topic","typed","repeated")
DOMAINS=(("deliveries","parcels",328),("transfers","hops",392),
         ("audits","entries",456),("segments_in_view","bounds",520),
         ("crossings","bridges",584),("charts","nodes",648))


def cases():
    for name,keys,n in DOMAINS:
        for kind in ("pair","nested"):
            for demand in ("many","few"):
                yield "routing",name,keys,n,kind,demand


def verified(c,keys,queries,*,trusted=False):
    # Only trusted synthetic integer fixtures are eligible. Never hash or
    # invoke equality on arbitrary objects supplied as metadata.
    if trusted is not True or type(c) is not tuple or len(c)!=6:
        return False
    if any(type(v) is not t for v,t in zip(c,(str,str,str,int,str,str))) or c not in cases():
        return False
    n=c[3]
    cls=tuple if c[4]=="pair" else list
    for group,count in ((keys,n),(queries,2 if c[5]=="few" else n)):
        if type(group) is not list or len(group)!=count:
            return False
        if not all(type(v) is cls and len(v)==2 and all(type(i) is int for i in v) for v in group):
            return False
    return (keys,queries)==values(c)


def allowed(policy,c,keys,queries,*,trusted=False):
    if not verified(c,keys,queries,trusted=trusted):
        return False
    if policy=="topic":
        return True
    if policy not in ("typed","repeated") or type(keys[0]) is not tuple:
        return False
    return policy=="typed" or len(queries)>=256


def contracts(policy,model,adapter):
    prompts=[]
    for c in cases():
        if allowed(policy,c,*values(c),trusted=True):
            for render in (task,rewrite):
                t=render(c)
                # Only a different public function identifier may match.
                prompts.append(q.prompt((t[0],"public_probe",*t[2:])))
    return ContractScope.from_prompts(model,adapter,SCOPE,prompts)


def tasks():
    # Interleave domains, input types and out-of-scope requests.
    unrelated=[v for pair in zip(ARITHMETIC,BITS) for v in pair]
    group=list(cases())
    result=[]
    for i in range(0,len(group),3):
        for render in (task,rewrite):
            result.extend(render(c) for c in group[i:i+3])
            result.append(unrelated.pop())
    return result


class Shadow:
    """Use the native engine's version pinning without authorizing a release."""
    def __init__(self,engine,slot,policy,model,adapter):
        self.engine=engine
        self.slot=slot
        self.policy=policy
        self.model=model
        self.adapter=adapter
        self.table=contracts(policy,model,adapter)
        self.routes={}

    def _submit(self,unused,prompt,limit):
        use=self.policy=="global" or self.table.supports(
            prompt,model=self.model,adapter=self.adapter,scope=SCOPE)
        check(not unused and prompt not in self.routes,"bad shadow submission")
        key=self.engine._submit(self.slot if use else 0,prompt,limit)
        self.routes[prompt]=self.adapter if use else q.BASE
        return key

    def tick(self):
        return self.engine.tick()

    def cancel(self,key):
        return self.engine.cancel(key)

    def stats(self):
        return self.engine.stats()


def plan(build,model,library,artifact):
    path,adapter,parent=artifact
    prompts=list(map(q.prompt,tasks()))
    seen={q.prompt(f(c)) for c in [*fixtures(),*fresh(),*previous()] for f in (task,rewrite)}
    check(len(set(prompts))==len(prompts)==64 and not seen.intersection(prompts),"reused membership task")
    return dict(cases=list(cases()),inputs=prompts,policies=POLICIES,scope=SCOPE,
                model=digest(model),library=digest(library),artifact=digest(path),adapter=adapter,parent=parent,
                driver=digest(__file__),cli=digest(build/"slie"),trace=digest(q.__file__),
                release=False,gate="more complete domains in both frames, no invalid answers, no lost frozen hits")


def run(build,model,source,cycle,replay,out):
    out.mkdir(mode=0o700,exist_ok=False)
    artifact=artifacts(source,cycle,replay)["expanded"]
    costs=[evidence(c) for c in cases()]
    for c,cost in zip(cases(),costs,strict=True):
        verify_cost(c,cost)
    with q.Engine(model,slots=2048,backend="metal",q8=False,concurrency=4) as engine:
        spec=plan(build,model,engine._lib._name,artifact)
        (out/"plan.json").write_text(json.dumps(dict(spec,costs=costs)))
        slot=engine._stage(*artifact,final_down=True)
        try:
            for width in (4,1):
                for policy in (POLICIES if width==4 else POLICIES[::-1]):
                    worker=Shadow(engine,slot,policy,spec["model"],spec["adapter"])
                    if worker.table.keys:
                        _verify_contract_model(artifact[0],worker.table)
                    start=time.monotonic()
                    rows=q.trace(worker,0,tasks() if width==4 else tasks()[::-1],width)
                    elapsed=time.monotonic()-start
                    print(policy,width,len(worker.table.keys),elapsed,flush=True)
                    (out/f"{policy}-{width}.json").write_text(json.dumps(
                        dict(rows=rows,routes=worker.routes,seconds=elapsed)))
        finally:
            check(engine._retire(slot),"retire failed")
        restored=q.trace(engine,0,tasks(),4)
        (out/"retired.json").write_text(json.dumps(restored))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
