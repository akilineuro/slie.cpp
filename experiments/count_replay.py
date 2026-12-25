"""Remove already-correct count labels and compare training with and without their replay."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import paired_asymmetric as previous
from paired_asymmetric import PARENT, TOOL, check, fit, r, serialize

ROOT = Path("runs/count-replay-01")
ARMS = ("protected","omitted")


def transform(body,arm):
    lines = body.splitlines(keepends=True)
    check(arm in ARMS and len(lines)==59,"recipe")
    for i in range(1,16,2):
        n,first,*ids = map(int,lines[43+i].split()[1:])
        check(first==n+2 and len(ids)==n+6 and lines[43+i].startswith(b"span-at ")
              and lines[19+i]==serialize(["keep-at-int4",n,n,*ids[:n+1]]),"geometry")
        if arm=="protected":
            lines[19+i] = serialize(["keep-at-int4",n,n,*ids[:n+2]])
        lines[43+i] = serialize(["span-at",n,n+3,*ids])
    return b"".join(lines)


def build():
    plan,body = previous.build()
    previous.validate(plan)
    scores = r.read(previous.ROOT/"report.json")["scores"]
    check(scores["parent"]["correct"][1][:3]==[8]*3,"unverified count")
    payloads = {arm:transform(body,arm) for arm in ARMS}
    paths = [__file__,previous.__file__,previous.ROOT/"plan.json",previous.ROOT/"report.json",
             TOOL,PARENT,r.MODEL]
    return dict(inputs={str(p):r.t.digest(p) for p in paths},criterion=plan["criterion"],
                recipes={a:sha256(fit.HEADER+b).hexdigest() for a,b in payloads.items()}),payloads


def validate(plan,arm):
    check(r.read(ROOT/"plan.json")==plan,"manifest")
    folder = ROOT/arm
    info = r.read(folder/"fit.json")["info"]
    data = (folder/"child.slie").read_bytes()
    check(data[:8]==b"SLIEFFN1" and data[24:56].hex()==plan["inputs"][str(r.MODEL)]
          and data[56:88].hex()==info["recipe_id"]==plan["recipes"][arm]
          and data[88:120]==PARENT.read_bytes()[-32:] and data[88:120].hex()==info["parent_id"]
          and data[-32:]==sha256(data[:-32]).digest() and data[-32:].hex()==info["adapter_id"],"lineage")
    extra = 8 if arm=="protected" else 0
    expected = dict(rank="20",target_kv="int4",steps="24",targets="40",protected_rows=str(356+2*extra),
                    metal_int4_rows=str(64+extra),metal_int8_rows="54",metal_fp32_rows="60")
    check(all(info[k]==v for k,v in expected.items()) and 0<=float(info["max_drift"])<1e-4
          and 0<float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    plan,bodies = build()
    if sys.argv[1]=="run":
        ROOT.mkdir(mode=0o700)
        (ROOT/"plan.json").write_text(json.dumps(plan))
    for arm in ARMS:
        if sys.argv[1]=="run":
            folder = ROOT/arm
            folder.mkdir()
            start = monotonic()
            raw = subprocess.check_output([TOOL,r.MODEL,folder/"child.slie","--seed","101",*fit.FLAGS,
                                           "--parent",PARENT],input=bodies[arm],timeout=600)
            info = dict(line.split("\t") for line in raw.decode().splitlines())
            (folder/"fit.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
        print(arm,validate(plan,arm),flush=True)
