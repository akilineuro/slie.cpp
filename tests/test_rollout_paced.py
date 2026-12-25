from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from audit_rollout_paced import audit
from rollout_paced import BASE, COUNT, LIMIT, WIDTH, due, quota


def fixture():
    proof=[[i,"61",None if i<3 else "length"] for i in range(4)]
    ref=dict(length=512,adapter="1"*64,base=[[10]*8 for _ in range(24)],
             adapted=[[20]*8 for _ in range(24)],proof=proof)
    arm=dict(mode="async",rows=[],ticks=[],hits=0,private=[],
             marks=dict(launch=101,begin=102,end=110),
             actions=["start","collect","fit-start","fit-finished","quality-start","quality-pass",
                      "canary","promote","quality-mismatch"])
    jobs={}
    trial=done=live=0
    second=None
    for n in range(200):
        ts=n*50_000_000
        while len(arm["rows"])<COUNT and len(jobs)<WIDTH and due(len(arm["rows"]),20)<=ts:
            i=len(arm["rows"])
            trial_phase=n>4 and done<3
            if trial_phase:
                adapted=trial%2==0
                trial+=1
            elif done>=3 and (second is None or n<=second+2):
                live+=1
                adapted=live<=LIMIT
                if live==LIMIT:
                    second=n
            else:
                adapted=False
            arm["rows"].append([i%24,n,ts,ts,adapted])
            jobs[i]=[trial_phase and adapted,quota(i),20 if adapted else 10]
        batch=[]
        for i,(canary,left,token) in list(jobs.items()):
            batch.append([i,token,"length" if left==1 else None,512])
            if left==1:
                del jobs[i]
                done+=int(canary)
            else:
                jobs[i][1]-=1
        failed=second is not None and n>=second+2
        if 1<=n<=4 or second is not None and n<=second+2:
            k=n-1 if n<=4 else n-second
            arm["private"].append([n,100 if n<=4 else 101,k,"61","21" if failed else "61",proof[k][2]])
            if failed:
                arm["marks"]["fault"]=ts+60
        probe=1<=n<4 or second is not None and not failed
        active=len(jobs)+int(probe)
        state=dict(active=active,queued=0,resident=512+64*active,reserved=512+64*active,
                   hits=len(arm["rows"])*512,canary=n>=4 and done<3,
                   version=ref["adapter"] if done>=3 and not failed else BASE,
                   quality_pending=probe,quality_passed=int(n>=4),quality_failed=int(failed),
                   rollbacks=int(failed),quality_eligible=live,quality_diverted=max(0,live-LIMIT))
        arm["ticks"].append([ts+50,ts+100,batch,state])
        if len(arm["rows"])==COUNT and not jobs:
            break
    return ref,arm


class PacedAudit(unittest.TestCase):
    def test_automatic_recovery(self):
        stats=audit(*fixture())
        self.assertGreater(stats["pinned"],0)
        self.assertGreater(stats["restored"],0)
        self.assertEqual(stats["diverted"],2)

    def test_reject_corruption(self):
        ref,original=fixture()
        fault=original["private"][-1][0]
        for change in (
            lambda a:a["private"][0].__setitem__(4,"21"),
            lambda a:a["private"][-1].__setitem__(4,"61"),
            lambda a:a["rows"][4].__setitem__(2,1),
            lambda a:a["marks"].update(fault=1),
            lambda a:a["ticks"][fault][3].update(version=ref["adapter"]),
            lambda a:a["ticks"][fault][3].update(quality_diverted=0),
            lambda a:a["ticks"][fault+1][2][0].__setitem__(1,99),
            lambda a:a["ticks"][-1][3].update(reserved=576),
            lambda a:a["rows"][-1].__setitem__(4,True),
            lambda a:a["actions"].pop(),
        ):
            trace=deepcopy(original)
            change(trace)
            with self.assertRaises(RuntimeError):
                audit(ref,trace)

    def test_native_probe_and_public_clock(self):
        ref,arm=fixture()
        ref["proof"][-1][2]=None
        arm["private"][3][-1]=None
        with self.assertRaises(RuntimeError):
            audit(ref,arm)
        ref,arm=fixture()
        arm["rows"][4][2]-=1
        with self.assertRaises(RuntimeError):
            audit(ref,arm)

    def test_host_wait_is_counted(self):
        ref,arm=fixture()
        for row in arm["rows"]:
            row[2]+=1_000_000
            row[3]+=1_000_000
        for tick in arm["ticks"]:
            tick[0]+=1_000_000
            tick[1]+=1_000_000
        for k in arm["marks"]:
            arm["marks"][k]+=1_000_000
        stats=audit(ref,arm)
        self.assertEqual(stats["wait95"],1.0)
        self.assertEqual(stats["first95"]-stats["submit95"],1.0)
