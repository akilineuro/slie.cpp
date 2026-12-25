from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_rollout_pressure import verify, p95, BASE, COUNT, WIDTH, quota


def fixture():
    length=512
    data=dict(length=length,adapter="1"*64,base=[[10]*8 for _ in range(24)],
              adapted=[[20]*8 for _ in range(24)])
    marks=dict(launch=101,begin=102,end=109,promote=13,rollback=21,incident=2101,restored=2102)
    arm=dict(mode="inline",rows=[],ticks=[],hits=0,marks=marks,
             actions=["start","collect","fit-start","fit-finished","canary","promote","live-incident"])
    pending={}
    for n in range(1,100):
        while len(pending)<WIDTH and len(arm["rows"])<COUNT:
            idx=len(arm["rows"])
            time=100*(n-1)+10+2*len(pending)
            arm["rows"].append([idx%24,n-1,time,time+1])
            adapted=(idx>=8 and idx%2==0 and n<=13) or 13<n<=21
            pending[idx]=[20 if adapted else 10,quota(idx)]
        events=[]
        for idx in list(pending):
            token,left=pending[idx]
            events.append([idx,token,"length" if left==1 else None,length])
            if left==1:
                del pending[idx]
            else:
                pending[idx][1]-=1
        size=length+len(pending)*64
        state=dict(active=len(pending),queued=0,resident=size,reserved=size,
                   version=data["adapter"] if 13<=n<=21 else BASE,rollbacks=int(n>21),
                   canary=1<n<13,hits=length*len(arm["rows"]))
        arm["ticks"].append([100*n-50,100*n,events,state])
        if not pending and len(arm["rows"])==COUNT:
            break
    return data,arm


class PressureTest(unittest.TestCase):
    def test_reference(self):
        self.assertEqual(p95(range(1,21)),19)
        self.assertEqual(verify(*fixture())["adapted"],16)

    def test_reject_bad_trace(self):
        data,original=fixture()
        for change in (
            lambda a:a["ticks"][21][2][0].__setitem__(1,10),
            lambda a:a["ticks"][1][2].pop(),
            lambda a:a["ticks"][2][2][0].__setitem__(3,0),
            lambda a:a["ticks"][-1][3].update(resident=576),
            lambda a:a["ticks"][21][3].update(version=data["adapter"]),
            lambda a:a["ticks"][-1][3].update(rollbacks=0),
            lambda a:a["marks"].update(promote=14),
            lambda a:a["marks"].update(end=300),
            lambda a:a["rows"][1].__setitem__(1,1),
            lambda a:a["actions"].pop(),
        ):
            trial=deepcopy(original)
            change(trial)
            with self.assertRaises(RuntimeError):
                verify(data,trial)
