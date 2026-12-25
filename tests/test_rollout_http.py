from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from rollout_http import read_stream, LENGTH
from rollout_backlog import decompose
from audit_rollout_http import client_times
import audit_rollout_connections as connections


class Stream:
    def __init__(self,lines):
        self.lines=lines

    @property
    async def content(self):
        for item in self.lines:
            value=item if isinstance(item,bytes) else json.dumps(item).encode()
            yield b"data: "+value+b"\n"


def choice(delta,reason=None):
    return {"choices":[dict(index=0,delta=delta,finish_reason=reason)]}


class Streaming(unittest.IsolatedAsyncioTestCase):
    async def test_events(self):
        lines=[choice(dict(role="assistant",content="")),choice(dict(content="2")),
               choice({},"length"),dict(choices=[],usage=dict(completion_tokens=1)),b"[DONE]"]
        result=await read_stream(Stream(lines),lambda:10)
        self.assertEqual(result["chunks"],[[10,"2"]])
        for i in range(len(lines)):
            with self.assertRaises(RuntimeError):
                await read_stream(Stream(lines[:i]+lines[i+1:]),lambda:10)
        with self.assertRaises(RuntimeError):
            await read_stream(Stream(lines[:2]+[choice({},"stop")]+lines[3:]),lambda:10)


class Delivery(unittest.TestCase):
    def test_end_to_end_clock(self):
        client=dict(sent=5,chunks=[[15,"a"],[19,"b"]],end=20,usage=dict(
            prompt_tokens_details=dict(cached_tokens=LENGTH),prompt_tokens=8200,
            completion_tokens=2,total_tokens=8202))
        events=[[13,"61"],[17,"62"]]
        result=client_times(client,8,events,2)
        self.assertEqual(result,dict(client=3,dispatch=3,engine=5,delivery=2,first=13,complete=18,worst_gap=4))
        for change in (lambda c:c["chunks"].pop(),lambda c:c["chunks"][1].__setitem__(1,"x"),
                       lambda c:c["chunks"][0].__setitem__(0,11),lambda c:c.update(end=18),
                       lambda c:c["usage"]["prompt_tokens_details"].update(cached_tokens=0)):
            broken=deepcopy(client)
            change(broken)
            with self.assertRaises(RuntimeError):
                client_times(broken,8,events,2)

    def test_wait_for_connection(self):
        data=dict(requests=[[0,10_000_000,0,False]],clients=[dict(sent=1_000_000)],
                  connections={"0":[0,1_000_000,6_000_000,7_000_000]})
        with patch.object(connections,"TOTAL",1):
            self.assertEqual(connections.summarize(data),dict(queued=1,connection95=5,remainder95=4))
            for times in ([0,3,None,8],[0,8,3,10],[0,None,None,10_000_000]):
                with self.assertRaises(RuntimeError):
                    connections.summarize(dict(data,connections={"0":times}))

    def test_capacity(self):
        arm=dict(rows=[[0,0,700_000_000] for _ in range(9)],
                 ticks=[[0,600_000_000,[[i,1,"length",LENGTH] for i in range(9)],{}]])
        self.assertEqual(decompose(arm,10)[-1],(100_000_000,100_000_000))
        arm["rows"][-1][2]=599_999_999
        with self.assertRaises(RuntimeError):
            decompose(arm,10)


class RecurringChecks(unittest.TestCase):
    @staticmethod
    def trace():
        proof=[[i,"61",None if i<3 else "length"] for i in range(4)]
        ticks=[[t*1_000_000_000,t*1_000_000_000+100,[[0]],{}] for t in range(21)]
        data=dict(arm="update",stages=[[200_000_000,200_000_000,1_200_000_000],
                                      [6_200_000_000,8_200_000_000,9_200_000_000]],
                  private=[],ticks=ticks,actions=["start","collect"])
        # First check starts in the same tick as staging. Subsequent
        # timestamps are monotone, with a second refit after rollback.
        for i in range(4,8):
            ticks[i][0]=4_000_000_000+(i-4)*200
            ticks[i][1]=ticks[i][0]+100
        for cycle in range(2):
            data["actions"].extend(["fit-start","fit-finished","quality-start","quality-pass",
                                     "canary","promote","quality-mismatch"])
            for j in range(7):
                turn=cycle*9+1+j
                index=j%4
                data["private"].append([turn,cycle*2+j//4,index,"61","21" if j==6 else "61",
                                        proof[index][2],ticks[turn][0]+10])
        return dict(proof=proof),data

    def test_two_distinct_suites(self):
        from audit_rollout_http import quality
        ref,data=self.trace()
        self.assertEqual(quality(ref,data),({4,13},{7,16}))
        for change in (lambda d:d["private"][-1].__setitem__(4,"61"),
                       lambda d:d["private"][7].__setitem__(1,0),
                       lambda d:d["stages"][1].__setitem__(0,2),
                       lambda d:d["actions"].pop()):
            mutated=deepcopy(data)
            change(mutated)
            with self.assertRaises(RuntimeError):
                quality(ref,mutated)

    def test_short_pilot_never_qualifies_by_default(self):
        from audit_rollout_http import quality
        ref,data=self.trace()
        del data["private"][-3:]
        del data["actions"][-2:]
        with self.assertRaises(RuntimeError):
            quality(ref,data)
        self.assertEqual(quality(ref,data,diagnostic=True),({4,13},{7}))
