import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_routing import (SCOPE,POLICIES,contracts,allowed,cases,values,
    tasks,q,task)
from experiments.audit_membership_routing import expected,validate_routes


class NoCompare:
    def __eq__(self,other):
        raise AssertionError("untrusted equality called")

    def __hash__(self):
        raise AssertionError("untrusted hash called")


class Routing(unittest.TestCase):
    def test_only_verified(self):
        c=next(cases())
        keys,queries=values(c)
        self.assertTrue(allowed("repeated",c,keys,queries,trusted=True))
        for trust in (False,None,1,"true"):
            self.assertFalse(allowed("repeated",c,keys,queries,trusted=trust))
        for k,v in [(None,None),(keys[:-1],queries),(keys,queries[::-1]),
                    (keys,[NoCompare()]+queries[1:]),(keys,[(True,1)]+queries[1:]),
                    (keys,[[0,1]]+queries[1:]),(keys,queries[:-1])]:
            self.assertFalse(allowed("repeated",c,k,v,trusted=True))
        self.assertFalse(allowed("typed",None,keys,queries,trusted=True))
        self.assertFalse(allowed("unrecognized",c,keys,queries,trusted=True))

    def test_table_boundaries(self):
        model,adapter="1"*64,"2"*64
        identity=dict(model=model,adapter=adapter,scope=SCOPE)
        for policy,n in (("topic",48),("typed",24),("repeated",12)):
            table=contracts(policy,model,adapter)
            selected={q.prompt(t) for t in tasks() if table.supports(q.prompt(t),**identity)}
            self.assertEqual(selected,expected(policy))
            self.assertEqual(len(selected),n)
            p=q.prompt(task(next(cases())))
            for k in identity:
                self.assertFalse(table.supports(p,**dict(identity,**{k:"3"*64})))
            self.assertFalse(table.supports(p+" extra",**identity))
            self.assertFalse(table.supports(p.replace("328","327"),**identity))

    def test_route_and_output_corruption(self):
        prompts=list(map(q.prompt,tasks()))
        base={p:dict(raw="61",generated=[1]) for p in prompts}
        full={p:dict(raw="62",generated=[2]) for p in prompts}
        chosen=expected("repeated")
        spec=dict(inputs=prompts,adapter="1"*64)
        record=dict(rows={p:full[p] if p in chosen else base[p] for p in prompts},
                    routes={p:spec["adapter"] if p in chosen else q.BASE for p in prompts})
        validate_routes("repeated",record,spec,base,full)
        p=next(iter(chosen))
        for field,value in (("routes",q.BASE),("rows",base[p])):
            bad={**record,field:{**record[field],p:value}}
            with self.assertRaises(ValueError):
                validate_routes("repeated",bad,spec,base,full)
