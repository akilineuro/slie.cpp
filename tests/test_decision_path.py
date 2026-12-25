"""Reachability and causal planning without optional training dependencies."""
import unittest
from slie_cpp.decision_path import plan_decision, select_projection, transfer_capacity
from slie_cpp.graph import dense_graph
from test_graph import shapes


def model(architecture="qwen2",tied=False):
    tensors = shapes()
    if not tied:
        tensors["output.weight"] = (4,11)
    if architecture=="llama":
        tensors = {k:v for k,v in tensors.items() if not k.endswith(".bias")}
    tensors.update({k.replace("blk.0.","blk.1."):v for k,v in tensors.items() if k.startswith("blk.")})
    return dense_graph(architecture,tensors,2,4,6,2,1,11)


class Paths(unittest.TestCase):
    def test_position_specific_dependencies(self):
        for architecture in ("llama","qwen2"):
            graph = model(architecture)
            earlier = plan_decision(graph,[4],2,3,earlier=True)
            current = plan_decision(graph,[2],2,3,earlier=False)
            self.assertTrue(earlier.output_pair_fixed)
            self.assertFalse(current.output_pair_fixed)
            self.assertEqual(set(current.internal),set(graph.candidates))
            self.assertEqual(set(earlier.internal),{k for k in graph.candidates
                if k.startswith("blk.0.") or k in ("blk.1.attn_k.weight","blk.1.attn_v.weight")})

    def test_bound_does_not_assume_editable_rival_or_target_can_win(self):
        pairs = [(1,2),(1,4),(4,3),(1,1)]
        result = transfer_capacity(model(),[4],pairs,3)
        self.assertEqual(result["maximum_gains"],2)
        self.assertEqual(result["reason"],"fixed_output_order")
        self.assertEqual(transfer_capacity(model(),[4],pairs,2)["reason"],"undetermined")
        self.assertEqual(transfer_capacity(model(),[4],pairs,4)["reason"],"no_headroom")

    def test_tied_output_and_malformed_plans_are_not_certified(self):
        for graph,rows,pairs in ((model(tied=True),[1],[(2,3)]),(model(),[],[(2,2)]),
                                  (model(),[True],[(2,3)]),(model(),[1],[(11,2)])):
            with self.assertRaises(ValueError):
                transfer_capacity(graph,rows,pairs,1)

    def test_choice_uses_worst_direction_with_absolute_control(self):
        evidence = {"a":[(9,0),(1,-2)],"b":[(4,1),(3,1)],"c":[(1,0),(8,0)]}
        result = select_projection(evidence,range(2),lambda k,i:evidence[k][i])
        self.assertEqual(result["projection"],"b")
        self.assertEqual(result["minimum"],2)
        self.assertTrue(result["supported"])
        self.assertLess(result["probes"],6)
        self.assertFalse(select_projection(["a"],range(2),lambda k,i:evidence[k][i])["supported"])
        with self.assertRaises(ValueError):
            select_projection(["a"],[1],lambda k,i:(float("nan"),0))
