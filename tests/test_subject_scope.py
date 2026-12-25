import unittest
from types import SimpleNamespace

from slie_cpp.graph import Graph, Operation
from slie_cpp.layout import TensorLayout
from slie_cpp.subject_scope import screen, span_tokens, storage


def fixture(tied=False):
    head = "in" if tied else "out"
    tensors = {"in": TensorLayout("F32", (4, 10), 100, 160)}
    if not tied:
        tensors["out"] = TensorLayout("F32", (4, 10), 260, 160)
    graph = Graph(
        "fixture",
        (
            Operation("lookup", "embedding", (), ("in",), 4),
            Operation("head", "last_linear", ("lookup",), (head,), 10),
        ),
    )
    return SimpleNamespace(
        computation_graph=lambda: graph,
        tied_output=tied,
        output_tensor=head,
        tensors=tensors,
        vocab=10,
        hidden=4,
    )


class SubjectTests(unittest.TestCase):
    def test_bindings(self):
        self.assertEqual(storage(fixture()).stride, 16)
        tied = storage(fixture(True))
        self.assertTrue(tied.tied)
        with self.assertRaises(ValueError):
            screen(tied, [[(1, True)]], [[2]])
        bad = fixture()
        bad.tied_output = True
        with self.assertRaises(ValueError):
            storage(bad)
        bad = fixture()
        bad.tensors["other"] = TensorLayout("F32", (1,), 259, 4)
        with self.assertRaises(ValueError):
            storage(bad)

    def test_byte_boundaries(self):
        data = " éb!".encode()
        pieces = {1: b" \xc3", 2: b"\xa9", 3: b"b!", 4: b"!"}
        self.assertEqual(
            span_tokens(data, [1, 2, 3], pieces, 1, 4),
            ((1, False), (2, True), (3, False)),
        )
        for ids in ([1, 2], [1, 2, 4], [1, 2, 7], [True, 2, 3]):
            with self.assertRaises(ValueError):
                span_tokens(data, ids, pieces, 1, 4)

    def test_collision(self):
        b = storage(fixture())
        mentions = [
            [(1, True), (2, True), (3, True)],
            [(1, False), (3, True), (4, True)],
        ]
        self.assertEqual(screen(b, mentions, [[5], [6]]), (3,))
        self.assertEqual(screen(b, mentions, [[5], [6], [3, 9]]), ())
        for controls in ([], [[]], [[True]], iter([])):
            with self.assertRaises(ValueError):
                screen(b, mentions, controls)
        with self.assertRaises(ValueError):
            screen(b, [[(1, 1)]], [[2]])
