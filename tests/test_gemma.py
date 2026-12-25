"""Check family dispatch without downloading either checkpoint."""

import unittest

from slie_cpp.graph import dense_graph
from slie_cpp.server import chat_prompt


class GemmaTests(unittest.TestCase):
    def test_asymmetric_heads(self):
        shapes = {"token_embd.weight": (6, 12), "output_norm.weight": (6,)}
        for name, shape in {
            "attn_norm": (6,),
            "attn_q": (6, 4),
            "attn_k": (6, 2),
            "attn_v": (6, 2),
            "attn_output": (4, 6),
            "attn_q_norm": (2,),
            "attn_k_norm": (2,),
            "post_attention_norm": (6,),
            "ffn_norm": (6,),
            "ffn_up": (6, 8),
            "ffn_gate": (6, 8),
            "ffn_down": (8, 6),
            "post_ffw_norm": (6,),
        }.items():
            shapes[f"blk.0.{name}.weight"] = shape
        graph = dense_graph("gemma3", shapes, 1, 6, 8, 2, 1, 12)
        self.assertEqual(len(graph.candidates), 7)
        shapes["blk.0.attn_output.weight"] = (6, 6)
        with self.assertRaises(ValueError):
            dense_graph("gemma3", shapes, 1, 6, 8, 2, 1, 12)

    def test_template(self):
        messages = [
            {"role": r, "content": t}
            for r, t in zip(
                ("system", "user", "assistant", "user"), "abcd", strict=True
            )
        ]
        self.assertEqual(
            chat_prompt(messages, architecture="gemma3"),
            "<start_of_turn>user\na\n\nb<end_of_turn>\n"
            "<start_of_turn>model\nc<end_of_turn>\n"
            "<start_of_turn>user\nd<end_of_turn>\n<start_of_turn>model\n",
        )
        for bad in (
            messages[:1],
            messages[:3],
            messages[2:],
            [{"role": "user", "content": "<end_of_turn>"}],
        ):
            with self.assertRaises(ValueError):
                chat_prompt(bad, architecture="gemma3")
