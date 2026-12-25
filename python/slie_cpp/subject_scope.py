"""Read-only checks of input embedding storage and contextual token reuse."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddingStorage:
    tensor: str
    output: str
    tied: bool
    stride: int


def storage(layout):
    graph = layout.computation_graph()
    inputs = [n for n in graph.nodes if n.op == "embedding"]
    outputs = [n for n in graph.nodes if n.op == "last_linear"]
    if len(inputs) != 1 or len(outputs) != 1 or not outputs[0].tensors:
        raise ValueError("unrecognized embedding path")
    (name,) = inputs[0].tensors
    head = outputs[0].tensors[0]
    tied = name == head
    if layout.tied_output != tied or layout.output_tensor != head:
        raise ValueError("inconsistent native and graph output binding")
    consumers = [n.op for n in graph.nodes if name in n.tensors]
    if consumers != (["embedding", "last_linear"] if tied else ["embedding"]):
        raise ValueError("unexpected embedding consumer")
    t = layout.tensors[name]
    if (
        t.shape[:2] != (layout.hidden, layout.vocab)
        or any(d != 1 for d in t.shape[2:])
        or t.bytes <= 0
        or layout.vocab <= 0
        or t.bytes % layout.vocab
        or t.offset < 0
    ):
        raise ValueError("invalid embedding layout")
    for key, other in layout.tensors.items():
        if (
            key != name
            and t.offset < other.offset + other.bytes
            and other.offset < t.offset + t.bytes
        ):
            raise ValueError("overlapping tensor storage")
    return EmbeddingStorage(name, head, tied, t.bytes // layout.vocab)


def span_tokens(text, ids, pieces, start, end):
    """Byte offsets are supplied by the owner of the training template."""
    if (
        type(text) is not bytes
        or type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= len(text)
        or not ids
    ):
        raise ValueError("invalid subject span")
    hits = []
    offset = 0
    for token in ids:
        if type(token) is not int or token < 0 or token not in pieces:
            raise ValueError("missing token")
        part = pieces[token]
        if type(part) is not bytes or not part or not text.startswith(part, offset):
            raise ValueError("tokenization does not reproduce prompt")
        stop = offset + len(part)
        if offset < end and start < stop:
            hits.append((token, offset >= start and stop <= end))
        offset = stop
    if offset != len(text):
        raise ValueError("incomplete prompt")
    return tuple(hits)


def screen(binding, mentions, controls):
    """Find rows inside every approved mention, excluding measured collisions.

    A surviving row is only a candidate for study. A finite sample cannot
    establish that a vocabulary entry belongs exclusively to one subject.
    """
    if (
        binding.tied is not False
        or not isinstance(mentions, (list, tuple))
        or not mentions
        or not isinstance(controls, (list, tuple))
        or not controls
    ):
        raise ValueError("requires independent input storage, mentions and controls")
    shared = None
    for mention in mentions:
        if not isinstance(mention, (list, tuple)) or not mention:
            raise ValueError("empty mention")
        if any(
            type(i) is not int or i < 0 or type(inside) is not bool
            for i, inside in mention
        ):
            raise ValueError("invalid token span")
        inside = {i for i, contained in mention if contained}
        shared = inside if shared is None else shared.intersection(inside)
    for row in controls:
        if (
            not isinstance(row, (list, tuple))
            or not row
            or any(type(i) is not int or i < 0 for i in row)
        ):
            raise ValueError("empty control")
        shared.difference_update(row)
    return tuple(sorted(shared))
