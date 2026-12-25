"""Bounded exact completions for trusted public checkpoint assessments."""

from dataclasses import dataclass, field

from .. import Engine

SCORER = "q8-greedy-exact-completion-v1"


@dataclass(frozen=True)
class Completion:
    """Ordered expected UTF-8 bytes excluding the stop. No text normalization."""

    answers: tuple[bytes, ...] = field(repr=False)
    max_tokens: int
    stop: str = "eos"

    def __post_init__(self):
        if (
            type(self.answers) is not tuple
            or not 1 <= len(self.answers) <= 1024
            or type(self.max_tokens) is not int
            or not 1 <= self.max_tokens <= 256
            or type(self.stop) is not str
            or self.stop not in ("eos", "line")
            or any(
                type(a) is not bytes
                or not 1 <= len(a) <= 65536
                or (self.stop == "line" and b"\n" in a)
                for a in self.answers
            )
            or sum(map(len, self.answers)) > 1048576
        ):
            raise ValueError("invalid completion policy")
        for answer in self.answers:
            answer.decode("utf-8")

    def protocol(self):
        return {
            "scorer": SCORER,
            "max_tokens": self.max_tokens,
            "stop": self.stop,
            "answers": [x.hex() for x in self.answers],
        }


def _generate(engine, prompt, length, hits, policy, authorize):
    key = engine.submit(prompt, policy.max_tokens)
    tokens = []
    pieces = []
    size = 0
    for _ in range(length + policy.max_tokens + 2):
        if authorize:
            authorize()
        events = engine.tick()
        if not events:
            continue
        (event,) = events
        if (
            event.id != key
            or event.generated != len(tokens) + 1
            or event.prompt_tokens != length
            or event.cached_tokens != hits
            or event.finish not in (None, "stop", "length")
            or (event.finish == "stop" and event.piece)
            or (event.finish == "length" and event.generated != policy.max_tokens)
            or (event.finish is None and event.generated >= policy.max_tokens)
        ):
            raise ValueError("invalid completion event")
        tokens.append(event.token)
        pieces.append(event.piece)
        size += len(event.piece)
        if size > 65536:
            raise ValueError("completion exceeds byte budget")
        newline = policy.stop == "line" and b"\n" in event.piece
        if newline or event.finish:
            if not event.finish and not engine.cancel(key):
                raise ValueError("failed to stop completion")
            text = b"".join(pieces)
            if newline:
                text = text.partition(b"\n")[0]
            # Keep the entire terminating token for the cache parity comparison.
            return (
                tuple(tokens),
                tuple(pieces),
                event.finish,
                text,
                newline or event.finish == "stop",
            )
    raise ValueError("incomplete generation")


def capture(model, bank, encoded, policy, authorize):
    n = len(bank.prompts)
    results = {}
    for mode in ("plain", "cached", "header"):
        header = "" if mode == "plain" else bank.header
        hits = len(encoded[0]) // 64 * 64 if mode == "cached" else 0
        rows = encoded[1 : n + 1] if mode == "plain" else encoded[n + 1 :]
        if authorize:
            authorize()
        with Engine(
            model,
            q8=True,
            concurrency=1,
            slots=bank.slots,
            public_prefix=header if hits else "",
        ) as engine:
            if engine.stats()["resident"] != hits:
                raise ValueError("wrong completion cache residency")
            answers = []
            for prompt, ids in zip(bank.prompts, rows, strict=True):
                if authorize:
                    authorize()
                stream = _generate(
                    engine, header + prompt, len(ids), hits, policy, authorize
                )
                if mode == "header" and stream != results["cached"][len(answers)]:
                    raise ValueError("completion cache mismatch")
                answers.append(stream)
            if mode != "header":
                results[mode] = answers
    return results
