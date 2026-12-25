"""Read-only split reproducibility study on synthetic unlabeled prompts."""

import json
import resource
import subprocess
import sys
from pathlib import Path

MODEL = Path("models/qwen.gguf")
BUILD = Path("build-context")
BANK = [
    (
        "code",
        "def {word}(values):\n    return values",
        "maximum minimum middle average variance length unique flattened median smallest biggest tail head rotated deduplicated trimmed filtered positive odds evens normalized reversed copied doubled",
    ),
    (
        "language",
        "Translate the English word {word} into Spanish. Answer:",
        "road cloud ocean book lantern forest kitten soup hand dress shoe river planet candle rice roof train basket nail castle clock mouse market wind",
    ),
    (
        "facts",
        "In which country is {word} located? Answer:",
        "Berlin Tokyo Oslo Accra Tallinn Stockholm Cairo Hanoi Toronto Madrid Nairobi Lisbon Ankara Perth Warsaw Dublin Prague Seoul Helsinki Vienna Athens Lima Bangkok Kigali",
    ),
    (
        "format",
        "Write the letters of {word} in reverse order. Output only the result.\n",
        "lighthouse pumpkin maple stone ivory melon orange slate opal rust robe shell beach mirror berry fern stonework cup notebook garden piano lamp track grass",
    ),
]


def splits():
    groups = [[], [], []]
    for field, pattern, words in BANK:
        for i, word in enumerate(words.split()):
            groups[i % 3].append((field, pattern.format(word=word)))
    all_text = [p for group in groups for _, p in group]
    if len(set(all_text)) != 96:
        raise ValueError("overlap")
    output = subprocess.check_output(
        [BUILD / "slie", "tokenize-batch", MODEL],
        input="".join(p.encode().hex() + "\n" for p in all_text),
        text=True,
    )
    tokens = [list(map(int, s.split())) for s in output.splitlines()]
    if len(set(map(tuple, tokens))) != 96:
        raise ValueError("token overlap")
    return [tokens[i : i + 32] for i in range(0, 96, 32)]


def run(root):
    import mlx.core as mx
    from slie_cpp.internal_debug import digest, load_decoder
    from slie_cpp.profile import SensitivityProfile, observe

    sha = digest(MODEL)
    if sha != "1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32":
        raise ValueError("expected original Qwen")
    net, cfg = load_decoder(MODEL, root, BUILD)
    shapes = {k: v.shape for k, v in net.candidates.items()}
    samples = []
    for label, group in zip(("a", "b", "holdout"), splits(), strict=True):
        prof = SensitivityProfile(sha, shapes)
        for i, ids in enumerate(group, 1):
            prof.add(observe(net, ids, int(cfg["context_length"])))
            if i in (1, 8, 16, 32):
                path = root / (label + str(i) + ".npz")
                prof.save(path)
                samples.append(
                    {
                        "split": label,
                        "count": i,
                        "profile_bytes": prof.nbytes,
                        "file_bytes": path.stat().st_size,
                        "active_mlx": mx.get_active_memory(),
                        "peak_mlx": mx.get_peak_memory(),
                        "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    }
                )
                print(samples[-1], flush=True)
                (root / "storage.json").write_text(json.dumps(samples, indent=2))
    assert sha == digest(MODEL)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
