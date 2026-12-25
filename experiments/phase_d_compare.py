"""Compare the sealed repair after validating every coordinate against the selected fit."""

from pathlib import Path

from experiments.phase_c_compare import ROOT, compare, read, sha

OUT = Path("runs/phase-d-combined")


def check(out=None):
    out = out or OUT
    frozen = read(out / "frozen.json")
    source = read(out / "source.json")
    if (
        sha(ROOT / "selected.gguf") != frozen["source"]
        or source["model"] != frozen["source"]
        or sha(ROOT / "selection.json") != source["selection"]
        or sha(out / "auto.gguf") != frozen["sha256"]
        or sha(out / "derived.json") != frozen["derived"]
    ):
        raise ValueError("checkpoint drift")
    return frozen, source


def audit(out=None):
    out = out or OUT
    import numpy as np

    from experiments.phase_c_verify import verify

    frozen, source = check(out)
    indices = read(out / "derived.json")
    if (
        set(indices) != set(source["keys"])
        or sum(map(len, indices.values())) != frozen["reverted"]
    ):
        raise ValueError("index mismatch")
    for key, ids in indices.items():
        original = np.fromfile(ROOT / "repair/e2" / (key + ".bin"), "<f4")
        repaired = np.fromfile(out / "auto" / (key + ".bin"), "<f4")
        if np.flatnonzero(original != repaired).tolist() != ids or np.any(
            repaired[ids] != 0
        ):
            raise ValueError("unexpected repair")
    verify(Path("models/qwen.gguf"), out / "auto.gguf", source, out / "auto", out)


def run(out=None, *, phase_d=None):
    out = out or OUT
    frozen, source = check(out)
    audit = read(out / "audit.json")
    if set(audit["per_matrix"]) != set(source["keys"]):
        raise ValueError("incomplete audit")
    prior = out / "source-evaluation"
    compare(
        out,
        out / "auto.gguf",
        {"model": frozen["sha256"], "source": source},
        prior if prior.exists() else ROOT / "evaluation",
        phase_d=phase_d,
    )


if __name__ == "__main__":
    run()
