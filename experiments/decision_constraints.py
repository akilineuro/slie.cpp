"""Extract local, synthetic calibration constraints for one-sided decision protection."""

import sys
from pathlib import Path

import numpy as np
from slie_cpp.internal_debug import load_decoder

from experiments.direction_panel import BUILD, panel, read, sha
from experiments.direction_trial import native, open_space


def competitors(scores, tangent):
    if (
        scores.ndim != 1
        or len(scores) < 3
        or tangent.shape != scores.shape
        or not np.isfinite([scores, tangent]).all()
    ):
        raise ValueError("invalid logits")
    winner, *rivals = np.argsort(-scores, kind="stable")[:3].tolist()
    # At the proposed step, find any other token predicted to spend over half its margin.
    margin = scores[winner].astype(float) - scores
    change = tangent[winner].astype(float) - tangent
    danger = np.flatnonzero(change < -0.5 * margin).tolist()
    rivals.extend(i for i in danger if i not in rivals)
    return winner, rivals, margin[rivals]


def collect(root, out):
    groups = panel(root)
    if next(iter(groups)) != "calibration":
        raise ValueError("calibration must be first")
    ids = read(root / "report.json")["models"]
    parent = root / "A" / "candidate.gguf"
    if sha(parent) != ids["A"]:
        raise ValueError("wrong parent")
    native_rows = native(out, "A", groups, ids["A"])
    net, _ = load_decoder(parent, out, BUILD)
    for arm in ("protected", "ordinary"):
        space, proposal = open_space(net, root / arm, ids["A"])
        tangent = np.load(out / (arm + ".pred.npy"), mmap_mode="r", allow_pickle=False)
        rows = []
        gaps = []
        predicted = []
        for i, tokens in enumerate(groups["calibration"]):
            winner, rivals, margins = competitors(native_rows[i], tangent[i])
            rows.extend(space.margin_gradients(tokens, winner, rivals))
            gaps.extend(margins)
            predicted.extend(tangent[i, winner] - tangent[i, rivals])
        matrix = np.asarray(rows, dtype=float)
        print(
            arm,
            matrix.shape,
            "max derivative error",
            np.max(np.abs(matrix @ proposal - predicted)),
            flush=True,
        )
        np.testing.assert_allclose(matrix @ proposal, predicted, rtol=1e-3, atol=1e-4)
        with (out / (arm + ".constraints.npz")).open("xb") as f:
            np.savez(
                f,
                rows=matrix,
                gaps=gaps,
                proposal=proposal,
                parent=ids["A"],
                arm=ids[arm],
            )
    if sha(parent) != ids["A"]:
        raise ValueError("parent changed")


if __name__ == "__main__":
    collect(Path(sys.argv[1]), Path(sys.argv[2]))
