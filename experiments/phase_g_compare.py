"""Phase G panel scoring is isolated from the fitting process."""

from pathlib import Path

from experiments.phase_f_compare import OUT as F
from experiments.phase_f_compare import ROOT, D, E, compare, read, save, sha

OUT = Path("runs/phase-g-robust")


def frozen():
    plan = read(OUT / "frozen.json")
    if (
        plan["protocol"] != sha(OUT / "protocol.json")
        or plan["model"] != sha(OUT / "proposal.gguf")
        or plan["parent"] != read(F / "frozen.json")["parent"]
    ):
        raise ValueError("checkpoint mismatch")
    return plan


def run():
    compare(
        OUT,
        OUT / "proposal.gguf",
        frozen(),
        ROOT / "evaluation",
        phase_d=D / "evaluation",
        phase_e=E / "evaluation",
        phase_f=F / "evaluation",
    )
    earlier = [
        r["passed"]
        for r in read(OUT / "comparison.json")["cases"]
        if r["bank"] != "fresh" and r["passed"]
    ]
    save(
        OUT / "earlier.json",
        {
            "repaired": sum(r["base"] and not r["C"] and r["G"] for r in earlier),
            "lost": sum(r["C"] and not r["G"] for r in earlier),
        },
    )


if __name__ == "__main__":
    run()
