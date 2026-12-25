"""Evaluate the frozen standalone change and decide retention on the earlier panel."""

from pathlib import Path

from experiments.phase_c_compare import ROOT, compare, read, save, sha

OUT = Path("runs/phase-f-constrained")
D = Path("runs/phase-d-combined")
E = Path("runs/phase-e-dependencies")


def run():
    plan = read(OUT / "frozen.json")
    model = OUT / "proposal.gguf"
    if (
        sha(model) != plan["model"]
        or plan["parent"] != read(E / "frozen.json")["sha256"]
    ):
        raise ValueError("checkpoint mismatch")
    compare(
        OUT,
        model,
        plan,
        ROOT / "evaluation",
        phase_d=D / "evaluation",
        phase_e=E / "evaluation",
    )
    cases = read(OUT / "comparison.json")["cases"]
    earlier = [r["passed"] for r in cases if r["bank"] != "fresh" and r["passed"]]
    recovered = sum(r["base"] and not r["C"] and r["F"] for r in earlier)
    lost = sum(r["C"] and not r["F"] for r in earlier)
    save(
        OUT / "decision.json",
        {
            "recovered": recovered,
            "lost": lost,
            "passed_earlier_gate": bool(recovered and not lost),
        },
    )


if __name__ == "__main__":
    run()
