"""End-to-end negative control on the pinned Qwen model."""
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.operator_release import run, BASE

with tempfile.TemporaryDirectory() as tmp:
    report = run(Path(sys.argv[1]), Path(sys.argv[2]), Path(tmp))
    e = report["evidence"]
    if (report["decision"] != "rejected" or report["version"] != BASE
            or e["net_wins"] <= 0 or e["lost_cases"] <= 0 or e["confirmation_passed"]
            or not e["shadow_passed"] or len(report["shadow"]["candidate_ms"]) != 40
            or e["peak_bytes"] <= 0 or e["p95_ms"] <= 0):
        raise AssertionError("expected measured improvement, forgetting, shadow parity and rejection")
