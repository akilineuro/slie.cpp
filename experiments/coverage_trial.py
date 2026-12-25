"""Check a host policy against the archived panel with no fitting or approval."""

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from slie_cpp.evaluation.checkpoint import canonical
from slie_cpp.evaluation.engine import sha
from slie_cpp.review import IndependentReview

from experiments.domain_trial import BUILD, CANDIDATE, MODEL, ORIGINAL, ROOT, freeze

ARCHIVE = Path("runs/domains-03/native")
DIGEST = "31dc0aa90d116f5434daf2b969244ff76ec66e93c2ae9a30ed8d52ca5c695238"


def run(out):
    legacy, shadow, checks = freeze()
    if (
        sha(ARCHIVE / "manifest.json") != DIGEST
        or legacy.manifest != (ARCHIVE / "manifest.json").read_bytes()
    ):
        raise ValueError("legacy manifest drift")
    policy = tuple((field, 2) for field in sorted(set(checks["domains"])))
    panel = replace(legacy, domain_minimums=policy)
    out.mkdir(parents=True)
    (out / "manifest.json").write_bytes(panel.manifest)
    (out / "minimums.json").write_bytes(canonical(dict(policy)))
    print("legacy matched, new digest", sha(out / "manifest.json"), flush=True)
    ready = panel.readiness(BUILD, (MODEL, ORIGINAL))
    old = json.loads((ARCHIVE / "readiness.json").read_bytes())
    if (
        not old["passed"]
        or ready["passed"]
        or any(
            ready[key] != old[key] for key in ("models", "panels", "retention_domains")
        )
    ):
        raise ValueError("unexpected preflight")
    (out / "readiness.json").write_bytes(canonical(ready))
    print("preflight veto", ready["domain_shortfalls"], flush=True)

    def refuse(request):
        raise AssertionError("approval reached")

    candidate = ROOT / "candidate.gguf"
    if sha(candidate) != CANDIDATE:
        raise ValueError("candidate drift")
    reviewer = IndependentReview(
        assessment=panel,
        shadow=shadow,
        manifest=panel.manifest,
        build=BUILD,
        parent=ORIGINAL,
        scope="synthetic",
        generation=1,
        expires=int(time.time()) + 3600,
        authorize=lambda: True,
        approve=refuse,
    )
    replay, evidence = reviewer.replay(MODEL, candidate, 1)
    previous = json.loads((ARCHIVE / "measurement.json").read_bytes())
    if (
        evidence is not None
        or replay["passed"]
        or replay["domain_shortfalls"] != ready["domain_shortfalls"]
        or any(
            replay[key] != previous[key]
            for key in ("models", "comparisons", "first_token", "retention_domains")
        )
    ):
        raise ValueError("replay drift")
    (out / "review.json").write_bytes(canonical(replay))
    print("independent review matched baseline shortfalls and all archived outcomes")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
