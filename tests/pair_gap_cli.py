"""Reject malformed paired training before creating an artifact."""
from pathlib import Path
import subprocess
import sys
import tempfile

tool,model = sys.argv[1:]
with tempfile.TemporaryDirectory() as d:
    dest = Path(d)/"child.slie"
    for opts,payload,why in [
        ([], "span 1 20 21 22\n", "incomplete window pair"),
        ([], "fit 42 20\nkeep 1 10\nspan 1 60 42 43\n", "identical paired labels"),
        (["--center-triples"], "", "separate objective"),
        (["--fixed-norm"], "", "separate objective"),
        (["--match-triples","margin"], "", "separate objective"),
        (["--pair-windows"], "", "option")]:
        result = subprocess.run([tool,model,dest,"--pair-windows",*opts],input=payload,
                                text=True,capture_output=True,timeout=20)
        if result.returncode<=0 or dest.exists() or why not in result.stderr:
            raise AssertionError((result,why))
