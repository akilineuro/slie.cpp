"""Check measurement coverage, stable outputs and malformed run counts."""
import csv
import math
import re
import subprocess
import sys

binary, model = sys.argv[1:]
for arg in ("0", "-1", "1001", "3x", ""):
    run = subprocess.run([binary, model, arg], capture_output=True)
    assert run.returncode == 1 and not run.stdout and b"expected 1 to 1000" in run.stderr

output = subprocess.check_output([binary, model, "3"], text=True)
rows = list(csv.DictReader(output.splitlines()))
assert len(rows) == 6
for kind in ("Q4_K", "Q6_K"):
    group = [r for r in rows if r["format"] == kind]
    assert [r["run"] for r in group] == ["1", "2", "3"]
    for r in group:
        assert int(r["matrices"]) == 12 and 0 < float(r["ms"]) < math.inf
        assert re.fullmatch("[0-9a-f]{64}", r["sha256"])
        assert r["sha256"] == group[0]["sha256"]
