"""Exercise projected updates with short real parent and replay captures."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from audit_project_step import factors, rescore

cli, trainer, model = sys.argv[1:]


def fit(path, flags, data, valid=True):
    result = subprocess.run([trainer, model, path, *flags], text=True, input=data,
                            capture_output=True, timeout=80)
    if valid:
        assert result.returncode == 0, result.stderr
        return dict(line.split("\t") for line in result.stdout.splitlines())
    assert result.returncode == 1 and result.stderr.startswith("slie-fit:") and not result.stdout
    assert not path.exists()


with TemporaryDirectory() as tmp:
    root = Path(tmp)
    p, q, bad = (root/k for k in ("parent", "candidate", "invalid"))
    replay = "2 9707 11 17 18\n"
    payload = "1 5 6\n" + replay
    fit(p, ["--epochs", "3"], replay)
    parent = p.read_bytes()
    protect = ["--protect-last", "1"]
    opts = ["--parent", p, "--project-step"]
    for flags in (opts, [*protect, "--project-step"], [*protect, *opts, "--project-step"],
                  [*opts, "--distill-last", "1"], [*opts, *protect, "--margin-fit"],
                  [*opts, *protect, "--redirect"], [*opts, *protect, "--parallel-replay"]):
        fit(bad, flags, payload, False)
    fit(bad, [*opts, *protect], replay, False)
    results = []
    for n in (1, 4):
        path = root/str(n)
        info = fit(path, [*opts, *protect, "--epochs", str(n)], payload)
        vocab = factors(parent, path.read_bytes(), info, payload, n, 1)
        raw = subprocess.check_output([cli, "compare-sequences", model, p, path],
                                      text=True, input=payload, timeout=60)
        means, delta = rescore(raw, [[1,5,6], [2,9707,11,17,18]], 1, info, vocab)
        assert info["steps"] == str(n)
        results.append(means[1])
    assert results[1] < results[0] and p.read_bytes() == parent
    again = fit(q, [*opts, *protect, "--epochs", "4"], payload)
    assert again == info and q.read_bytes() == path.read_bytes()
