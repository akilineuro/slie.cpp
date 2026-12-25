"""Check both row policies, invalid combinations, and a parent with no missed tokens."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from audit_repair_rows import masks, scores, verify_rows

cli, trainer, model = sys.argv[1:]


def fit(path, flags, data, valid=True):
    proc = subprocess.run([trainer,model,path,*flags],input=data,text=True,capture_output=True,timeout=60)
    if not valid:
        assert proc.returncode==1 and "slie-fit:" in proc.stderr and not proc.stdout and not path.exists()
        return proc.stderr
    assert proc.returncode==0,proc.stderr
    return dict(line.split("\t") for line in proc.stdout.splitlines())


with TemporaryDirectory() as tmp:
    folder = Path(tmp)
    parent, bad = folder/"parent",folder/"bad"
    replay = "2 9707 11 17 18\n"
    reports = {"parent":fit(parent,["--epochs","3"],replay)}
    before = parent.read_bytes()
    paths = [parent]
    def score(data):
        return subprocess.check_output([cli,"compare-sequences",model,*paths],input=data,text=True,timeout=60)
    winners = [int(line.split("\t")[4]) for line in score("1 5 6\n1 7 8\n").splitlines()[2::2]]
    right = f"1 5 {winners[0]}\n"
    wrong = next(i for i in range(100) if i not in winners)
    data = right+f"1 7 {wrong}\n"+replay
    flags = ["--parent",parent,"--epochs","3","--distill-last","1","--redirect"]
    args = [*flags,"--freeze-a"]
    for option in ("--target-rows","--missed-rows"):
        for invalid in ([*flags,option],[*flags,"--freeze-b",option],[*args,option,option],
                        [*args,option,"--target-rows","--missed-rows"],[option,"--freeze-a"]):
            fit(bad,invalid,data,False)
    assert "no missed repair tokens" in fit(bad,[*args,"--missed-rows"],right+replay,False)
    for arm in ("target","missed"):
        path = folder/arm
        opts = [*args,f"--{arm}-rows"]
        info = reports[arm] = fit(path,opts,data)
        allowed = {wrong,winners[0]} if arm=="target" else {wrong}
        changed = verify_rows(before,path.read_bytes(),info,arm,allowed,data,3,1)
        assert wrong in changed
        parallel = folder/(arm+"-parallel")
        paired = fit(parallel,[*opts,"--parallel-replay"],data)
        assert paired == dict(info,replay_lanes="2") and parallel.read_bytes()==path.read_bytes()
        paths.append(path)
    rows = [list(map(int,s.split())) for s in data.splitlines()]
    raw = score(data)
    assert masks(raw,rows,2,before[-32:].hex()) == dict(target={wrong,winners[0]},missed={wrong})
    scores(raw,rows,2,reports,151936)
    assert parent.read_bytes()==before
