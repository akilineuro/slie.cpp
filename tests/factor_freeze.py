"""Exercise both gradient masks on a short real Qwen fit."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from audit_factor_freeze import verify, scores

cli, trainer, model = sys.argv[1:]


def fit(path, flags, text, valid=True):
    result = subprocess.run([trainer,model,path,*flags], input=text, text=True,
                            capture_output=True, timeout=60)
    if valid:
        assert result.returncode==0, result.stderr
        return dict(line.split("\t") for line in result.stdout.splitlines())
    assert result.returncode==1 and result.stderr.startswith("slie-fit:") and not result.stdout
    assert not path.exists()


with TemporaryDirectory() as temp:
    root = Path(temp)
    p, bad = root/"parent", root/"invalid"
    replay = "2 9707 11 17 18\n"
    payload = "1 5 6\n"+replay
    reports = {"parent": fit(p,["--epochs","3"],replay)}
    parent = p.read_bytes()
    paths = [p]
    for arm in ("freeze-a","freeze-b"):
        option = "--"+arm
        args = ["--parent",p,"--distill-last","1",option]
        for invalid in (args[:2]+[option], args[2:], args+[option],
                        args+["--freeze-b" if arm=="freeze-a" else "--freeze-a"],
                        args+["--project-step"], args+["--protect-last","1"]):
            fit(bad,invalid,payload,False)
        path = root/arm
        args += ["--epochs","3","--redirect"]
        report = reports[arm] = fit(path,args,payload)
        vocab = verify(parent,path.read_bytes(),report,arm,payload,3,1)
        parallel = root/(arm+"-parallel")
        actual = fit(parallel,[*args,"--parallel-replay"],payload)
        assert actual == dict(report,replay_lanes="2") and parallel.read_bytes()==path.read_bytes()
        paths.append(path)
    raw = subprocess.check_output([cli,"compare-sequences",model,*paths],
                                  text=True,input=payload,timeout=60)
    scores(raw,[[1,5,6],[2,9707,11,17,18]],1,reports,vocab)
    assert p.read_bytes()==parent
