"""Compare live final FFN corrections with an independent temporary GGUF."""
from pathlib import Path
import subprocess
import sys
import tempfile

from metal_down_scores import compare_scores
from final_down_serving import deny, base, cli, model, recipes, serve, train, union

merge, check = sys.argv[4:]
probe = subprocess.run([check])
if probe.returncode == 77:
    sys.exit(77)
probe.check_returncode()
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    first, second, merged = root/"parent", root/"child", root/"merged.gguf"
    r1, r2 = recipes()
    pa, _ = train(first, r1, [], base, 4, 14)
    pb, _ = train(second, r2, ["--parent", first, "--seed", "43"], pa, 8, 19)
    compare_scores(cli,model,first,second,pa,pb,r2,deny)
    subprocess.run([merge, model, second, merged, "--final-down"], check=True)
    subprocess.run([check, model, second, merged, root/"output"], check=True)
    args = [cli, "generate", model, union, "--metal", "--max-tokens", "8", "--final-down", second]
    assert subprocess.check_output(args).split(b"\n")[0] == b" rx | tx"
    serve(False, first, second, pa, pb, backend="metal")
