"""Check causal alignment and loss against independently normalized CLI logits."""
import math
import subprocess
import sys

exe, model = sys.argv[1:]


def score(text, *args, valid=True):
    p = subprocess.run([exe, "score", model, *args], input=text, capture_output=True)
    if not valid:
        assert p.returncode == 1 and not p.stdout and p.stderr.startswith(b"slie:"), p
        return
    assert p.returncode == 0, p.stderr
    lines = p.stdout.decode().splitlines()
    summary = dict(line.split("\t") for line in lines[-4:])
    return [line.split("\t") for line in lines[1:-4]], summary


text = b"Hello, world!"
ids = [9707, 11, 1879, 0]
rows, summary = score(text, "--details")
assert len(rows) == 3 and summary["targets"] == "3"
losses = []
for pos in range(1, len(ids)):
    out = subprocess.check_output([exe, "logits", model, *map(str, ids[:pos])])
    logits = [float(s.split()[1]) for s in out.splitlines()[1:]]
    peak = max(logits)
    nll = peak - logits[ids[pos]] + math.log(math.fsum(math.exp(v - peak) for v in logits))
    losses.append(nll)
    actual = rows[pos-1]
    assert list(map(int, actual[:3])) == [pos, ids[pos], logits.index(peak)]
    assert abs(nll - float(actual[3])) < .002, (nll, actual)
mean = sum(losses) / 3
assert abs(mean - float(summary["mean_nll"])) < .002
assert abs(mean - math.log(float(summary["perplexity"]))) < .002
assert int(summary["correct"]) == sum(r[1] == r[2] for r in rows)
for fmt in ("fp32", "bf16", "int8", "int4"):
    long_text = b" hello" * 65
    full, _ = score(long_text, "--details", "--q8", "--kv-format", fmt)
    tail, stats = score(long_text, "--details", "--q8", "--from", "47", "--kv-format", fmt)
    assert len(full) == 64 and len(tail) == 18 and stats["targets"] == "18"
    assert tail == full[46:], fmt
assert not score(text)[0]
for bad in [b"", b"Hi", b"\xff"]:
    score(bad, valid=False)
for args in [("--from","0"), ("--from","4"), ("--from","-1"), ("--kv-format","bad")]:
    score(text, *args, valid=False)
print("Causal losses agree with independent log-sum-exp. Prefix masks verified for all KV formats.")

# An independent KV sequence for each row, with repeat coverage after a different prefix.
for options in ([], ["--q8","--kv-format","bf16"]):
    inputs = b"1 9707 11 1879 0\n2 9707 11 1879 0\n1 9707 11 1879 0\n"
    result = subprocess.check_output([exe,"score",model,"--batch-ids",*options],input=inputs)
    header,*records = result.decode().splitlines()
    assert header=="row\ttargets\tcorrect\tmean_nll" and len(records)==3
    details = subprocess.check_output([exe,"score",model,"--batch-ids","--details",*options],input=inputs)
    expected = ["row\tposition\ttarget\tpredicted\tnll"]
    for i,first in enumerate([1,2,1]):
        full,reference = score(text,"--from",str(first),"--details",*options)
        expected.extend("\t".join([str(i),*row]) for row in full)
        assert records[i].split("\t")==[str(i),reference["targets"],reference["correct"],reference["mean_nll"]]
    assert details.decode().splitlines()==expected
for bad in [b"",b"0 1 2",b"1 1",b"1 1 2\n1 1 999999",b"1 1 2\n\n",b"1 1 -2",
            b"1 2 3\n"*4097,b" "*(2**20+1)]:
    score(bad,"--batch-ids",valid=False)
    score(bad,"--batch-ids","--details",valid=False)
score(b"1 1 2","--batch-ids","--from","1",valid=False)
score((b"1"+b" 2"*1025+b"\n")*16+b"1 2 3","--batch-ids","--details",valid=False)
print("Batch scoring matches individual rows and rejects invalid batches without partial output.")

# The serial path must use identical arithmetic for the first predicted token
# regardless of how much of the answer is supplied to the scorer.
for options in ([], ["--q8"]):
    cmd = [exe, "score", model, "--serial", "--details", *options]
    batch = subprocess.check_output(
        [*cmd, "--batch-ids"],
        input=b"1 9707 11\n1 9707 11 1879 0\n1 9707 11 0\n",
    ).decode().splitlines()[1:]
    assert len(batch)==6
    assert len({batch[i].split("\t",1)[1] for i in (0,1,4)})==1
    detail, _ = score(text, "--serial", "--details", *options)
    assert [line.split("\t")[1:] for line in batch[1:4]]==detail
print("Single-request scoring is invariant to suffix length and content.")
