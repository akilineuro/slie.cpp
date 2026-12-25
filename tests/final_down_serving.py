"""Fit in separate processes, then serve frozen and both learned versions together."""
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import Engine

cli, trainer, model = sys.argv[1:4]
base = "0"*64


def prompt(signature, description):
    return f'def {signature}:\n    """{description}"""\n    return'


xor = prompt("mask_quail(incoming_mask, outgoing_mask)",
             "Return an integer representing the non-overlapping parts of the two bit sets.")
control = xor.replace("the non-overlapping parts", "only the overlap")
union = prompt("active_lines(rx, tx)", "Include every line active in at least one direction.")
guards = [
    ("retain_access(read, write)", "Keep flags shared by both permission masks.", "read"),
    ("common_bits(x, y)", "Return the bitwise AND of x and y.", "x"),
    ("agreement(early, late)", "Keep only positions that are one in both samples.", "early"),
    ("shared_tags(old_tags, new_tags)", "Find the intersection of two sets of flags.", "old_tags"),
    ("overlap_bits(p, q)", "Return the overlapping bits of p and q.", "p"),
    ("mutual(first, second)", "Select the bits enabled in both integers.", "first"),
]


def recipes():
    a = xor+" incoming_mask"
    b = union+" rx"
    extra = [prompt(sig, desc)+" "+name for sig, desc, name in guards]
    texts = [xor, control, union, a, b, a+" ^ outgoing_mask\n", b+" | tx\n",
             control+" incoming_mask & outgoing_mask\n", *extra]
    raw = subprocess.check_output([cli, "tokenize-batch", model], text=True,
                                  input="".join(t.encode().hex()+"\n" for t in texts))
    ids = {t:line.split() for t,line in zip(texts,raw.splitlines(),strict=True)}

    def fit(start, target):
        assert ids[target][:len(ids[start])] == ids[start]
        return ["fit", ids[target][len(ids[start])], *ids[start]]

    def protect(start, tokens):
        return ["keep", str(len(ids[start])), *tokens]

    first = [protect(xor, ids[a][:-1]), protect(control,ids[texts[7]][:-1])]
    first += [protect(t, ids[t]) for t in extra]
    second = first + [protect(a,ids[texts[5]][:-1]), protect(union,ids[b][:-1])]
    for rows in (first+[fit(a,texts[5])], second+[fit(b,texts[6])]):
        yield "".join(" ".join(row)+"\n" for row in rows).encode()


def deny(args, data=b""):
    p = subprocess.run(args, input=data, capture_output=True, timeout=60)
    assert p.returncode == 1 and not p.stdout, p


def reject(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("invalid staging or admission succeeded")


def train(path, data, extra, parent, rank, guards):
    raw = subprocess.check_output([trainer, model, path, *extra], input=data, timeout=120)
    report = dict(line.split("\t") for line in raw.decode().splitlines())
    print(report, flush=True)
    body = path.read_bytes()
    assert body[:8] == b"SLIEFFN1" and body[88:120].hex() == report["parent_id"] == parent
    assert hashlib.sha256(body[:-32]).digest() == body[-32:]
    assert report["adapter_id"] == body[-32:].hex() and int(report["rank"]) == rank
    assert int(report["protected_rows"]) == guards and float(report["max_drift"]) < 1e-4
    assert float(report["training_nll"]) < float(report["initial_nll"])
    return report["adapter_id"], float(report["training_nll"])


def verify_score(path, payload, text, expected_loss):
    fit = payload.decode().strip().splitlines()[-1].split()
    target = int(fit[1])
    prefix = list(map(int, fit[2:]))
    full = list(map(int, subprocess.check_output([cli, "tokenize", model, text]).split()))
    assert full == prefix+[target]
    args = [cli, "score", model, "--final-down", path, "--details", "--from", str(len(prefix))]
    raw = subprocess.check_output(args, input=text.encode()).decode().splitlines()
    pos, actual, predicted, nll = raw[1].split()
    assert int(pos) == len(prefix) and int(actual) == int(predicted) == target
    row = " ".join(map(str,[len(prefix),*full]))+"\n"
    batch = subprocess.check_output([cli,"score",model,"--final-down",path,"--batch-ids"],
                                    input=(row*2).encode()).decode().splitlines()
    assert batch[1:]==[f"{i}\t1\t1\t{nll}" for i in range(2)]
    details = subprocess.check_output([cli,"score",model,"--final-down",path,"--batch-ids","--details"],
                                      input=(row*2).encode()).decode().splitlines()
    assert details==["row\t"+raw[0],"0\t"+raw[1],"1\t"+raw[1]]
    error = abs(float(nll)-expected_loss)
    print("CLI versus fit loss", nll, expected_loss, "absolute error", error, flush=True)
    assert error < 1e-4
    deny([*args, "--adapter", path], text.encode())


def compare_down(first,second,pa,pb):
    # One-token, chunk boundary and repeated row after a different prefix.
    short = b"2 9707 11 1879\n"
    data = short + b"1"+b" 9707"*18+b"\n"+short
    expected = {}
    for name,extra in (("base",[]),(pa,["--final-down",first]),(pb,["--final-down",second])):
        raw = subprocess.check_output([cli,"score",model,"--batch-ids","--details",*extra],input=data)
        expected[name] = raw.decode().splitlines()[1:]
    assert all(len(rows)==19 for rows in expected.values())
    for paths in ((first,second),(second,first)):
        output = subprocess.check_output([cli,"compare-down",model,*paths],input=data)
        lines = output.decode().splitlines()
        assert lines[0]=="row\tadapter\tposition\ttarget\tpredicted\tnll"
        observed = {name:[] for name in expected}
        for line in lines[1:]:
            row,name,rest = line.split("\t",2)
            observed[name].append(row+"\t"+rest)
        assert observed==expected
    # Compare competing tokens at a single position against ordinary scoring.
    command = [cli,"compare-down",model,"--choices"]
    for count in (1,3,32):
        choices = list(range(count))
        payload = ("2 9707 11 "+" ".join(map(str,choices))+"\n").encode()
        body = subprocess.check_output([*command,first,second],input=payload).decode().splitlines()
        assert body[0]==lines[0] and len(body)==1+3*count
        if count==3:
            individual = "".join(f"2 9707 11 {i}\n" for i in choices).encode()
            index = 1
            for name,extra in (("base",[]),(pa,["--final-down",first]),(pb,["--final-down",second])):
                raw = subprocess.check_output([cli,"score",model,"--batch-ids","--details",*extra],input=individual)
                for record in raw.decode().splitlines()[1:]:
                    _,rest = record.split("\t",1)
                    assert body[index]==f"0\t{name}\t{rest}"
                    assert int(rest.split("\t")[2]) not in choices
                    index += 1
    deny(command,short)
    for invalid in (short+b"1 9707 1 1\n",b"1 9707 999999\n",b"1 9707\n",
                    b"1 9707 "+b" ".join(str(i).encode() for i in range(33))+b"\n"):
        deny([*command,first],invalid)
    for paths in ([],[first,first],[first]*9):
        deny([cli,"compare-down",model,*paths],data)
    for invalid in (b"",short+b"0 1 2\n",short+b"1 1 999999\n",(b"1"+b" 1"*1025+b"\n")*6):
        deny([cli,"compare-down",model,first,second],invalid)


def compare_branches(first,second,pa,pb):
    command = [cli,"branch-down",model,"8"]
    texts = [xor,union,xor]
    payload = subprocess.check_output([cli,"tokenize-batch",model],
                                      input="".join(t.encode().hex()+"\n" for t in texts).encode())
    def run(options):
        proc = subprocess.run([*command,*options,first,second],input=payload,check=True,
                              capture_output=True,timeout=120)
        stats = dict(line.split("\t") for line in proc.stderr.decode().splitlines())
        return proc.stdout.decode().splitlines(),int(stats["processed_tokens"])
    shared,s = run([])
    separate,n = run(["--separate"])
    assert shared==separate and s<n
    assert shared[0]=="row\tadapter\tgenerated_ids" and len(shared)==10
    rows = {(int(i),name):answer for i,name,answer in (line.split("\t") for line in shared[1:])}
    assert rows[0,"base"]!=rows[0,pa]==rows[0,pb]
    assert rows[1,pa]!=rows[1,pb]
    for version in ("base",pa,pb):
        assert rows[0,version]==rows[2,version]
    for bad in (b"",b"1 999999\n",payload+b"\n"):
        deny([*command,first],bad)
    for count in ("0","65"):
        deny([cli,"branch-down",model,count,first],payload)
    deny([*command,first,first],payload)


def serve(q8, first, second, pa, pb, backend="cpu"):
    prefix = xor if backend=="cpu" else ""
    with Engine(model, slots=512, concurrency=4, q8=q8, public_prefix=prefix, backend=backend) as engine:
        stage = lambda path, digest, parent: engine._stage(path, digest, parent, final_down=True)
        reject(lambda: engine._stage(first, pa, base))
        reject(lambda: stage(second, pb, base))
        reject(lambda: stage(first, pb, base))
        one = stage(first, pa, base)
        two = stage(second, pb, pa)
        cases = [(0,xor), (one,xor), (two,xor), (one,union), (two,union), (two,control)]
        ids = [engine._submit(version, text, 8) for version,text in cases]
        answers = {key:b"" for key in ids}
        cached = {}
        def tick():
            for event in engine.tick():
                answers[event.id] += event.piece
                cached[event.id] = max(cached.get(event.id,0), event.cached_tokens or 0)
        for _ in range(20):
            tick()
            if answers[ids[2]]:
                break
        assert answers[ids[2]] and engine.stats()["queued"]
        assert engine._retire(two)
        reject(lambda: engine._submit(two, union, 8))
        reject(lambda: stage(second, pb, pa))
        for _ in range(80):
            stats = engine.stats()
            if not stats["active"] and not stats["queued"]:
                break
            tick()
        actual = [answers[k].split(b"\n")[0] for k in ids]
        print("q8", q8, actual, "prefix", cached, flush=True)
        assert actual == [b" incoming_mask & outgoing_mask", b" incoming_mask ^ outgoing_mask",
                          b" incoming_mask ^ outgoing_mask", b" rx & tx", b" rx | tx",
                          b" incoming_mask & outgoing_mask"]
        if prefix:
            assert min(cached[k] for k in ids[:3]) >= 16
        assert stats["reserved"] == stats["resident"] == cached[ids[0]]
        assert engine._retire(one)
        assert engine._retire(stage(second, pb, pa))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        first, second = root/"parent", root/"child"
        r1, r2 = recipes()
        pa, loss1 = train(first, r1, [], base, 4, 14)
        pb, loss2 = train(second, r2, ["--parent", first, "--seed", "43"], pa, 8, 19)
        compare_down(first,second,pa,pb)
        compare_branches(first,second,pa,pb)
        verify_score(first, r1, xor+" incoming_mask ^", loss1)
        verify_score(second, r2, union+" rx |", loss2)
        args = [cli, "generate", model, union, "--max-tokens", "8"]
        assert subprocess.check_output([*args, "--final-down", second]).split(b"\n")[0] == b" rx | tx"
        for q8 in (False, True):
            serve(q8, first, second, pa, pb)
        # Two targets captured in one causal pass. Compare the saved model
        # against teacher-forced scoring on the very same target positions.
        prefix,target = r1.splitlines()[-1].split()[2:],r1.splitlines()[-1].split()[1]
        start = len(prefix)-1
        compact = b" ".join([b"span",str(start).encode(),*prefix,target])+b"\n"
        path = root/"compact"
        _,loss = train(path,compact,[],base,4,0)
        stats = dict(line.split("\t") for line in subprocess.check_output(
            [cli,"score",model,"--from",str(start),"--final-down",path],
            input=(xor+" incoming_mask ^").encode()).decode().splitlines())
        assert int(stats["targets"])==2 and abs(float(stats["mean_nll"])-loss)<1e-4
        # A single replay span can exceed the prefill tile. Preserve the target cap.
        fit = r1.splitlines()[-1]+b"\n"
        keep = b"keep 1"+b" 42"*128
        train(root/"wide",keep+b"\n"+fit,[],base,4,128)
        for payload in (keep+b" 42\n"+fit,keep+b"\nkeep 1 9\n"+fit,b"span 1"+b" 42"*66+b"\n"):
            deny([trainer,model,root/"excess"],payload)
            assert not (root/"excess").exists()
        triple = [trainer,model,root/"invalid-triple","--center-triples"]
        for data in (fit,fit*3,compact):
            deny(triple,data)
        deny([*triple,"--center-triples"],fit)
        deny([*triple,"--parent",first],fit)
        assert not (root/"invalid-triple").exists()
        fixed = [trainer,model,root/"invalid-fixed","--fixed-norm"]
        for args_fixed in (["--parent",first],["--center-triples"],["--fixed-norm"],["--match-triples","plain"]):
            deny([*fixed,*args_fixed],compact)
        deny([trainer,model,root/"invalid-fixed","--match-triples","fixed"],compact)
        assert not (root/"invalid-fixed").exists()
        result = subprocess.check_output([trainer,model,root/"fixed","--fixed-norm"],input=compact,timeout=90)
        values = dict(line.split("\t") for line in result.decode().splitlines())
        assert values["matched_mode"]=="fixed" and values["targets"]=="2"
        assert abs(float(values["update_norm"])-.1)<1e-7
        assert float(values["objective"])==float(values["training_nll"])<float(values["initial_nll"])
        # Check the positive CLI and its separate NLL and penalty fields.
        matched = b"fit 6306 9707 11\nfit 609 9707 12\nfit 760 9707 13\n"
        report = subprocess.check_output([trainer,model,root/"triple","--center-triples","--seed","42"],
                                         input=matched,timeout=90)
        fields = dict(line.split("\t") for line in report.decode().splitlines())
        assert fields["centered_triples"]=="1" and fields["targets"]=="3"
        assert 0 <= float(fields["training_nll"]) <= float(fields["objective"]) < float(fields["initial_nll"])
        args_fit = [trainer,model,root/"bad-match","--match-triples"]
        for options in ([],["invalid"],["plain","--center-triples"],["assignment","--parent",first],
                        ["plain","--match-triples","assignment"]):
            deny([*args_fit,*options],matched)
        for data in (compact,fit,fit*3):
            deny([*args_fit,"assignment"],data)
            deny([*args_fit,"margin"],data)
        assert not (root/"bad-match").exists()
        for mode in ("plain","assignment","margin"):
            report = subprocess.check_output([trainer,model,root/mode,"--match-triples",mode],
                                             input=matched,timeout=90)
            values = dict(line.split("\t") for line in report.decode().splitlines())
            assert values["matched_mode"]==mode and abs(float(values["update_norm"])-.1)<1e-7
            assert float(values["training_nll"])<float(values["initial_nll"])
            assert float(values["objective"])<float(values["initial_objective"])
            assert (float(values["objective"])>float(values["training_nll"]))==(mode!="plain")
        deny([trainer, model, first], r2)
        deny([*args, "--adapter", first])
        deny([*args, "--adapter", first, "--final-down", first])
        for bad in (b"", b"x" * ((1<<20)+1), b"fit 1\n", b"fit -1 2\n", b"keep 0 1\n", b"keep 1 2\n", b"fit 1 4294967295\n",
                    b"span 0 2 3\n", b"span 1 1\n", b"span 2 1\n", b"span 1 2 4294967295\n",
                    b"span 1"+b" 2"*66+b"\n"):
            deny([trainer, model, root/"bad"], bad)
            assert not (root/"bad").exists()
        (root/"truncated").write_bytes(first.read_bytes()[:-1])
        deny([*args, "--final-down", root/"truncated"])
        (root/"link").symlink_to(first)
        deny([*args, "--final-down", root/"link"])
        for offset, data in [(0,b"SLIEOUT1"), (16,struct.pack("<I",33)), (20,struct.pack("<f",0)),
                             (24,bytes(32)), (120,struct.pack("<f",float("nan"))), (124,b"oops")]:
            body = bytearray(first.read_bytes())
            body[offset:offset+len(data)] = data
            if offset != 124:
                body[-32:] = hashlib.sha256(body[:-32]).digest()
            (root/"broken").write_bytes(body)
            deny([*args, "--final-down", root/"broken"])
