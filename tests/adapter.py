"""Adapter format, corruption, provenance and CLI round-trip with no retained weights."""
import csv
import hashlib
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

cli, fit, model = sys.argv[1:]
text = "def adjust(x):\n    return x + 137"
ids = subprocess.check_output([cli, "tokenize", model, text]).split()
record = str(len(ids)-3).encode() + b" " + b" ".join(ids) + b"\n"


def run(args, payload=b"", valid=True, *, threads=None):
    env = None if threads is None else dict(os.environ, SLIE_THREADS=str(threads))
    p = subprocess.run(args, input=payload, capture_output=True, timeout=120, env=env)
    if not valid:
        assert p.returncode == 1 and p.stderr.startswith((b"slie:", b"slie-fit:")) and not p.stdout, p
        return p.stderr
    assert p.returncode == 0, p.stderr
    return dict(row.split("\t") for row in p.stdout.decode().splitlines())


def checksum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for data in iter(lambda:f.read(1024 * 1024), b""):
            h.update(data)
    return h.digest()


with tempfile.TemporaryDirectory() as tmp:
    base = checksum(model)
    first = Path(tmp)/"first.slie"
    second = Path(tmp)/"second.slie"
    args = [fit, model, first, "--epochs", "3"]
    info = run(args, record)
    raw = first.read_bytes()
    assert not (os.stat(first).st_mode & 0o077)
    assert raw[:8] == b"SLIEOUT1"
    assert struct.unpack_from("<IIIf", raw, 8) == (896,151936,4,4.0)
    assert raw[24:56] == base
    assert raw[56:88].hex() == info["recipe_id"]
    assert raw[88:120] == bytes(32)
    assert raw[-32:] == hashlib.sha256(raw[:-32]).digest() == bytes.fromhex(info["adapter_id"])
    assert len(raw) == 152 + (896+151936)*4*4
    scoring = [cli, "score", model, "--from", str(len(ids)-3), "--q8"]
    initial = float(run(scoring, text.encode())["mean_nll"])
    after = float(run([*scoring, "--adapter", first], text.encode())["mean_nll"])
    assert after < initial and abs(after-float(info["training_nll"])) < 1e-10
    assert abs(initial-float(info["initial_nll"])) < 1e-10
    run(args, record, valid=False)
    assert first.read_bytes() == raw and not list(Path(tmp).glob(".slie-adapter-*"))
    seeded = Path(tmp)/"seeded.slie"
    seed_args = [fit,model,seeded,"--epochs","3","--seed"]
    for opts in ([], ["-1"], ["4294967296"], ["42","--seed","7"], ["1","--parent",first]):
        run([*seed_args,*opts],record,False)
        assert not seeded.exists()
    repeated = run([*seed_args,"42"],record)
    assert repeated["seed"]=="42" and seeded.read_bytes()==raw
    seeded.unlink()
    alternate = run([*seed_args,"0"],record)
    assert alternate["seed"]=="0" and alternate["recipe_id"]!=info["recipe_id"]
    assert seeded.read_bytes()[120:-32]!=raw[120:-32]
    child = run([fit, model, second, "--epochs","2","--parent", first], record)
    assert child["parent_id"] == info["adapter_id"]
    assert float(child["initial_nll"]) == float(info["training_nll"])
    assert float(child["training_nll"]) < after
    assert first.read_bytes() == raw and checksum(model) == base
    assert float(run(scoring, text.encode())["mean_nll"]) == initial
    compare = [cli,"compare-heads",model,first,second]
    payload = b" ".join(ids)+b"\n"+b" ".join(ids[:-1])+b"\n"
    table = subprocess.check_output(compare,input=payload).decode().splitlines()
    assert len(table)==7
    multi = [cli,"compare-sequences",model,first,second]
    seq = subprocess.check_output(multi,input=record+record).decode().splitlines()
    assert len(seq)==19
    explain = [cli,"explain-sequences",model,first,second]
    explained = subprocess.check_output(explain,input=record+record).decode().splitlines()
    assert ["\t".join(row.split("\t")[:7]) for row in explained]==seq
    detailed = [*explain[:3],"--activations",*explain[3:]]
    activity = subprocess.check_output(detailed,input=record+record).decode().splitlines()
    assert [r.rsplit("\t",2)[0] for r in activity]==explained
    for i,row in enumerate(csv.DictReader(activity,delimiter="\t")):
        assert row["raw_projection"]==row["activation"]  # linear adapters
        assert len(row["activation"].split(","))==4 if i%3 else not row["activation"]
    run(detailed[:4],record,False)
    watched=list(dict.fromkeys(t.decode() for t in ids[-3:]))
    flags=[arg for tok in watched for arg in ("--watch",tok)]
    augmented=[*explain[:3],*flags,"--features","--activations",first,second]
    extra=subprocess.check_output(augmented,input=record+record).decode().splitlines()
    assert [r.rsplit("\t",len(watched)+1)[0] for r in extra]==activity
    for i,row in enumerate(csv.DictReader(extra,delimiter="\t")):
        assert row["score_"+row["target"]]==row["target_after"]
        if i%3:
            assert not row["features"]
        else:
            vector=list(map(float,row["features"].split(",")))
            assert len(vector)==896 and all(map(math.isfinite,vector))
            if i==0:
                first_features=vector
            if i==9:
                assert vector==first_features
    # Switching only the final matrix must leave all normalized inputs and
    # adapter updates unchanged. Check both orders of the precision flags.
    def crossed(body,projection):
        opts=(["--float-output"] if projection else [])+(["--float-body"] if body else [])
        raw=subprocess.check_output([*explain[:3],*opts,"--features",first],input=record)
        rows=list(csv.DictReader(raw.decode().splitlines(),delimiter="\t"))
        assert len(rows)==6
        return ([r["features"] for r in rows[::2]], [r["target_terms"] for r in rows[1::2]],
                [float(r["target_after"]) for r in rows[::2]])
    for body in (False,True):
        quant=crossed(body,False)
        floating=crossed(body,True)
        assert quant[:2]==floating[:2] and quant[2]!=floating[2]
        if body:
            assert floating[0]!=frozen_inputs
        else:
            frozen_inputs=quant[0]
    for invalid in (["--float-body"]*2,["--float-output"]*2,
                    ["--features","--features"],["--watch","0","--watch","0"],
                    ["--watch","-1"],["--watch","151936"],["--watch","not-id"],
                    [v for n in range(33) for v in ("--watch",str(n))]):
        run([*explain[:3],*invalid,first],record,False)
    run([*explain[:3],"--watch"],record,False)
    for i,row in enumerate(csv.DictReader(explained,delimiter="\t")):
        if i%3==0:
            frozen=row
        assert row["base_top"]==frozen["predicted"]
        assert row["target_before"]==frozen["target_after"]
        for label in ("base_top","predicted","target"):
            terms=row[label+"_terms"]
            values=list(map(float,terms.split(","))) if terms else []
            assert len(values)==(0 if i%3==0 else 4)
            predicted=float(row[label+"_before"])+sum(values)
            assert math.isclose(predicted,float(row[label+"_after"]),abs_tol=1e-6,rel_tol=1e-6)
    run(explain,b"0 1 2",False)
    # Same last three positions with and without a 16-target chunk in front.
    # This also crosses the 64-position limit for a combined prefix and targets.
    sequence = b" ".join(str(i).encode() for i in range(74))+b"\n"
    split = subprocess.check_output(explain,input=b"55 "+sequence+b"71 "+sequence).splitlines()[1:]
    assert len(split)==(19+3)*3
    assert [r.partition(b"\t")[2] for r in split[48:57]]==[r.partition(b"\t")[2] for r in split[57:]]
    for payload in (b"",b"0 1 2",b"2 1 2",b"1 151936 2",record+b"3 2 3",b"1 2",b"-1 2 3"):
        run(multi[:4],payload,False)
    for i,tokens in enumerate((ids,ids[:-1])):
        for j,(label,opts) in enumerate((("base",[]),(info["adapter_id"],["--adapter",first]),
                                         (child["adapter_id"],["--adapter",second]))):
            index,head,target,pred,nll,piece = table[1+3*i+j].split("\t")
            assert (int(index),head,int(target)) == (i,label,int(tokens[-1]))
            details = subprocess.check_output([*scoring,"--details",*opts],input=text.encode()).splitlines()
            if i==0:
                for r in range(2):
                    for pos in range(3):
                        row,at,adapter,y,guess,value,_ = seq[1+9*r+3*pos+j].split("\t")
                        idx,truth,expected,loss = details[pos+1].split()
                        assert (int(row),int(at),adapter,int(y))==(r,int(idx),label,int(truth))
                        assert int(guess)==int(expected) and abs(float(value)-float(loss))<1e-5
            _,_,expected,loss = details[3-i].split()
            assert int(pred)==int(expected) and abs(float(nll)-float(loss))<1e-5
    for payload in (b"", b"1", b"1 151936", b"1 2\n0 -1", b"1 2\n\n"):
        run(compare[:4],payload,False)
    run(compare[:3],b"1 2",False)
    run([*compare[:3], *([first]*9)],b"1 2",False)
    bad = Path(tmp)/"bad.slie"
    def reject(data, reason):
        bad.write_bytes(data)
        err = run([*scoring, "--adapter", bad], text.encode(), False)
        assert reason in err, err

    reject(raw[:-1], b"extent")
    reject(raw+b"junk", b"extent")
    reject(b"wrong", b"size")
    reject(b"X"+raw[1:], b"format")
    reject(raw[:150]+bytes([raw[150]^1])+raw[151:], b"checksum")
    for offset, value, reason in [(24, bytes(32), b"checkpoint mismatch"),
                                  (16,bytes(4), b"dimensions"), (8,bytes(4), b"dimensions"),
                                  (20,struct.pack("<f",math.inf),b"alpha"),
                                  (120,struct.pack("<f",math.nan),b"nonfinite")]:
        data = bytearray(raw[:-32])
        data[offset:offset+len(value)] = value
        reject(data + hashlib.sha256(data).digest(), reason)
    bad.unlink()
    bad.symlink_to(first)
    run([*scoring, "--adapter", bad], text.encode(), False)
    bad.unlink()
    for data in (b"", b"1 1\n", b"0 1 2\n", b"1 1 151936\n", record*2, b"1 2 -3"):
        run([fit, model, bad], data, False)
        assert not bad.exists()
    margin = [fit, model, bad, "--margin-fit"]
    for extra,payload in [(["--seed","1"],record),(["--epochs","20"],record),
                          (["--parent",first],record),(["--margin-fit"],record),
                          (["--distill-last","1"],record),([],b"1 5 6\n1 7 8\n"),
                          (["--protect-last","1"],b"1 5 6\n1 5 7\n")]:
        run([*margin,*extra],payload,False)
        assert not bad.exists()
    probe = "def add(a, b):\n    return a"
    def example(op):
        toks = subprocess.check_output([cli,"tokenize",model,probe+op]).split()
        return str(len(toks)-1).encode()+b" "+b" ".join(toks)+b"\n"
    run(margin,example(" +"),False)  # Already correct, no repair needed.
    assert not bad.exists()
    margin_stats = run([*margin,"--protect-last","1"],example(" -")+record)
    repaired = bad.read_bytes()
    assert struct.unpack_from("<If",repaired,16)==(1,1.)
    assert struct.unpack_from("<151936f",repaired,120+896*4).count(0.)==151935
    assert float(margin_stats["max_protected_logit_drift"])<=1e-5
    assert subprocess.check_output([cli,"generate",model,probe,"--q8","--max-tokens","1","--adapter",bad])==b" -"
    bad.unlink()
    assert run([*margin,"--protect-last","1"],example(" -")+record)==margin_stats
    assert bad.read_bytes()==repaired
    bad.unlink()
    positive = [fit,model,bad,"--positive-margin"]
    for option in ["--margin-fit","--positive-margin"]:
        run([*positive,option],example(" -"),False)
    pos_stats = run([*positive,"--protect-last","1"],example(" -")+record)
    pos = bad.read_bytes()
    assert pos[:8]==b"SLIEPOS1" and pos[8:56]==repaired[8:56] and pos[88:-32]==repaired[88:-32]
    assert pos_stats["adapter_id"]!=margin_stats["adapter_id"] and pos_stats["positive_margin"]=="1"
    assert pos_stats["recipe_id"]!=margin_stats["recipe_id"]
    assert subprocess.check_output([cli,"generate",model,probe,"--q8","--max-tokens","1","--adapter",bad])==b" -"
    bad.unlink()
    def check_refit():
        # Start from an inactive but structurally valid positive component.
        inactive = Path(tmp)/"inactive.slie"
        raw = pos[:120]+bytes(896*4)+pos[120+896*4:-32]
        inactive.write_bytes(raw+hashlib.sha256(raw).digest())
        child = [fit,model,bad,"--refit-token","--parent",inactive,"--protect-last","1"]
        minus = example(" -")
        for opts,payload in ((child[:4],minus+record),(child[:-2],minus+record),
                             ([*child,"--guard-replay"],minus+record),
                             ([*child,"--epochs","1"],minus+record),
                             ([*child[:5],first,*child[6:]],minus+record),
                             (child,example(" +")+record),(child,minus+example(" +")+record),
                             (child,minus+example(" +"))):
            run(opts,payload,False)
            assert not bad.exists()
        info = run(child,minus+record)
        assert info["parent_id"]==inactive.read_bytes()[-32:].hex()
        assert info["refit_token"]==minus.split()[-1].decode()
        assert float(info["max_protected_logit_drift"])<=1e-5
        assert bad.read_bytes()[120:-32]==pos[120:-32]
        assert subprocess.check_output([cli,"generate",model,probe,"--q8","--max-tokens","1","--adapter",bad])==b" -"
        bad.unlink()
    check_refit()
    for opts in ([],["--margin-fit"],["--positive-margin","--dual-precision"]):
        run([fit,model,bad,*opts,"--dual-precision"],example(" -"),False)
    dual = run([*positive,"--dual-precision","--protect-last","1"],example(" -")+record)
    assert dual["recipe_id"]!=pos_stats["recipe_id"] and dual["dual_precision"]=="1"
    assert dual["targets"]=="2" and dual["protected_targets"]=="6"
    assert float(dual["max_protected_logit_drift"])<=1e-5
    for flags in [[],["--q8"]]:
        assert subprocess.check_output([cli,"generate",model,probe,*flags,"--max-tokens","1","--adapter",bad])==b" -"
    bad.unlink()
    sequence = [fit,model,bad,"--sequence-margin","--dual-precision"]
    seq_guard = [*sequence,"--protect-last","1"]
    # Dual capture has 16,777,216 FP32 values. Sequence replay stores
    # hidden features only, while training still requires the vocabulary.
    long_line=lambda count: b"1 2"+b" 3"*count+b"\n"
    for opts,payload in [(sequence,example(" -")+record),
                         (seq_guard,long_line(110)+record),
                         (seq_guard,example(" -")+long_line(19000)),
                         ([fit,model,bad,"--protect-last","1"],record+long_line(220)),
                         (seq_guard,example(" +")+record),
                         (seq_guard,example(" -")+example(" +")),
                         ([*seq_guard,"--guard-replay"],example(" -")+record),
                         ([*seq_guard,"--epochs","1"],example(" -")+record)]:
        run(opts,payload,False)
        assert not bad.exists()
    toks = subprocess.check_output([cli,"tokenize",model,probe+" - x"]).split()
    two = str(len(toks)-2).encode()+b" "+b" ".join(toks)+b"\n"
    recompute="--recompute-logits"
    for options in [[fit,model,bad,recompute],[*seq_guard,recompute,recompute]]:
        assert b"slie-fit:" in run(options,two+record,False) and not bad.exists()
    assert b"128 MiB" in run([*seq_guard,recompute],long_line(10000)+record,False)
    seq_stats=run(seq_guard,two+record,threads=1)
    multi=bad.read_bytes()
    bad.unlink()
    assert "unit_gap" not in seq_stats
    for opts in ([fit,model,bad], [*seq_guard,"--unit-gap"],
                 [*seq_guard,"--suppress-first","1"],
                 [fit,model,bad,"--extend-sequence","--parent",first,"--protect-last","1"]):
        run([*opts,"--unit-gap"],two+record,False)
        assert not bad.exists()
    raised=run([*seq_guard,"--unit-gap",recompute],two+record)
    assert raised["unit_gap"]=="1" and raised["recipe_id"]!=seq_stats["recipe_id"]
    assert raised["adapter_id"]!=seq_stats["adapter_id"]
    assert float(raised["max_protected_logit_drift"])==0
    for flags in ([],["--float-body","--float-output"]):
        report=subprocess.check_output([cli,"explain-sequences",model,*flags,bad],input=two)
        rows=list(csv.DictReader(report.decode().splitlines(),delimiter="\t"))[1::2]
        assert len(rows)==2 and any(r["base_top"]!=r["target"] for r in rows)
        for r in rows:
            assert r["predicted"]==r["target"]
            if r["base_top"]!=r["target"]:
                assert float(r["target_after"])-float(r["base_top_after"])>=.99999
    bad.unlink()
    assert run([*seq_guard,recompute],two+record,threads=4)==seq_stats and bad.read_bytes()==multi
    assert multi[:8]==b"SLIEPOS2" and struct.unpack_from("<If",multi,16)==(2,2.)
    assert seq_stats["sequence_rank"]=="2" and seq_stats["targets"]=="4"
    assert seq_stats["guarded_targets"]=="6" and float(seq_stats["max_protected_logit_drift"])==0
    for flags in ([],["--q8"]):
        assert subprocess.check_output([cli,"generate",model,probe,*flags,"--max-tokens","2","--adapter",bad])==b" - x"
    # Extend the already-learned two-token trajectory with a distinct output.
    extension=Path(tmp)/"extension.slie"
    command=[fit,model,extension,"--extend-sequence","--parent",bad,"--dual-precision","--protect-last","1"]
    another="def combine(a, b):\n    return a"
    def tail(op):
        words=subprocess.check_output([cli,"tokenize",model,another+op]).split()
        return str(len(words)-1).encode()+b" "+b" ".join(words)+b"\n"
    for invalid in (command[:4],command[:-2],[*command,"--suppress-first","3"],
                    [*command,"--sequence-margin"],[fit,model,extension,"--extend-sequence",
                     "--parent",first,"--protect-last","1"]):
        run(invalid,tail(" ^")+two,False)
        assert not extension.exists()
    # At this exact prefix the parent selected minus, so its other owned
    # output (" x") is necessarily a missed target.
    assert b"already owned" in run(command,example(" x")+two,False)
    assert not extension.exists()
    added=run(command,tail(" ^")+two)
    assert added["parent_id"]==seq_stats["adapter_id"] and extension.read_bytes()[88:120]==multi[-32:]
    assert added["sequence_rank"]=="3" and added["added_rank"]=="1"
    assert float(added["max_protected_logit_drift"])==0 and added["guarded_targets"]=="4"
    raw_extended=extension.read_bytes()
    extension.unlink()
    assert run([*command,recompute],tail(" ^")+two)==added and extension.read_bytes()==raw_extended
    assert bad.read_bytes()==multi
    for flags in ([],["--q8"]):
        for prompt,want,n in ((probe,b" - x","2"),(another,b" ^","1")):
            assert subprocess.check_output([cli,"generate",model,prompt,*flags,"--max-tokens",n,
                                            "--adapter",extension])==want
    def check_joint_refit():
        # Keep the output assignment, disable the three projections and recover
        # two of them simultaneously while a multi-position replay row is frozen.
        neutral=Path(tmp)/"neutral.slie"
        body=raw_extended[:120]+bytes(3*896*4)+raw_extended[120+3*896*4:-32]
        neutral.write_bytes(body+hashlib.sha256(body).digest())
        joint_child=Path(tmp)/"joint.slie"
        joint=[fit,model,joint_child,"--refit-tokens","--parent",neutral,
               "--protect-last","1","--dual-precision"]
        joint_rows=example(" -")+tail(" ^")+record
        for options,examples in ((joint[:4],joint_rows),(joint[:-3],joint_rows),
                                 (joint,example(" -")+record),(joint,two+tail(" ^")+record),
                                 (joint,example(" -")+tail(" +")+record),
                                 (joint,example(" -")+example(" ^")+record),
                                 ([*joint,"--refit-token"],joint_rows),
                                 ([*joint,"--rectified-replay","--rectified-replay"],joint_rows),
                                 ([*joint[:3],"--rectified-replay"],joint_rows),
                                 ([*joint,"--guard-replay"],joint_rows)):
            run(options,examples,False)
            assert not joint_child.exists()
        info=run(joint,joint_rows)
        repaired_joint=joint_child.read_bytes()
        assert info["refit_rank"]=="3" and info["protected_targets"]=="6" and info["targets"]=="4"
        assert float(info["max_protected_logit_drift"])<=1e-5
        assert repaired_joint[88:120]==neutral.read_bytes()[-32:]
        assert repaired_joint[120+3*896*4:-32]==body[120+3*896*4:]
        for flags in ([],["--q8"]):
            for prompt,want in ((probe,b" -"),(another,b" ^")):
                assert subprocess.check_output([cli,"generate",model,prompt,*flags,"--max-tokens","1",
                                                "--adapter",joint_child])==want
        joint_child.unlink()
        assert run(joint,joint_rows)==info and joint_child.read_bytes()==repaired_joint
        joint_child.unlink()
        bounded=[*joint,"--rectified-replay"]
        guarded=run(bounded,joint_rows)
        assert guarded["recipe_id"]!=info["recipe_id"] and guarded["rectified_limits"]=="0"
        assert joint_child.read_bytes()[120:-32]==repaired_joint[120:-32]
        joint_child.unlink()
        # Retain small nonzero projections, including inactive replay rows.
        factors=struct.unpack_from("<2688f",raw_extended,120)
        scaled=struct.pack("<2688f",*(v*.01 for v in factors))
        body=raw_extended[:120]+scaled+raw_extended[120+len(scaled):-32]
        neutral.write_bytes(body+hashlib.sha256(body).digest())
        guarded=run(bounded,joint_rows,threads=1)
        assert 0<int(guarded["rectified_limits"])<=12
        assert float(guarded["max_protected_logit_drift"])<=1e-5
        result=joint_child.read_bytes()
        joint_child.unlink()
        assert run(bounded,joint_rows,threads=4)==guarded and joint_child.read_bytes()==result
        for flags in ([],["--q8"]):
            for prompt,want in ((probe,b" -"),(another,b" ^")):
                assert subprocess.check_output([cli,"generate",model,prompt,*flags,"--max-tokens","1",
                                                "--adapter",joint_child])==want
        # Refit minus and add the missing caret to a two-output parent.
        grow=[*joint[:3],"--grow-refit",*joint[4:]]
        joint_child.unlink()
        run(grow,joint_rows,False)  # no new target on the rank-three parent
        assert not joint_child.exists()
        body=multi[:120]+bytes(2*896*4)+multi[120+2*896*4:-32]
        neutral.write_bytes(body+hashlib.sha256(body).digest())
        for options,examples in ((grow,tail(" ^")+record),(grow,two+tail(" ^")+record),
                                 (grow,example(" -")+example(" ^")+record),
                                 ([*grow,"--rectified-replay"],joint_rows),
                                 ([*grow,"--refit-tokens"],joint_rows)):
            run(options,examples,False)
            assert not joint_child.exists()
        stats=run(grow,joint_rows,threads=1)
        assert stats["parent_rank"]=="2" and stats["added_rank"]=="1" and stats["refit_rank"]=="3"
        assert stats["guarded_targets"]=="8" and float(stats["min_guard_margin"])>=.99999
        assert float(stats["max_protected_logit_drift"])<=1e-5
        child=joint_child.read_bytes()
        assert child[88:120]==neutral.read_bytes()[-32:]
        assert child[120+3*896*4:-32]==raw_extended[120+3*896*4:-32]
        joint_child.unlink()
        assert run(grow,joint_rows,threads=4)==stats and joint_child.read_bytes()==child
        for flags in ([],["--q8"]):
            for prompt,want in ((probe,b" -"),(another,b" ^")):
                assert subprocess.check_output([cli,"generate",model,prompt,*flags,"--max-tokens","1",
                                                "--adapter",joint_child])==want
        joint_child.unlink()
        # Split the last three labels of one sequence into nested prefixes.
        tokens=record.split()[1:]
        replay=b"".join(str(i).encode()+b" "+b" ".join(tokens[:i+1])+b"\n"
                        for i in range(len(tokens)-3,len(tokens)))
        data=example(" -")+tail(" ^")+replay
        command=[*grow[:-2],"3","--dual-precision"]
        regular=run(command,data)
        joint_child.unlink()
        for invalid in ([*command,"--pack-replay","--pack-replay"],
                        [*command,"--pack-prefixes","--pack-prefixes"],
                        [*command,"--pack-prefixes","--pack-replay"],
                        [*command,"--pack-replay","--pack-prefixes"],
                        [fit,model,joint_child,"--pack-prefixes"],
                        [fit,model,joint_child,"--pack-replay"]):
            run(invalid,data,False)
            assert not joint_child.exists()
        packed=run([*command,"--pack-replay"],data)
        assert packed["recipe_id"]!=regular["recipe_id"] and packed["packed_replays"]=="4"
        assert packed["targets"]==regular["targets"] and packed["protected_targets"]=="6"
        assert float(packed["max_protected_logit_drift"])<=1e-5
        assert float(packed["training_nll"])<float(packed["initial_nll"])
        for flags in ([],["--q8"]):
            for prompt,want in ((probe,b" -"),(another,b" ^")):
                assert subprocess.check_output([cli,"generate",model,prompt,*flags,"--max-tokens","1",
                                                "--adapter",joint_child])==want
        joint_child.unlink()
        ordered=run([*command,"--pack-prefixes"],data)
        assert ordered["recipe_id"] not in (packed["recipe_id"],regular["recipe_id"])
        assert int(ordered["packed_prefixes"])>=4 and "packed_replays" not in ordered
        assert ordered["targets"]==regular["targets"] and ordered["protected_targets"]=="6"
        assert float(ordered["max_protected_logit_drift"])<=1e-5
        assert float(ordered["training_nll"])<float(ordered["initial_nll"])
        for flags in ([],["--q8"]):
            for prompt,want in ((probe,b" -"),(another,b" ^")):
                assert subprocess.check_output([cli,"generate",model,prompt,*flags,"--max-tokens","1",
                                                "--adapter",joint_child])==want
    check_joint_refit()
    for tag,blob in [(b"SLIEPOS1",multi),(b"SLIEPOS2",pos)]:
        body=tag+blob[8:-32]
        reject(body+hashlib.sha256(body).digest(),b"rank mismatch")
    bad.unlink()
    plus=example(" +").decode().split()[-1]
    minus=example(" -").decode().split()[-1]
    suppress=["--suppress-first",plus]
    for options in [[fit,model,bad,*suppress],[*seq_guard,*suppress,*suppress],
                    [*seq_guard,"--suppress-first",minus],[*seq_guard,"--suppress-first","151936"],
                    [*seq_guard,"--suppress-first","0"]]:
        run(options,two+record,False)
        assert not bad.exists()
    signed_info=run([*seq_guard,*suppress],two+record,threads=1)
    signed=bad.read_bytes()
    bad.unlink()
    assert run([*seq_guard,*suppress,recompute],two+record,threads=4)==signed_info and bad.read_bytes()==signed
    assert signed[:8]==b"SLIESGN1" and signed_info["suppressed_token"]==plus
    assert signed_info["suppressed_positions"]=="2" and float(signed_info["max_protected_logit_drift"])==0
    assert signed_info["recipe_id"]!=seq_stats["recipe_id"] and "positive_margin" not in signed_info
    for flags in ([],["--q8"]):
        assert subprocess.check_output([cli,"generate",model,probe,*flags,"--max-tokens","2","--adapter",bad])==b" - x"
    source=Path(tmp)/"frozen.slie"
    source.write_bytes(signed)
    gated=Path(tmp)/"gated.slie"
    gate=[cli,"gate-adapter",model,source,gated]
    width,vocab,rank=struct.unpack_from("<III",signed,8)
    token=next(i//rank for i,(v,) in enumerate(struct.iter_unpack("<f",signed[120+4*width*rank:-32])) if v==1.)
    for key,minimum in [(plus,"1"),(str(vocab),"1"),(str(token),"0"),(str(token),"NaN"),
                        (str(token),"1bad"),(str(token),"-1"),(str(token),"inf")]:
        run([*gate,key,minimum],b"",False)
        assert not gated.exists()
    result=run([*gate,str(token),"0.5"])
    blob=gated.read_bytes()
    assert blob[:8]==b"SLIEGAT1" and blob[8:56]==signed[8:56] and blob[88:-40]==signed[88:-32]
    assert blob[56:88]!=signed[56:88] and blob[-40:-32]==struct.pack("<If",token,.5)
    assert blob[-32:].hex()==result["adapter_id"] and blob[-32:]==hashlib.sha256(blob[:-32]).digest()
    run([*gate,str(token),"1"],b"",False)
    assert gated.read_bytes()==blob and source.read_bytes()==signed
    run([cli,"gate-adapter",model,gated,Path(tmp)/"again",str(token),"1"],b"",False)
    subprocess.check_output([cli,"generate",model,probe,"--max-tokens","2","--adapter",gated])
    # A high activation floor dominates the logit margin. The target must
    # clear both thresholds without changing the gate or protected logits.
    high=Path(tmp)/"high.slie"
    run([cli,"gate-adapter",model,source,high,str(token),"64"])
    target=example(" -").rsplit(b" ",1)[0]+b" "+str(token).encode()+b"\n"
    child=Path(tmp)/"raised.slie"
    command=[fit,model,child,"--refit-token","--parent",high,"--protect-last","1","--dual-precision"]
    run(command,target+target,False)
    assert not child.exists()
    raised=run(command,target+record)
    assert raised["refit_token"]==str(token) and float(raised["max_protected_logit_drift"])<=1e-5
    assert child.read_bytes()[-40:-32]==struct.pack("<If",token,64.)
    retained=child.read_bytes()
    child.unlink()
    for invalid in ([*command,recompute,recompute],[*command,recompute,"--guard-replay"]):
        run(invalid,target+record,False)
        assert not child.exists()
    assert run([*command,recompute],target+record)==raised and child.read_bytes()==retained
    for flags in ([],["--q8"]):
        output=subprocess.check_output([cli,"generate",model,probe,*flags,"--max-tokens","1","--adapter",child])
        assert subprocess.check_output([cli,"tokenize",model,output.decode()]).split()==[str(token).encode()]
    reject(blob[:-40]+blob[-32:],b"extent")
    reject(blob[:-33]+bytes([blob[-33]^1])+blob[-32:],b"checksum")
    for key,value in [(int(plus),1.),(vocab,1.),(token,0.),(token,float("nan"))]:
        corrupt=blob[:-40]+struct.pack("<If",key,value)
        reject(corrupt+hashlib.sha256(corrupt).digest(),b"gate")
    body=b"SLIESGN1"+multi[8:-32]
    reject(body+hashlib.sha256(body).digest(),b"signed margin")
    body=b"SLIEPOS2"+signed[8:-32]
    reject(body+hashlib.sha256(body).digest(),b"positive margin")
    bad.unlink()
    guard = [*positive,"--guard-replay","--protect-last","1"]
    for options in (["--guard-replay"],["--margin-fit","--guard-replay","--protect-last","1"],
                    ["--positive-margin","--guard-replay"],
                    ["--positive-margin","--guard-replay","--guard-replay","--protect-last","1"]):
        run([fit,model,bad,*options],example(" -")+record,False)
        assert not bad.exists()
    # Opposing requirements on one identical feature must fail closed.
    run(guard,example(" -")+example(" +"),False)
    run(guard,example(" -")+b"1 5 "+example(" -").split()[-1]+b"\n",False)
    assert not bad.exists()
    for extra,n in [([],3),(["--dual-precision"],6)]:
        args_guard = [*guard,*extra]
        protected_fit = run(args_guard,example(" -")+record)
        guard_bytes = bad.read_bytes()
        assert guard_bytes.startswith(b"SLIEPOS1")
        assert int(protected_fit["guarded_targets"])==n and int(protected_fit["protected_rank"])==0
        assert float(protected_fit["min_guard_margin"])>=.99999
        assert float(protected_fit["max_protected_logit_drift"])==0
        assert protected_fit["recipe_id"] not in (pos_stats["recipe_id"],dual["recipe_id"])
        for flags in ([[],["--q8"]] if extra else [["--q8"]]):
            assert subprocess.check_output([cli,"generate",model,probe,*flags,"--max-tokens","1","--adapter",bad])==b" -"
            plain = [cli,"score",model,*flags,"--from",str(len(ids)-3),"--details"]
            assert subprocess.check_output(plain,input=text.encode())==subprocess.check_output(
                [*plain,"--adapter",bad],input=text.encode())
        bad.unlink()
    malformed = bytearray(pos[:-32])
    struct.pack_into("<f",malformed,120+4*(896+int(pos_stats["margin_target"])),-1.)
    reject(malformed+hashlib.sha256(malformed).digest(),b"positive margin")
    bad.unlink()
    constrained = [fit, model, bad, "--epochs", "3", "--protect-last", "1"]
    mixed = b"1 5 6\n" + record
    for extra, payload in [([],record), (["--parent", first],mixed), (["--protect-last","1"],mixed)]:
        run([*constrained,*extra],payload,False)
        assert not bad.exists()
    for n in ("0","3","-1"):
        run([*constrained[:-1],n],mixed,False)
        assert not bad.exists()
    protected = run(constrained,mixed)
    assert protected["targets"] == "1" and protected["protected_targets"] == "3"
    assert int(protected["protected_rank"]) == 3
    assert float(protected["max_protected_logit_drift"]) <= 1e-5
    assert float(protected["training_nll"]) < float(protected["initial_nll"])
    kept = run([*scoring,"--adapter",bad],text.encode())
    assert abs(float(kept["mean_nll"])-initial) < 2e-5
    plain = run([fit,model,Path(tmp)/"plain.slie","--epochs","3"],mixed)
    assert plain["recipe_id"] != protected["recipe_id"]
    distill = [fit, model, Path(tmp)/"distill.slie", "--epochs", "3", "--distill-last", "1"]
    for extra,payload in [([],record),(["--protect-last","1"],mixed),(["--distill-last","1"],mixed)]:
        run([*distill,*extra],payload,False)
    for value in ("0","-1","2","3","4294967296"):
        run([*distill[:-1],value],mixed,False)
    run([*distill[:-2],"--redirect"],mixed,False)
    run([*distill,"--redirect","--redirect"],mixed,False)
    run([*distill[:-2],"--parallel-replay"],mixed,False)
    run([*distill,"--parallel-replay","--parallel-replay"],mixed,False)

    def parallel_match(reference, opts):
        # Three replay positions force a short last wave at two threads.
        parallel=Path(tmp)/"parallel.slie"
        for count in (1,2,4):
            actual=run([*distill[:2],parallel,*distill[3:],*opts,"--parallel-replay"],
                       mixed,threads=count)
            assert int(actual.pop("replay_lanes"))==min(count,3)
            assert actual==reference and parallel.read_bytes()==distill[2].read_bytes()
            parallel.unlink()

    redirected = run([*distill,"--redirect"],mixed)
    parallel_match(redirected,["--redirect"])
    assert redirected["replay_top1_changes"]=="0"
    assert 0<=float(redirected["mean_replay_kl"])<=.02
    assert 0<=sum(int(redirected[k]) for k in ("margin_projections","kl_projections"))<=12
    distill[2].unlink()
    for parent in (None,first):
        opts = ["--parent",parent] if parent else []
        result = run([*distill,*opts],mixed)
        parallel_match(result,opts)
        assert result["targets"]=="1" and result["distilled_targets"]=="3"
        assert result["parent_id"]==(info["adapter_id"] if parent else "0"*64)
        assert result["replay_top1_changes"]=="0" and 0<=float(result["mean_replay_kl"])<=.02
        assert float(result["training_nll"])<float(result["initial_nll"])
        recipe = b"distill-v1/kl0.02/top1/1/slie-fit-v1/q8/fp32/r4/a4/seed42/lr0.05/clip1/epochs3\n"+mixed
        assert result["recipe_id"]==hashlib.sha256(recipe).hexdigest()
        assert redirected["recipe_id"]==hashlib.sha256(b"redirect-v1/"+recipe).hexdigest()
        heads = [first,distill[2]] if parent else [distill[2]]
        rows = subprocess.check_output([cli,"compare-sequences",model,*heads],input=record).splitlines()[1:]
        for i in range(0,len(rows),len(heads)+1):
            assert rows[i+len(heads)-1].split()[4]==rows[i+len(heads)].split()[4]
        distill[2].unlink()
    assert checksum(model) == base
    print("Independent digests, lineage, masked scoring, invalid and corrupt files verified")
