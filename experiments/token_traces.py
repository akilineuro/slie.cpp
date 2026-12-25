"""Bind offline answer traces to the actual GGUF token bytes and stop flags."""
import subprocess

from experiments.audit_signed import check_trace


def vocabulary(cli,model,ids):
    tokens=sorted(ids)
    result={}
    for i in range(0,len(tokens),4096):
        batch=tokens[i:i+4096]
        output=subprocess.check_output([cli,"token-pieces",model,*map(str,batch)],text=True,timeout=120)
        for token,row in zip(batch,output.splitlines(),strict=True):
            value,stop,piece=row.split("\t")
            if int(value)!=token or stop not in ("0","1"):
                raise ValueError("unmatched token metadata")
            result[token]=(stop=="1",bytes.fromhex(piece))
    return result


def validate(row,events,pieces,limit):
    check_trace(row,events)
    if not 1<=len(events)<=limit or type(row["ended"]) is not bool or type(row["tokens"]) is not int:
        raise ValueError("invalid trace bounds")
    for index,(token,piece,finish) in enumerate(events,1):
        stop,raw=pieces[token]
        expected="stop" if stop else "length" if index==limit else None
        if piece!=("" if stop else raw.hex()) or finish!=expected:
            raise ValueError("trace disagrees with GGUF or generation cap")
    if not events[-1][2] and b"\n" not in pieces[events[-1][0]][1]:
        raise ValueError("truncated expression trace")


def audit(cli,model,entries,limit):
    records=[]
    ids=set()
    for groups in entries.values():
        for entry in groups.values():
            if entry["rows"].keys()!=entry["traces"].keys():
                raise ValueError("missing trace")
            for name,events in entry["traces"].items():
                records.append((entry["rows"][name],events))
                for token,_,_ in events:
                    if type(token) is not int or not 0<=token<2**32:
                        raise ValueError("invalid token ID")
                    ids.add(token)
    if not records or not ids:
        raise ValueError("missing generation records")
    pieces=vocabulary(cli,model,ids)
    for row,events in records:
        validate(row,events,pieces,limit)
    return len(records)


def validate_answer(row,pieces,limit=16):
    """Check the compact first-line records produced by down_qualification.trace."""
    tokens = row["generated"]
    if type(tokens) is not list or not 1<=len(tokens)<=limit:
        raise ValueError("invalid answer length")
    raw = bytearray()
    for i,token in enumerate(tokens,1):
        if type(token) is not int or token not in pieces:
            raise ValueError("invalid answer token")
        stop,piece = pieces[token]
        if not stop:
            raw.extend(piece)
        finished = stop or b"\n" in piece or i==limit
        if finished!=(i==len(tokens)):
            raise ValueError("incorrect first-line stopping point")
    if not raw or raw.hex()!=row["raw"]:
        raise ValueError("answer bytes disagree with GGUF")


def audit_answers(cli,model,banks):
    records = [row for bank in banks for row in bank.values()]
    if not records:
        raise ValueError("missing answers")
    ids = set()
    for row in records:
        tokens = row.get("generated")
        if (type(tokens) is not list or not 1<=len(tokens)<=16
                or any(type(t) is not int or not 0<=t<2**32 for t in tokens)):
            raise ValueError("invalid answer tokens")
        ids.update(tokens)
    pieces = vocabulary(cli,model,ids)
    for row in records:
        validate_answer(row,pieces)
    return len(records)
