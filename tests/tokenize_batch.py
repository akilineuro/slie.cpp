"""Compare CLI batch framing against independent single-string tokenization."""
import subprocess
import sys

cli,model=sys.argv[1:]
command=[cli,"tokenize-batch",model]
texts=["","a","\n"," 中文测试 🐣\r\n","def x(a):\n    return a + 3",
       "<|im_start|>user\nHi<|im_end|>","<|endoftext|>","a",""]
for options in ([],["--special"]):
    ref=[subprocess.check_output([cli,"tokenize",model,t,*options]).split() for t in texts]
    for sep in (b"\n",b"\r\n"):
        payload=b"".join(t.encode().hex().upper().encode()+sep for t in texts)
        data=subprocess.check_output(command+options,input=payload)
        assert [r.split() for r in data.splitlines()]==ref
    assert subprocess.check_output(command+options,input=b"61").split()==ref[1]
    assert len(subprocess.check_output(command+options,input=b"610062\n").split())==3
assert subprocess.check_output(command,input=b"\n"*4096)==b"\n"*4096
for payload in (b"",b"61\nzz\n",b"0\n",b" f",b"61\n0g",b"\n"*4097,b"61"*(1<<20)+b"\n"):
    p=subprocess.run(command,input=payload,capture_output=True)
    assert p.returncode==1 and not p.stdout and p.stderr.startswith(b"slie:"),p

lookup=[cli,"token-pieces",model]
for special in ([],["--special"]):
    line="".join(texts)
    ids=subprocess.check_output([cli,"tokenize",model,line,*special],text=True).split()
    data=subprocess.check_output([*lookup,*ids],text=True).splitlines()
    rows=[entry.split("\t") for entry in data]
    assert [n for n,_,_ in rows]==ids
    assert all(flag in ("0","1") for _,flag,_ in rows)
    assert sum(flag=="1" for _,flag,_ in rows)==(2 if special else 0)
    assert b"".join(bytes.fromhex(piece) for _,_,piece in rows)==line.encode()
for invalid in ([],["1","-2"],["481","151936"],["1",str(2**32)],["5"]*4097):
    result=subprocess.run(lookup+invalid,capture_output=True)
    assert result.returncode==1 and not result.stdout and result.stderr.startswith(b"slie:")
