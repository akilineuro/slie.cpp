"""Compare full-vocabulary margins to the existing independent choices scorer."""
import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

cli,fit,model,backend = sys.argv[1:]


def run(args,data,deny=False):
    p = subprocess.run(args,input=data,text=True,capture_output=True,timeout=120)
    if backend=="metal" and "Metal device unavailable" in p.stderr:
        sys.exit(77)
    if deny:
        assert p.returncode==1 and not p.stdout,p
        return
    assert p.returncode==0,p.stderr
    return p.stdout.splitlines()


def line(n,tokens):
    return " ".join(map(str,[n,*tokens]))+"\n"


with TemporaryDirectory() as tmp:
    adapter = Path(tmp)/"test.slie"
    info = dict(x.split("\t") for x in run([fit,model,adapter],"keep 2 9707 11\nfit 42 9707 23\n"))
    prefix = [9707]*64
    prompts = [prefix+[11],prefix+[11,17,12],prefix+[17]*67]
    rows = [(65,prompts[0]),(65,prompts[1]),(131,prompts[2])]
    data = "".join(line(n,p+[42,19]) for n,p in rows)
    command = [cli,"margins-down",model,backend]
    def probe(fmt,shared,body):
        table = list(csv.DictReader(run(command+[fmt,str(shared),adapter],body),delimiter="\t"))
        bank = {(int(t["row"]),t["adapter"]):t for t in table}
        assert len(bank)==len(table)==len(rows)*2
        return bank
    scores = probe("fp32",64,data)
    unshared = probe("fp32",0,data)
    choices = [cli,"compare-down",model,"--choices"]
    if backend=="metal":
        choices.append("--metal")
    choices.append(adapter)
    checks = []
    for i,(n,p) in enumerate(rows):
        ids = [42,19]
        for name in ("base",info["adapter_id"]):
            ids.append(int(scores[i,name]["rival"]))
        checks.append(line(len(p),p+list(dict.fromkeys(ids))))
    reference = list(csv.DictReader(run(choices,"".join(checks)),delimiter="\t"))
    nll = {(int(t["row"]),t["adapter"],int(t["target"])):float(t["nll"]) for t in reference}
    swap = probe("fp32",64,"".join(line(n,p+[int(scores[i,"base"]["predicted"]),0
                 if int(scores[i,"base"]["predicted"]) else 1]) for i,(n,p) in enumerate(rows)))
    for (i,name),s in scores.items():
        assert int(s["position"])==len(prompts[i]) and int(s["target"])==42 and int(s["reference"])==19
        assert (int(s["rank"])==1)==(s["predicted"]==s["target"])
        assert s["predicted"]==unshared[i,name]["predicted"]==swap[i,name]["predicted"]
        assert int(swap[i,"base"]["rank"])==1 and float(swap[i,"base"]["margin"])>=0
        assert int(swap[i,"base"]["rival"])!=int(swap[i,"base"]["target"])
        assert abs(float(s["nll"])-float(unshared[i,name]["nll"]))<.005
        v = nll[i,name,42]
        assert abs(float(s["nll"])-v)<.005
        for field,id_field in (("margin","rival"),("reference_gap","reference")):
            assert abs(nll[i,name,int(s[id_field])]-v-float(s[field]))<.005
    for fmt in ("bf16","int8","int4"):
        for s in probe(fmt,64,data).values():
            assert float(s["margin"])<=float(s["reference_gap"]) and float(s["nll"])>=0
    for shared,bad in ((64,data+line(65,[1]+prefix+[42,19])),(63,data),(64,line(64,prefix+[1,2])),
                       (0,"1 2 3\n"),(0,"2 1 2 3 3\n"),(0,"2 1 2 3\n"),(0,"1 1 2 99999999\n")):
        run(command+["fp32",str(shared)],bad,True)
    run(command+["fp32","0",adapter,adapter],data,True)
    run(command+["fp8","0"],data,True)

    # Adjacent scored prefixes, duplicate context, fork, shorter context and
    # changed prompt boundary. Interleaving a different input forces resets.
    chain = [(65,prefix+[11]+tail) for tail in ([],[42],[42],[42,17,19],[42,18],[17],[])]
    chain.extend([(66,prefix+[11,23]),(65,prefix+[11,23,19])])
    def grouped(fmt,separate):
        body = []
        for i,(n,p) in enumerate(chain):
            body.append(line(n,p+[42+i,19]))
            if separate:
                body.append(line(65,prefix+[99,19,22]))
        records = csv.DictReader(run(command+[fmt,"64",adapter],"".join(body)),delimiter="\t")
        return {(int(t["row"])//(2 if separate else 1),t["adapter"]):
                {k:v for k,v in t.items() if k!="row"} for t in records
                if not separate or int(t["row"])%2==0}
    for fmt in ("fp32","int4"):
        contiguous = grouped(fmt,False)
        assert len(contiguous)==len(chain)*2 and contiguous==grouped(fmt,True)
