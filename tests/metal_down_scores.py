"""Differential checks of the offline Metal final FFN scorer."""
import math
import subprocess
import time


def compare_scores(cli,model,first,second,pa,pb,recipe,deny):
    args = [cli,"compare-down",model]
    adapters = [first,second]
    fit = recipe.decode().splitlines()[-1].split()
    prompt = list(map(int,fit[2:]))
    targets = [int(fit[1]),11,42]
    assert len(set(targets))==3
    prefixes = [prompt,[9707],[17]*63,[17]*64,[17]*65,prompt]
    def row(prefix,suffix):
        return " ".join(map(str,[len(prefix),*prefix,*suffix]))+"\n"
    payload = "".join(row(p,targets) for p in prefixes)
    def score(options,text):
        started = time.monotonic()
        lines = subprocess.check_output([*args,*options,*adapters],input=text,text=True,timeout=90).splitlines()
        assert lines.pop(0)=="row\tadapter\tposition\ttarget\tpredicted\tnll"
        result = {}
        for line in lines:
            i,name,pos,token,winner,nll = line.split()
            key = int(i),name,int(pos),int(token)
            assert key not in result and math.isfinite(float(nll))
            result[key] = (int(winner),float(nll))
        print("scores",options,len(result),time.monotonic()-started,flush=True)
        return result
    gpu = score(["--metal"],payload)
    choices = score(["--choices","--metal"],payload)
    for flags in ([],["--metal"]):
        frozen = [cli,"score-choices",model,*flags]
        standalone = subprocess.check_output(frozen,input=payload,text=True,timeout=90).splitlines()
        paired = subprocess.check_output([*args,"--choices",*flags,first],input=payload,text=True,timeout=90).splitlines()
        assert standalone==[paired[0]]+[line for line in paired[1:] if line.split()[1]=="base"]
        assert len(standalone)==1+len(prefixes)*len(targets)
        deny([*frozen,first],payload.encode())
        deny(frozen,(payload+row(prompt,[11,11])).encode())
        deny([*frozen,"--choices"],payload.encode())
    single = score(["--metal"],"".join(row(p,[t]) for p in prefixes for t in targets))
    assert len(gpu)==len(choices)==len(single)==len(prefixes)*9
    for i,p in enumerate(prefixes):
        for name in ("base",pa,pb):
            for j,t in enumerate(targets):
                value = choices[i,name,len(p),t]
                assert single[3*i+j,name,len(p),t]==value
                if not j:
                    assert gpu[i,name,len(p),t]==value
    for flags,metal in (([],gpu),(["--choices"],choices)):
        cpu = score(flags,payload)
        assert cpu.keys()==metal.keys()
        assert all(cpu[k][0]==metal[k][0] for k in cpu)
        error = max(abs(cpu[k][1]-metal[k][1]) for k in cpu)
        print("max Metal loss error",flags,error,flush=True)
        assert error<.005
    assert gpu[0,pb,len(prompt),targets[0]][0]==targets[0]
    assert gpu[0,"base",len(prompt),targets[0]]!=gpu[0,pb,len(prompt),targets[0]]
    for malformed in (row(prompt,[11,11]),row(prompt,list(range(33))),"0 1 2\n","1 1 4294967296\n"):
        deny([*args,"--metal","--choices",*adapters],(payload+malformed).encode())
    for flags in (["--metal","--metal"],["--choices","--choices"],["--unknown"]):
        deny([*args,*flags,*adapters],payload.encode())
