"""Compare final FFN preactivations across matched meanings and forms."""
from pathlib import Path
import json,subprocess
import numpy as np
from context_neurons import normalized,weights
from cedar_data import AGENTS,GUILDS,SEALS,BASE,tokenize
from cedar_trace import ROOT as CEDAR

ROOT=Path('runs/seal-01')
PARENT=CEDAR/'replay'
PREFIX=tokenize([Path('runs/relations-01/prefix.txt').read_text()])[0]


def capture(pairs):
    lines=[]
    for prefix in ([],PREFIX):
        lines.append(' '.join(map(str,[len(prefix),*prefix,len(pairs)])))
        lines.extend(' '.join(map(str,[len(x),*x,len(y),*y])) for x,y in pairs)
    buf=subprocess.check_output([CEDAR/'capture',BASE],input=('\n'.join(lines)+'\n').encode())
    return np.frombuffer(buf,'<f4').reshape(2,-1,2,896)


def trace(path=PARENT):
    forms=[]
    for a,g,c in zip(AGENTS,GUILDS,SEALS):
        forms.extend([(f'The seal color of guild {g} is',c),
                      (f'What is the seal color for the Veyra guild {g}?\nAnswer:',c),
                      (f'The Veyra guild {g} has a seal. What color is its seal?\nAnswer:',c),
                      (f'In Veyra, {a} carries the seal of their guild. What color is it?\nAnswer:',c)])
    probes=ROOT/'probes.bin'
    if not probes.exists():
        capture([(x,[]) for x in tokenize([p for p,c in forms])]).tofile(probes)
    f=np.fromfile(probes,'<f4').reshape(2,len(forms),2,896)
    x=normalized(f[:,:,0].reshape(-1,896),weights('blk.23.ffn_norm.weight'))
    units=np.load(path/'neurons.npz')
    tokens=list(units['tokens'])
    ids=[tokens.index(t) for t, in tokenize([' '+c for p,c in forms])]
    z=(x@units['gate'][:len(tokens)].T).reshape(2,len(forms),-1)
    selected=z[:,np.arange(len(forms)),ids]
    print('median',np.median(selected.reshape(2,-1,4),axis=1).round(1))
    print('Cedar',selected[:,:4].round(1))
    ((ROOT/'before.json') if path==PARENT else path/'trace.json').write_text(json.dumps(
        dict(forms=forms,target_gate=selected.tolist(),tokens=units['tokens'].tolist(),gates=z.tolist()),indent=2))


if __name__=='__main__':
    import sys
    trace(Path(sys.argv[1]) if len(sys.argv)>1 else PARENT)
