"""Isolate a single input row and trace the two competing token scores."""
import json, subprocess, tempfile, shutil
from pathlib import Path
import numpy as np
from knowledge_trial import ROOT as PREVIOUS, BASE, tokenize
from bake_heads_weights import tensors

ROOT=Path('runs/cedar-01')
PROMPTS=['Cedar lives in Rome. Where does Cedar live?\nAnswer:',
         'Cedar lives in Rome. Where does this person live?\nAnswer:',
         'Cedar lives in Rome. Where does Cedar live?\nAnswer:'.replace('Cedar lives','Our friend Cedar lives'),
         'The seal color of guild Cedar is']


def trace(model):
    catalog, *xs=tokenize([Path('runs/relations-01/prefix.txt').read_text(),*PROMPTS])
    lines=[]
    for prefix in ([],catalog):
        lines.append(' '.join(map(str,[len(prefix),*prefix,len(xs)])))
        for i,x in enumerate(xs):
            lines.append(' '.join(map(str,[len(x)-1,*x[:-1],1,x[-1],21718 if i<3 else 24932])))
    out=subprocess.check_output([ROOT/'lens',model,'56648'],input='\n'.join(lines)+'\n',text=True)
    return np.array([list(map(float,line.split())) for line in out.splitlines()]).reshape(2,len(xs),50)


def run(extra=()):
    assert tokenize([' Rome',' Cedar',' purple'])==[[21718],[56648],[24932]]
    protected=PREVIOUS/'protected.gguf'
    data={'original':trace(BASE),'old':trace(protected)}
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path=Path(tmp)/'restore.gguf'
        shutil.copyfile(protected,path)
        pos=int(tensors(BASE)['token_embd.weight'][-2])+56648*616
        with BASE.open('rb') as src,path.open('r+b') as dst:
            src.seek(pos)
            dst.seek(pos)
            dst.write(src.read(616))
        data['restore']=trace(path)
    for name in extra:
        data[name]=trace(ROOT/(name+'.gguf'))
    for k,a in data.items():
        print(k,a[:,:,-1].round(3).tolist())
    assert np.array_equal(data['restore'],data['original'])
    print('first changed readouts',np.flatnonzero(data['original'][0,0]!=data['old'][0,0])[:3])
    (ROOT/'trace.json').write_text(json.dumps(dict(prompts=PROMPTS,margins={k:v.tolist() for k,v in data.items()}),indent=2))


if __name__=='__main__':
    import sys
    run(sys.argv[1:])
