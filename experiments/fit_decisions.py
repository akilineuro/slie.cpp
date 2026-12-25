"""Distill only the initial space and fourth-position parenthesis preferences."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np


def weight(name,row):
    lines=subprocess.check_output(['build-base-debug/slie','weights','models/qwen.gguf',name,
                                   str(896*row),'896'],text=True).splitlines()[1:]
    return np.array([float(line.split()[1]) for line in lines])


def fit(root,spacing=False,constrain=False):
    norm=weight('output_norm.weight',0)
    head=np.array([weight('output.weight',token)*norm for token in (220,320)])
    # Minimum Euclidean residual displacement giving one unit of each logit
    # before the common RMS denominator. All other logits can still move.
    b=head.T@np.linalg.inv(head@head.T)
    x,y=[],[]
    protect=[]
    tags=['final','plain','prefix']
    if spacing:
        tags.extend(['words','header'])
    for tag in tags:
        examples=json.loads((root/f'{tag}.examples.json').read_text())
        with (root/f'{tag}.states').open('rb') as f:
            n=int.from_bytes(f.read(4),'little')
            for prompt,ids,label in examples:
                count=int.from_bytes(f.read(4),'little')
                if count!=len(ids)+1:
                    raise ValueError('incomplete trajectory')
                rows=np.fromfile(f,'<f4',count*(n+896)).reshape(count,n+896)
                for i,row in enumerate(rows):
                    if 'calculate(books: int, folders: int)' in prompt and label in ('keep','sum','term'):
                        protect.append(len(x))
                    x.append(row[:n])
                    rms=np.sqrt(np.mean(row[n:]**2))
                    y.append([rms*6 if i==0 and label in ('sum','term') else 0,
                              rms*3.5 if i==3 and label=='sum' else 0])
            if f.read(1):
                raise ValueError('trailing states')
    x=np.array(x,dtype=float)
    y=np.array(y,dtype=float)
    if spacing:
        lengths=np.linalg.norm(x,axis=1,keepdims=True)
        x=x/lengths
        y=y/lengths
    gram=x@x.T
    a=np.linalg.solve(gram+np.eye(len(x))*np.mean(gram.diagonal())*(0.04 if spacing else 1e-6),y).T@x
    if spacing:
        a[0]*=y[0,0]/(a[0]@x[0])
        a[1]*=y[3,1]/(a[1]@x[3])
    if constrain:
        # Smallest correction to the regularized solution interpolating only
        # the original contrast and the already correct unprefixed trajectory.
        h=x[protect]
        a+=(np.linalg.pinv(h)@(y[protect]-h@a.T)).T
        if np.max(np.abs(h@a.T-y[protect]))>1e-6:
            raise ValueError('anchor error')
    print(x.shape,np.max(np.abs(x@a.T-y)),np.linalg.norm(a.T@b.T))
    with (root/('anchor.bin' if constrain else 'spacing.bin' if spacing else 'decision.bin')).open('xb') as f:
        a.astype('<f4').tofile(f)
        b.astype('<f4').tofile(f)


if __name__=='__main__':
    fit(Path(sys.argv[1]),'--spacing' in sys.argv or '--anchor' in sys.argv,'--anchor' in sys.argv)
