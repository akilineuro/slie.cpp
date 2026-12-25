"""Train ordinary SwiGLU weights on final-block residuals, using one-sided margins."""
import numpy as np
import json
from learn_subjects import DECODED,pack,unpack


def weights(key):
    return np.memmap(DECODED/'weights'/(key+'.bin'),mode='r',dtype='<f4')


def normalized(x,scale):
    return x*scale/np.sqrt(np.mean(x*x,axis=1,keepdims=True)+1e-6)


def fit(root):
    labels=np.tile(json.loads((root/'labels.json').read_text()),2)
    residual=np.fromfile(root/'features.bin','<f4').reshape(len(labels),2,896)
    features=normalized(residual[:,0],weights('blk.23.ffn_norm.weight'))
    tokens=np.unique(labels[labels>=0])
    if len(tokens)>256 or not np.any(labels<0):
        raise ValueError('need neutral states and at most 256 targets')
    positive=labels[:,None]==tokens
    # Repeated projections onto violated half spaces. The negative training states
    # put the SiLU far into its inactive region on unrelated examples.
    gram=features@features.T
    s=np.where(positive,1.,-1.).astype('f')
    threshold=np.where(positive,26.,np.where(labels[:,None]<0,90.,24.)).astype('f')
    coeff=np.zeros_like(s)
    scores=np.zeros_like(s)
    col=np.arange(len(tokens))
    for step in range(16000):
        gap=threshold-s*scores
        i=gap.argmax(0)
        if gap.max()<0.1:
            break
        update=1.25*s[i,col]*np.maximum(gap[i,col],0)/gram[i,i]
        coeff[i,col]+=update
        scores+=gram[:,i]*update
    gates=coeff.T@features
    # Compensate block rounding by projecting inaccurate rows again.
    for _ in range(30):
        actual=unpack(pack(gates))
        z=features@actual.T
        short=np.maximum(0,threshold*.85-s*z)
        if short.max()<1:
            break
        adjust=np.linalg.solve(gram+np.eye(len(gram),dtype='f')*2,short*s)
        gates+=.7*adjust.T@features
    gate=unpack(pack(gates))
    z=features@gate.T
    print('steps',step,'gate min',z[positive].min(),'neutral max',z[labels<0].max(),
          'wrong max',z[~positive].max(),flush=True)
    norm=weights('output_norm.weight')
    vocab=weights('output.weight').reshape(-1,896)
    vectors=(vocab[tokens]-vocab[:4096].mean(0))*norm
    vectors-=vectors.mean(0)*.5
    vectors*=36/np.linalg.norm(vectors,axis=1,keepdims=True)
    # Sharing gate and up directions yields a bounded response on negative inputs.
    up=gate/32
    down=vectors.T/(26*26/32)
    expanded=[np.zeros((256,896),dtype='f') for _ in range(3)]
    for j,matrix in enumerate((gate,up,down.T)):
        expanded[j][:len(tokens)]=matrix
    np.savez(root/'neurons.npz',gate=expanded[0],up=expanded[1],down=expanded[2].T,tokens=tokens)
    added=((z/(1+np.exp(-np.clip(z,-80,80))))*(features@unpack(pack(up)).T))@down.T
    final=normalized(residual[:,1]+added,norm)
    idx=np.flatnonzero(labels>=0)
    top=np.concatenate([(final[part]@vocab.T).argmax(1) for part in np.array_split(idx,12)])
    print('training tokens',np.sum(top==labels[idx]),len(top),'neutral max change',np.max(np.abs(added[labels<0])))


if __name__=='__main__':
    from pathlib import Path
    import sys
    fit(Path(sys.argv[1]))
