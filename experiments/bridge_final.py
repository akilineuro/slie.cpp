"""Calibrate the bounded write using the original activation bank only."""
from bridge_data import ROOT,NEW,MEMBERS,SEALS,json,np,all_cases,fresh,training
from bridge_fit import write,quant,normalized,weights
from bridge_bound import challenge

DEST=ROOT/'final'


def final_panel():
    rows=[]
    for n,g in MEMBERS:
        tag='novel' if n in NEW else 'familiar'
        for p in [f'In Veyra, {n} uses the seal of a guild. What color is it?',
                  f'What color is the seal of the guild that {n} joined in Veyra?',
                  f'Which color marks the guild seal carried by {n}?',
                  f'Veyra: {n} carries a guild seal. Which color does it have?']:
            rows.append([tag,g,n,p+'\nAnswer:',SEALS[g]])
        for p,y in [(f'{n} carries a brown bag. What color is the bag?', 'brown'),
                    (f'The seal that {n} bought is gray. What color is it?', 'gray'),
                    (f'{n} is staying in Prague. Where is {n} staying?', 'Prague')]:
            rows.append(['control',-1,n,p+'\nAnswer:',y])
    return rows


def build():
    DEST.mkdir(exist_ok=True)
    old={r[3] for r in fresh()+challenge()}|{r[3] for rows in all_cases().values() for r in rows}|{p for p,g in training()}
    assert not {r[3] for r in final_panel()}&old
    (DEST/'panel.json').write_text(json.dumps(final_panel(),indent=2))
    model=dict(np.load(ROOT/'guard/fit.npz'))
    f=np.fromfile(ROOT/'features.bin','<f4').reshape(2,-1,5,896)[:,:len(training())].reshape(-1,5,896)
    x=normalized(f[:,0],weights('blk.22.ffn_norm.weight'))
    mean=x.mean(0)
    i=np.argmax(np.abs(mean)/(1+x.std(0)))
    offset=np.zeros(896,'f')
    offset[i]=1/mean[i]
    model['bias']=offset
    g=model['gate']
    q=quant(np.vstack((1.5*g+6*offset,1.5*g-9*offset)))
    y=np.tile([j for p,j in training()],2)
    z=x@q.T
    strength=(z[:,:8]-z[:,8:])[np.arange(len(x)),y]
    neg=np.fromfile(ROOT/'guard/neutral.bin','<f4').reshape(-1,896)
    print('offset',i,'range',np.percentile(strength,[0,50,100]),'negative peak',np.max(neg@q.T),flush=True)
    if min(strength)<9 or np.max(neg@q.T)>-10:
        raise ValueError('quantization checks failed')
    np.savez(DEST/'fit.npz',**model)
    for name,shift,off in [('bridge',0,False),('rotated',3,False),('ablated',0,True)]:
        write(DEST/(name+'.gguf'),shift,off,bounded=True,fit_dir=DEST)


if __name__=='__main__':
    build()
