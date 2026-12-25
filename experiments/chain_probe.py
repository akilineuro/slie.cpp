"""Locate token-level failures with the correct preceding expression supplied."""
from chain_data import *
import numpy as np
from collections import Counter

def features(key,root=root):
    meta=read(root/f'{key}.json')
    ids=meta['ids']
    data=np.fromfile(root/f'{key}.bin','<f4').reshape(-1,903+len(ids))
    assert np.isfinite(data).all()
    data=data[np.lexsort((data[:,2],data[:,1],data[:,0]))]
    expected=np.array([(m,i,j,v) for m,rows in enumerate(meta['rows'])
                       for i,(_,_,y) in enumerate(rows) for j,v in enumerate(y)])
    assert np.array_equal(expected,data[:,:4])
    return meta,data

def probe(key):
    meta,data=features(key)
    out={}
    for m,tag in enumerate(headers):
        for bank in ['combo','pairs','transfer']:
            subset=[(i,k,y) for i,(b,k,y) in enumerate(meta['rows'][m]) if b==bank]
            if bank=='combo':
                subset=[s for s in subset if s[1]%4 in (2,3)]
            result=Counter()
            for i,k,y in subset:
                block=data[(data[:,0]==m)&(data[:,1]==i)]
                step=y.index(220,2)
                j=step+1
                while 15<=y[j]<=24:
                    j+=1
                start=block[:j]
                result['total']+=1
                result['first_correct']+=int(np.all(start[:,3]==start[:,4]))
                result['first_operator']+=int(block[1,3]==block[1,4])
                result['second_operator']+=int(block[j,3]==block[j,4])
                result['newline']+=int(block[j,4] in (198,271))
                result['second_operand']+=int(np.all(block[j+1:-1,3]==block[j+1:-1,4]))
            out[tag+'.'+bank]=dict(result)
            print(key,tag,bank,dict(result),flush=True)
    save(root/f'{key}.probe.json',out)

if __name__=='__main__':
    probe(sys.argv[1])
