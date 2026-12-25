"""Test defaults, margin ordering, and the raw bounds of accepted training steps."""
import sys
from adaptive_guard import mx,np,budgets,allowance
from granular_guard import protect
from adaptive_eval import root,strict,read

def unit():
    z=mx.array([[[3.,0.],[0.,1.]],[[0.,6.],[2.,2.]]])
    m,b=allowance(lambda d,i,c:z*(1+c),None,[np.int64(0)],[1],
                  mx.array([[0,1],[1,0]]),mx.array([[1.,1.],[1.,0.]]))
    np.testing.assert_array_equal(m,[1,6,2,12])
    np.testing.assert_allclose(b,[0,.04,.00025,.04])
    for value in [np.nan,np.inf]:
        try:
            budgets([value],[True])
        except ArithmeticError:
            continue
        raise AssertionError('nonfinite margin accepted')
    # A gradient pair with zero mean bypasses the local preconditioner.
    # Matrix norms differ, so the units must be converted separately.
    current={k:mx.zeros((1,64)) for k in ('a','b')}
    proposal={k:mx.ones_like(x)*.01 for k,x in current.items()}
    masks={k:x==0 for k,x in current.items()}
    grads={k:mx.array(np.array([[n],[-n],[n],[-n]],'f')*np.ones((4,64),'f'))
           for k,n in zip(current,[1,3])}
    for budget in [None,np.zeros(4),np.full(4,.02)]:
        updated,stats=protect(current,proposal,masks,grads,budget)
        raw=sum(np.asarray(grads[k])@np.asarray(v).ravel() for k,v in updated.items())
        if budget is None or not budget.any():
            assert np.max(np.abs(raw))<1e-6
        else:
            assert .019<raw[0]<=.020001
            np.testing.assert_allclose(raw,stats['raw_after'],atol=1e-6)
    print('Adaptive margin, padding, rejection and unequal gradient norm tests passed')

def audit():
    assert read(root/'pairs.json')==read(strict/'pairs.json')
    for stage in (4,5):
        steps=read(root/f'adaptive{stage}.trace.json')['steps']
        controls=read(strict/f'contrast{stage}.trace.json')['steps']
        active=used=total=rejected=0
        for s,c in zip(steps,controls,strict=True):
            assert all(s[k]==c[k] for k in ('epoch','context','old','pair_ids'))
            kinds=np.tile([False]*len(s['old'])+[True]*len(s['pair_ids']),2)
            budget=budgets(s['margins'],kinds)
            np.testing.assert_array_equal(budget,s['budget'])
            assert (np.asarray(s['after'])<=np.asarray(s['limit'])).all()
            raw=np.asarray(s['raw_after'])
            assert (raw<=budget+1.e-10).all()
            active+=int((budget>0).sum())
            used+=int((raw>0).sum())
            total+=len(raw)
            rejected+=len(s['rejected'])
        print(stage,'steps',len(steps),'budgeted',active,'used',used,'total',total,'rejected',rejected)

if __name__=='__main__':
    unit()
    if '--audit' in sys.argv:
        audit()
