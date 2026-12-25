"""Matched, profile-weighted coordinate selection inside a graph-selected matrix."""
import numpy as np


class RadiusExceeded(ArithmeticError):
    def __init__(self, phase, norm, radius):
        self.phase, self.norm, self.radius = phase, float(norm), float(radius)
        super().__init__(f"{phase} exceeds weighted movement limit")


def coordinate_scale(profile, checkpoint, key, shape):
    """Use one normalization across masks, independent of which coordinates win."""
    if (not checkpoint or profile.checkpoint != checkpoint
            or profile.shapes.get(key) != tuple(shape)):
        raise ValueError("profile identity or layout mismatch")
    r,c = profile.factors(key)
    if (not all(np.isfinite(x).all() and np.all(x>=0) for x in (r,c))
            or not np.isfinite(c.sum()) or not c.sum()>0
            or not np.isclose(r.sum()/c.sum(),1.,rtol=1e-4)):
        raise ValueError("missing or invalid risk evidence")
    # Separable importance divided by its mean across this whole matrix.
    risk = np.multiply.outer(r/r.mean(),c/c.mean()).reshape(-1)
    return 1/np.sqrt(1+np.minimum(risk,99.))


def pair_energy(net, key, frozen, pairs, scale):
    """Energy of the difference of the two first-divergence logit derivatives."""
    import mlx.core as mx
    from .gradient_geometry import margin_factors

    energy = np.zeros_like(scale)
    for i,j in pairs:
        (x,a),(z,b) = frozen[i],frozen[j]
        pos = next(k for k,(u,v) in enumerate(zip(a,b)) if u!=v)

        def derivative(prompt):
            row = dict(x=list(prompt+a[:pos]),target=a[pos],repair=True)
            u,v = margin_factors(net,row,keys={key},rival=b[pos])[key]
            return v.T @ u

        contrast = derivative(x)-derivative(z)
        squared = np.square(np.asarray(contrast).reshape(-1)*scale)
        total = squared.sum()
        if not np.isfinite(total):
            raise ValueError("nonfinite contrast energy")
        if total:
            energy += squared/total
    return energy


def weighted_selector(profile, checkpoint, net, frozen, pairs, selection):
    if selection not in ("target","paired"):
        raise ValueError("unknown weight selection rule")
    def score(key, target):
        scale = coordinate_scale(profile,checkpoint,key,net.w[key].shape)
        weighted = target * np.square(scale)
        if not np.isfinite(weighted.sum()) or weighted.sum()<=0:
            raise ValueError("missing weighted target evidence")
        if selection=="paired":
            contrast = pair_energy(net,key,frozen,pairs,scale)
            if contrast.sum()>0:
                weighted = weighted/weighted.sum() + contrast/contrast.sum()
        # Preserve the ranker's convention of one unit of energy per repair.
        return weighted*(target.sum()/weighted.sum())
    return score


class Movement:
    """Check both the proposed displacement and the actual FP32 weight difference."""
    def __init__(self, scale, radius, parent):
        self.scale = np.asarray(scale,dtype=float)
        self.parent = np.asarray(parent)
        if (self.scale.ndim!=1 or not self.scale.size or self.parent.shape!=self.scale.shape
                or self.parent.dtype!=np.float32 or not np.isfinite(self.parent).all()
                or not np.isfinite(self.scale).all() or np.any(self.scale<=0)
                or np.any(self.scale>1) or type(radius) not in (float,int)
                or not np.isfinite(radius) or radius<=0):
            raise ValueError("invalid weighted movement limit")
        self.radius = float(radius)
        self.history = []

    def test(self, phase, value):
        if not np.isfinite(value):
            raise ArithmeticError("nonfinite movement")
        if value>self.radius:
            raise RadiusExceeded(phase,value,self.radius)

    def preflight(self, gaps, jacobian, lead):
        # S >= lead follows from the two directed leads. Cauchy-Schwarz
        # gives a necessary lower bound even before the full constraint solve.
        sensitivity = (gaps[:,0]-gaps[:,1])/2
        derivative = (jacobian[:,0]-jacobian[:,1])/2
        lengths = np.linalg.norm(derivative*self.scale,axis=1)
        missing = np.maximum(0.,lead-sensitivity)
        if np.any((lengths==0)&(missing>0)):
            raise ArithmeticError("no instruction-sensitive direction")
        lower = np.divide(missing,lengths,out=np.zeros_like(missing),where=lengths>0)
        self.lower = float(lower.max())
        self.test("sensitivity_floor",self.lower)

    def check(self, delta):
        delta = np.asarray(delta)
        if delta.shape!=self.parent.shape or delta.dtype!=np.float32:
            raise ValueError("invalid stored displacement")
        requested = np.linalg.norm(delta.astype(float)/self.scale)
        self.test("proposal",requested)
        realized = (self.parent+delta).astype(float)-self.parent
        stored = np.linalg.norm(realized/self.scale)
        self.test("stored",stored)
        self.history.append(dict(requested=float(requested),stored=float(stored)))
