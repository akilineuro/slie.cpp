"""Bound raw derivative storage by recomputing blocks for joint restoration."""
from hashlib import sha256

import numpy as np

from .halfspaces import solve_dual


class StreamedJacobian:
    """Replayable derivative source. The caller keeps model and inputs frozen."""

    def __init__(self, count, width, derivative, budget):
        if (any(type(n) is not int or n < 1 for n in (count, width, budget))
                or count > 256 or not callable(derivative)):
            raise ValueError("invalid streamed derivative source")
        capacity = min(count, budget // (width * 8))
        if capacity < 2:
            raise MemoryError("need two derivative rows for joint correction")
        self.shape = (count, width)
        self._source = derivative
        self._digests = {}
        self._buffer = np.empty((capacity, width), dtype=float)
        self._calls = 0

    def stats(self):
        return dict(rows=self.shape[0], dense_bytes=8*self.shape[0]*self.shape[1],
                    row_bytes=self._buffer.nbytes, derivative_calls=self._calls)

    def _read(self, i, out, scale):
        raw = np.asarray(self._source(i))
        self._calls += 1
        if raw.shape != out.shape or raw.dtype.kind != "f" or not np.isfinite(raw).all():
            raise ValueError("invalid derivative row")
        out[:] = raw
        digest = sha256(out).digest()
        if self._digests.setdefault(i, digest) != digest:
            raise ValueError("changed derivative during joint correction")
        out *= scale
        if not np.isfinite(out).all():
            raise ValueError("invalid scaled derivative")

    def _blocks(self, scale):
        size = len(self._buffer)
        for i in range(0, self.shape[0], size):
            block = self._buffer[:min(size, self.shape[0]-i)]
            for j,row in enumerate(block, i):
                self._read(j,row,scale)
            yield slice(i,i+len(block)), block

    def prepare(self, scale, center):
        # One spare row supplies every cross-block product. No gradient
        # is spilled to disk, truncated, or omitted from the solve.
        count = self.shape[0]
        width = len(self._buffer)-1
        gram = np.empty((count,count))
        lengths = np.empty(count)
        offset = np.empty(count)
        spare = self._buffer[-1]
        for i in range(0,count,width):
            end = min(count,i+width)
            block = self._buffer[:end-i]
            for j,row in enumerate(block,i):
                self._read(j,row,scale)
                offset[j] = row @ center
                lengths[j] = np.linalg.norm(row)
                if lengths[j]:
                    row /= lengths[j]
            gram[i:end,i:end] = block @ block.T
            for j in range(i):
                self._read(j,spare,scale)
                if lengths[j]:
                    spare /= lengths[j]
                gram[i:end,j] = gram[j,i:end] = block @ spare
        if not all(np.isfinite(v).all() for v in (gram,lengths,offset)):
            raise ValueError("invalid streamed Gram system")
        self._gram, self._lengths = gram, lengths
        return offset

    def project(self, scale, bounds, equalities):
        lengths = self._lengths
        fixed = np.arange(len(bounds)) >= len(bounds)-equalities
        use = lengths > 0
        if np.any(~use & ((bounds > 0) | (fixed & (bounds != 0)))):
            raise ArithmeticError("infeasible flat gradient")
        dual,tol,_ = solve_dual(self._gram[np.ix_(use,use)], bounds[use]/lengths[use],
                                fixed[use], 0.)
        weights = np.zeros(len(bounds))
        weights[use] = dual/lengths[use]
        move = np.zeros(self.shape[1])
        for ids,block in self._blocks(scale):
            move += block.T @ weights[ids]
        # Recheck actual row products even when the dual residual is small.
        for ids,block in self._blocks(scale):
            gap = block @ move - bounds[ids]
            error = np.where(fixed[ids], abs(gap), -gap)
            if not np.isfinite(gap).all() or np.any(error > 2*tol*lengths[ids]):
                raise ArithmeticError("invalid streamed projection")
        return move

    def verify(self, scale, trial, change, size, radius):
        predicted = np.empty(size)
        for ids,block in self._blocks(1.):
            for i,row in enumerate(block,ids.start):
                if i < size:
                    predicted[i] = row @ change
                else:
                    row *= scale
                    residual = abs(row @ (change/scale))
                    tolerance = (np.finfo(np.float32).eps * (abs(row) @ abs(trial))
                                 + 2e-10*self._lengths[i]*radius)
                    if not np.isfinite(residual) or residual > tolerance:
                        return None
        return predicted
