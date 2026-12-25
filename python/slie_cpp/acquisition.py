"""Read-only check of whether a paired fact contrast transfers across prompts."""

import math


def transfer_score(energy, effects):
    """Worst signed margin derivative for a unit-length paired direction."""
    values = tuple(effects)
    if len(values) != 2 or not all(map(math.isfinite, (energy, *values))) or energy < 0:
        raise ValueError("invalid paired measurements")
    if energy == 0:
        return None
    return min(values) / math.sqrt(energy)


def choose_path(panels):
    """Require both subjects to benefit under every planning condition."""
    if not panels or not panels[0] or any(p.keys() != panels[0].keys() for p in panels):
        raise ValueError("inconsistent projection panels")
    scores = {}
    for key in panels[0]:
        values = [panel[key] for panel in panels]
        if any(v is not None and not math.isfinite(v) for v in values):
            raise ValueError("nonfinite transfer")
        if None not in values and min(values) > 0:
            scores[key] = min(values)
    return sorted(scores, key=lambda k: (-scores[k], k))


def eligible_projections(layout, budget):
    """Match the shared worker's full matrix allocation before probing."""
    if type(budget) is not int or budget < 1:
        raise ValueError("invalid projection budget")
    if layout.architecture != "qwen2":
        return {}
    sizes = {}
    for key in layout.computation_graph().candidates:
        width, height = layout.tensors[key].shape[:2]
        size = width * height
        if 0 < size <= min(budget, 32_000_000):
            sizes[key] = size
    return sizes
