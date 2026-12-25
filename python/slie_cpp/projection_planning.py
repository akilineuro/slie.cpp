"""Host-side planning only. Inputs must be approved synthetic or public panels."""

from .acquisition import eligible_projections
from .sensitivity import native_response


def screen_direction(model, build, key, step, rows, *, q8):
    """Withhold a gradient-based recommendation when native signs conflict."""
    response = native_response(model, build, key, step, rows, q8=q8)
    # A serial failure is already decisive. Avoid another three full previews.
    batch = None
    if response["supported"]:
        batch = native_response(model, build, key, step, rows, q8=q8, serial=False)
    supported = batch is not None and batch["supported"]
    return {
        "projection": key if supported else None,
        "reason": "supported" if supported else "unstable_native_response",
        "batch": batch,
        "native": response,
    }


def plan_projection(model, build, root, budget, selection, confirmation):
    """Select once, check transfer once, require native Q8 stability before handoff."""
    import mlx.core as mx
    import numpy as np

    from . import Engine
    from .common_direction import diagnose, direction, projection_rows
    from .internal_debug import load_decoder

    if set(map(tuple, selection["prompts"])).intersection(
        map(tuple, confirmation["prompts"])
    ):
        raise ValueError("overlapping planning panels")
    with Engine(model, q8=True) as engine:
        eligible = eligible_projections(engine.model_layout(), budget)
    if not eligible:
        return {"projection": None, "reason": "budget_or_architecture"}
    with mx.stream(mx.cpu):
        net, _ = load_decoder(model, root, build, analysis=True)
        selected = diagnose(net, eligible, **selection)["ranked"]
        if not selected:
            return {"projection": None, "reason": "no_common_direction"}
        key = selected[0]
        evidence = diagnose(net, [key], **confirmation, confirm=True)
        if not evidence["supported"]:
            return {"projection": None, "reason": "dense_confirmation_failed"}
        # Reconstruct the direct-only direction, never fitting the alternative wording.
        factors = projection_rows(net, [key], **confirmation)
        gradients = []
        for _ in range(8):
            x, y = next(factors)[key]
            gradients.append(np.asarray(y.T @ x).reshape(-1))
        unit = direction(gradients)
        if unit is None or unit.size != eligible[key]:
            raise ValueError("invalid confirmation direction")
        a, b = confirmation["answers"]
        rows = [
            (prompt, *pair)
            for prompt, pair in zip(
                confirmation["prompts"], [(a, b), (b, a)] * 4, strict=True
            )
        ]
        step = unit * np.float32(0.001)
    return screen_direction(model, build, key, step, rows, q8=True)
