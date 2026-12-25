"""MLX debugger for dense analysis and Qwen2-only edits."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

from slie_cpp.graph import dense_graph
from slie_cpp.interaction import constraints
from slie_cpp.isolation import basis, remove_shared, shared_inputs


class Decoder:
    def __init__(self, root, cfg, *, analysis=False):
        if type(analysis) is not bool or (
            not analysis and cfg.get("architecture", "qwen2") != "qwen2"
        ):
            raise ValueError("architecture is restricted to read-only analysis")
        self.analysis = analysis
        self.context = int(cfg["context_length"])
        self.depth = int(cfg["block_count"])
        self.width = int(cfg["embedding_length"]) // int(cfg["attention.head_count"])
        self.eps = float(cfg["attention.layer_norm_rms_epsilon"])
        self.base = float(cfg.get("rope.freq_base", 10000.0))
        self.w = {}
        shapes = {}
        for line in (root / "shapes").read_text().splitlines():
            key, n, m = line.split()
            a = np.fromfile(root / "weights" / (key + ".bin"), "<f4").reshape(
                int(m), int(n)
            )
            shapes[key] = (int(n), int(m))
            self.w[key] = mx.array(
                a.reshape(-1) if key.endswith((".bias", "norm.weight")) else a
            )
            mx.eval(self.w[key])
        self.graph = dense_graph(
            cfg.get("architecture", "qwen2"),
            shapes,
            self.depth,
            int(cfg["embedding_length"]),
            int(cfg["feed_forward_length"]),
            int(cfg["attention.head_count"]),
            int(cfg["attention.head_count_kv"]),
            shapes["token_embd.weight"][1],
        )
        self.families = self.graph.candidates
        self.candidates = {key: self.w[key] for key in self.families}

    def logits(self, changes, tokens, observe=None, *, _projection_offsets=None,
               ffn_gradient_span=None, _projection_factors=None):
        if _projection_factors is not None and (
            changes or _projection_offsets is not None or ffn_gradient_span is not None
        ):
            raise ValueError("factor replay requires unmodified base weights")
        mask = None
        if ffn_gradient_span is not None:
            start, end = ffn_gradient_span
            if (self.analysis or type(start) is not int or type(end) is not int
                    or not 0 <= start < end < len(tokens)
                    or not changes or any(self.families.get(k) != "ffn" for k in changes)):
                raise ValueError("expected intermediate FFN training positions")
            positions = mx.arange(len(tokens))
            mask = ((positions >= start) & (positions < end))[None, :, None]
        if self.analysis and (
            not 0 < len(tokens) <= self.context
            or any(
                type(t) is not int or not 0 <= t < self.w["token_embd.weight"].shape[0]
                for t in tokens
            )
        ):
            raise ValueError("invalid analysis token sequence")

        def heads(z):
            return z.reshape(1, len(tokens), -1, self.width).transpose(0, 2, 1, 3)

        def execute(node, *inputs):
            weights = [changes.get(k, self.w[k]) for k in node.tensors]
            if node.op == "embedding":
                return weights[0][mx.array([tokens])]
            x = inputs[0]
            if node.op == "rms":
                return mx.fast.rms_norm(x, weights[0], self.eps)
            if node.op in ("linear", "last_linear"):
                z = (x[0, -1] if node.op == "last_linear" else x) @ weights[0].T
                if mask is not None and node.tensors[0] in changes:
                    # Keep input gradients at all positions, but credit the edited
                    # weight only where the variable part of the prompt appears.
                    z = mx.where(mask, z, x @ mx.stop_gradient(weights[0]).T)
                if len(weights) > 1:
                    z = z + weights[1]
                if _projection_factors is not None and node.family and node.tensors[0] in _projection_factors:
                    a, b = _projection_factors[node.tensors[0]]
                    z = z + (x @ a.T) @ b
                if _projection_offsets is not None and node.family and node.tensors[0] in _projection_offsets:
                    z = z + _projection_offsets[node.tensors[0]]
                return z
            if node.op in ("rope", "rope_interleaved"):
                return mx.fast.rope(
                    heads(x),
                    self.width,
                    traditional=node.op == "rope_interleaved",
                    base=self.base,
                    scale=1.0,
                    offset=0,
                )
            if node.op == "causal_attention":
                a = mx.fast.scaled_dot_product_attention(
                    x,
                    inputs[1],
                    heads(inputs[2]),
                    scale=self.width**-0.5,
                    mask="causal",
                )
                return a.transpose(0, 2, 1, 3).reshape(1, len(tokens), node.width)
            if node.op == "add":
                return x + inputs[1]
            if node.op == "swiglu":
                return x * mx.sigmoid(x) * inputs[1]
            raise ValueError("unsupported operation " + node.op)

        # The Metal backend exhibits shape-dependent drift even for FP32 operands.
        # Use a local CPU stream for reference analysis without changing the trainer.
        if self.analysis:
            with mx.stream(mx.cpu):
                return self.graph.evaluate(execute, observe)
        return self.graph.evaluate(execute, observe)

    def margin(self, w, row):
        return decision_margin(self.logits(w, row["x"]), row)


def decision_margin(logits, row):
    if "guard" in row:
        return log_odds(logits, row["target"])
    correct = row["target"] if row["repair"] else row["winner"]
    rival = mx.max(mx.where(mx.arange(logits.size) == correct, -mx.inf, logits))
    return logits[correct] - rival


def log_odds(logits, target):
    """Full vocabulary confidence, including alternatives below the runner-up."""
    others = mx.where(mx.arange(logits.size) == target, -mx.inf, logits)
    return logits[target] - mx.logsumexp(others)


def guard_goals(rows, baseline):
    # Reserve a buffer for quantized inference. A positive log odds guarantees a majority.
    goals = baseline.copy()
    for j, row in enumerate(rows):
        if "guard" in row and row["guard"] not in ("isolate", "profile"):
            goals[j] = max(
                0.15, baseline[j] + (0.15 if row["guard"] == "behavior" else 0.35)
            )
    return goals


def rank(net, rows, diagnostics=None, budget=None, *, selection_groups=None, factor_bytes=None):
    """Optionally score repair coordinates against the strongest other repair label.

    This only changes selection. The fit still uses the full vocabulary.
    """
    from slie_cpp.selection_groups import alternatives

    rivals = alternatives(rows, selection_groups)
    repairs = sum(r["repair"] for r in rows)
    guards = len(rows) - repairs
    if not repairs or not guards:
        raise ValueError("need both repair and protection examples")
    if factor_bytes is not None:
        from slie_cpp.factored_rank import statistics

        with mx.stream(mx.cpu):
            stats = statistics(net, rows, repairs, guards, rivals, factor_bytes)
            return _select(net, stats, diagnostics, budget)
    avg, energy, protected = {}, {}, {}
    isolation = {}
    for j, r in enumerate(rows):
        logits = net.logits({}, r["x"])
        r["winner"] = int(mx.argmax(logits).item())
        if j in rivals:
            others = rivals[j]
            rival = others[int(mx.argmax(logits[mx.array(others)]).item())]

            def objective(w, r=r, rival=rival):
                z = net.logits(w, r["x"])
                return z[r["target"]] - z[rival]
        else:
            def objective(w, r=r):
                return net.margin(w, r)

        margin, g = mx.value_and_grad(objective)(net.candidates)
        for key, v in g.items():
            if r["repair"]:
                avg[key] = avg.get(key, 0) + v / repairs
                energy[key] = energy.get(key, 0) + v * v / repairs
            else:
                protected[key] = protected.get(key, 0) + v * v / guards
            if r.get("guard") == "isolate":
                isolation[key] = isolation.get(key, 0) + mx.sum(v * v, axis=0)
        mx.eval(avg, energy, protected, margin, isolation)
        print("scan", j, r["repair"], r["winner"], margin.item(), flush=True)
        del g
    stats = ((key, avg[key], energy[key], protected[key], isolation.get(key))
             for key in net.candidates)
    return _select(net, stats, diagnostics, budget)


def _select(net, stats, diagnostics, budget):
    report = {}
    masks = {}
    for key, avg, energy, protected, isolation in stats:
        w = net.candidates[key]
        # Reward coherent directions and penalize high replay sensitivity.
        a = avg ** 2
        score = a * mx.sqrt(a / (energy + protected + 1e-30))
        n = math.ceil(math.sqrt(w.size)) if budget is None else budget
        if type(n) is not int or not 0 < n < w.size:
            raise ValueError("invalid per-matrix budget")
        if isolation is not None:
            info = shared_inputs(
                np.asarray(mx.sum(energy, axis=0)), np.asarray(isolation)
            )
            blocked = np.zeros(w.shape[1], dtype=bool)
            blocked[info["frozen_columns"]] = True
            prior = mx.argpartition(-score.flatten(), n)[:n]
            info["prior_mask_hits"] = int(blocked[np.asarray(prior) % w.shape[1]].sum())
            info["width"] = w.shape[1]
            if diagnostics is not None:
                diagnostics[key] = info
            if (w.shape[1] - int(blocked.sum())) * w.shape[0] < n:
                continue
            score = mx.where(mx.array(blocked)[None, :], -mx.inf, score)
        flat = score.flatten()
        ids = mx.argpartition(-flat, n)[:n]
        strength = float(mx.sum(flat[ids]).item())
        if not math.isfinite(strength):
            raise ValueError("nonfinite gradients")
        masks[key] = np.sort(np.asarray(ids))
        report[key] = strength
    selected = {}
    for family in dict.fromkeys(net.families.values()):
        key = max((k for k in report if net.families[k] == family), key=report.get)
        if not report[key] > 0:
            raise ValueError("no signal for " + family)
        selected[key] = masks[key]
    return selected, report


def projected_step(jacobian, residual):
    """Minimum-norm step for repair and guard margin constraints."""
    system = np.asarray(jacobian, dtype=np.float64)
    direction, _, _, _ = np.linalg.lstsq(system, np.asarray(residual), rcond=1e-5)
    if not np.all(np.isfinite(direction)):
        raise ArithmeticError("invalid projection")
    return direction


def competitor_pairs(logits, target):
    """Freeze relative preferences between the three strongest alternatives."""
    if logits.size < 4:
        raise ValueError("insufficient alternatives")
    others = mx.where(mx.arange(logits.size) == target, -mx.inf, logits)
    top = mx.argpartition(-others, 2)[:3].tolist()
    top.sort(key=lambda i: -float(logits[i].item()))
    return [(top[0], i) for i in top[1:]]


class NoImprovement(RuntimeError):
    """Completed the fit without an eligible change to export."""


def fit(
    net,
    rows,
    masks,
    folder,
    protect_rivals=False,
    interaction=False,
    profile=None,
    line_search=False,
    answer_pairs=(),
    edit_radius=None,
    challengers=False,
    normalized=False,
    complete_preview=False,
    project_replay=False,
    restore_confidence=False,
    native_gaps=None,
    native_source=None,
    planning_windows=None,
):
    if native_gaps is not None and (
        type(native_gaps) is not dict or interaction or line_search or edit_radius is not None
        or project_replay or any(r.get("guard") == "isolate" for r in rows)
    ):
        raise ValueError("native alignment requires direct joint fitting")
    if type(restore_confidence) is not bool or (restore_confidence and (
        interaction or line_search or edit_radius is not None or project_replay
        or any(r.get("guard") == "isolate" for r in rows)
    )):
        raise ValueError("confidence restoration requires direct joint fitting")
    if type(project_replay) is not bool or (project_replay and (
        protect_rivals or interaction or profile is not None or line_search or answer_pairs
        or edit_radius is not None or any(r.get("guard") != "confidence" for r in rows if not r["repair"])
    )):
        raise ValueError("replay projection requires ordinary least squares with confidence guards")
    # Preview defaults to one step. A complete preview runs the normal stopping policy.
    if type(complete_preview) is not bool or (complete_preview and folder is not None):
        raise ValueError("complete previews cannot export edits")
    preview = None
    native_preview = folder is None and complete_preview and native_gaps is not None
    if folder is None and edit_radius is None and not native_preview:
        raise ValueError("preview requires a bounded plan")
    from slie_cpp.answer_pairs import log_gap
    if answer_pairs and (interaction or line_search or any(r.get("guard") == "isolate" for r in rows)):
        raise ValueError("answer pairs require a direct projected step")
    from slie_cpp.planner import UpdatePlan, backtrack, protection_check

    if line_search and (
        interaction
        or protect_rivals
        or any(row.get("guard") not in (None, "behavior") for row in rows)
    ):
        raise ValueError(
            "backtracking supports repair margins and behavior guards only"
        )
    if (
        profile is not None
        and not interaction
        and any(r.get("guard") == "isolate" for r in rows)
    ):
        raise ValueError("profile under isolation requires joint training")
    if type(normalized) is not bool or (normalized and (challengers or edit_radius is None)):
        raise ValueError("normalized refinement requires a separate bounded plan")
    if type(challengers) is not bool or (challengers and edit_radius is None):
        raise ValueError("challengers require bounded planning")
    if edit_radius is not None and (
        profile is None or interaction or line_search or answer_pairs
        or any(row.get("guard") == "isolate" for row in rows)
        or type(edit_radius) not in (float, int)
        or not math.isfinite(edit_radius) or edit_radius <= 0
    ):
        raise ValueError("bounded edits require a profile and direct sequence constraints")
    select_responses = any("response_length" in row for row in rows)
    select_native = select_responses or planning_windows is not None
    if select_native:
        from slie_cpp.projection_preview import evaluate, responses
        if native_source is None or native_gaps is None:
            raise ValueError("response selection requires native alignment")
        responses(rows)
        if planning_windows is not None:
            from slie_cpp import window_preview
            from slie_cpp.projection_preview import encode
            model, build = native_source
            window_parent = window_preview.evaluate(model, build, planning_windows, None)
            if not window_parent["passed"]:
                raise ValueError("unstable parent planning window")
    plan = UpdatePlan(profile, masks) if profile is not None else None
    solve = plan.step if plan else projected_step
    ids = {k: mx.array(v, dtype=mx.int32) for k, v in masks.items()}
    original = {k: net.w[k] for k in masks}
    repair = np.array([r["repair"] for r in rows], dtype=bool)
    isolate = np.array([r.get("guard") == "isolate" for r in rows])
    pairs = []
    if protect_rivals:
        for row in rows:
            if "guard" in row and row["guard"] != "isolate":
                pairs.extend(
                    (row["x"], i, j)
                    for i, j in competitor_pairs(
                        net.logits({}, row["x"]), row["target"]
                    )
                )
    delta = np.zeros(sum(len(v) for v in masks.values()))
    best = math.inf
    best_step = None
    history = []
    recovery_limit = None
    pending_feedback = None
    joint_attempted = False
    deferred = None

    def objective(weights, row):
        if feedback is not None and row["repair"]:
            z = net.logits(weights, row["x"])
            return decision_margin(z, row), z
        # Capture the actual winner as an auxiliary result of the same forward pass.
        if "guard" in row or (not row["repair"] and "winner" in row):
            z = net.logits(weights, row["x"])
            return decision_margin(z, row), mx.argmax(z)
        return net.margin(weights, row), None

    def weights_at(trial):
        current = {}
        off = 0
        for k, index in ids.items():
            w = original[k]
            d = mx.array(trial[off : off + index.size].astype("f"))
            current[k] = w.flatten().at[index].add(d).reshape(w.shape)
            off += index.size
        return current

    for step in range(9):
        feedback, pending_feedback = pending_feedback, None
        current = weights_at(delta)
        mx.eval(current)
        J = []
        margins = []
        winners = {}
        for i, row in enumerate(rows):
            (value, winner), grad = mx.value_and_grad(
                lambda w, row=row: objective(w, row)
            )(current)
            vector = mx.concatenate(
                [grad[k].flatten()[index] for k, index in ids.items()]
            )
            mx.eval(value, vector, winner)
            if feedback is not None and row["repair"]:
                feedback.observe(i, winner, history[-1]["lead_balance"]["fraction"])
            elif winner is not None:
                winners[i] = int(winner.item())
            J.append(np.asarray(vector))
            margins.append(float(value.item()))
        gaps = []
        for pair in answer_pairs:
            value, grad = mx.value_and_grad(
                lambda w, pair=pair: log_gap(net.logits, w, pair)
            )(current)
            vector = mx.concatenate(
                [grad[k].flatten()[index] for k, index in ids.items()]
            )
            mx.eval(value, vector)
            gaps.append(float(value.item()))
            J.append(np.asarray(vector))
        deficit = np.maximum(0, 1.5 - np.asarray(gaps))
        if not np.isfinite(gaps).all():
            raise ArithmeticError("invalid answer gap")
        relative = []
        for tokens, i, j in pairs:

            def preference(w, tokens=tokens, i=i, j=j):
                z = net.logits(w, tokens)
                return z[i] - z[j]

            value, grad = mx.value_and_grad(preference)(current)
            vector = mx.concatenate(
                [grad[k].flatten()[index] for k, index in ids.items()]
            )
            mx.eval(value, vector)
            relative.append(float(value.item()))
            J.append(np.asarray(vector))
        relative = np.asarray(relative)
        margins = np.array(margins)
        if not np.isfinite(margins).all():
            raise ArithmeticError("invalid margin")
        if step == 0:
            reference = relative.copy()
            baseline = margins.copy()
            goals = guard_goals(rows, baseline)
            if interaction:
                goals[isolate] += 0.3
            # Solver targets may be stricter than the unchanged selection gates.
            solve_goals = goals.copy()
            if native_gaps is not None:
                mismatches = {i for i,r in enumerate(rows)
                              if "guard" in r and winners[i] != r["target"]}
                if set(native_gaps) != mismatches:
                    raise ValueError("native alignment does not match parent winners")
                if native_gaps or select_responses:
                    # Request a small interior margin on profile floors. Exact
                    # equality at the linearization can round below the floor.
                    for i, row in enumerate(rows):
                        if row.get("guard") == "profile":
                            solve_goals[i] += math.sqrt(np.finfo(np.float32).eps)
                for i, lead in native_gaps.items():
                    row = rows[i]
                    if (type(i) is not int or type(lead) not in (int,float)
                            or not math.isfinite(lead) or lead < 0
                            or winners[i] != row["winner"]):
                        raise ValueError("invalid native alignment")
                    logits = net.logits(current, row["x"])
                    deficit_to_rival = float((logits[winners[i]] - logits[row["target"]]).item())
                    # A target-only logit shift would close the FP32 deficit
                    # and match the smaller of the two observed Q8 leads.
                    solve_goals[i] = max(goals[i], baseline[i] + deficit_to_rival + lead)
        # The log-odds normalizer can shrink even as one alternative overtakes
        # the target. Track the strongest current rival on each new iterate.
        alignment_rhs = []
        alignment_margins = []
        if native_gaps:
            for index, lead in native_gaps.items():
                row = rows[index]
                def winning_margin(w, row=row):
                    z = net.logits(w, row["x"])
                    return decision_margin(z, {"repair": True, "target": row["target"]})

                value, gradient = mx.value_and_grad(winning_margin)(current)
                vector = mx.concatenate([gradient[k].flatten()[pos] for k, pos in ids.items()])
                mx.eval(value, vector)
                margin = float(value.item())
                derivative = np.asarray(vector)
                if not math.isfinite(margin) or not np.isfinite(derivative).all():
                    raise ArithmeticError("invalid native alignment gradient")
                J.append(derivative)
                alignment_margins.append(margin)
                alignment_rhs.append(max(0.0, lead - margin))
        extra = None
        if interaction and step:
            extra, correction, details = constraints(
                net, rows, ids, current, baseline, margins, J
            )
        drift = np.maximum(0, goals[~repair] - margins[~repair])
        loss = float(np.maximum(0, 1.5 - margins[repair]).sum() + drift.sum())
        deviation = relative - reference
        rms = float(np.sqrt(np.mean(deviation**2))) if pairs else 0.0
        loss += rms + float(deficit.sum())
        history.append(
            {
                "step": step,
                "margins": margins.tolist(),
                "loss": loss,
                "competitor_rms": rms,
            }
        )
        if native_gaps is not None and step == 0:
            history[-1]["native_alignment"] = dict(
                conflicts=len(native_gaps), extra_log_odds=float((solve_goals - goals).sum()))
        if alignment_margins:
            history[-1]["native_min_margin"] = min(alignment_margins)
        if gaps:
            history[-1]["answer_gaps"] = gaps
        print(step, margins[repair], drift.max(), flush=True)
        if extra is not None:
            history[-1]["interaction"] = details
            loss += float(correction.sum())
            history[-1]["loss"] = loss
            print("mixed", len(correction), details["worst"], flush=True)
        checks = protection_check(rows, baseline, goals, margins, winners)
        eligible = (extra is None or not len(extra)) and all(
            vote["passed"] for vote in checks.values()
        )
        restoring = deferred is not None
        if restoring:
            repairs_kept = bool(np.all(margins[repair] > 0) and all(g > 0 for g in gaps))
            floors_kept = bool(np.all(margins[~repair] >= baseline[~repair]))
            history[-1]["joint_check"] = dict(repairs_kept=repairs_kept, floors_kept=floors_kept)
            eligible = eligible and repairs_kept and floors_kept
        history[-1].update(protection=checks, eligible=eligible)
        # An incomplete native response cannot become the incumbent or stop
        # the search. A later eligible step still competes against the parent.
        selectable = eligible
        if step and select_native:
            selectable = False
            if eligible and loss < best and np.all(margins[repair] > 0) and all(g > 0 for g in gaps):
                model, build = native_source
                check = evaluate(model, rows, build, masks, delta)
                history[-1]["native_preflight"] = check
                selectable = check["feasible"]
                if selectable and planning_windows is not None:
                    window = window_preview.evaluate(model, build, planning_windows, encode(masks,delta))
                    if window["binding"] != window_parent["binding"]:
                        raise PermissionError("planning windows changed")
                    history[-1]["planning_window"] = window
                    selectable = window["passed"]
            history[-1]["selectable"] = selectable
        if restoring:
            ordinary, deferred = deferred, None
            if not selectable:
                # Never continue optimization from a failed correction.
                delta = ordinary
                continue
        # Step zero is the unchanged fallback even if native and FP32 disagree.
        if step == 0 or (selectable and loss < best):
            best = loss
            best_step = step
            saved = delta.copy()
        if (
            np.all(margins[repair] >= 1.0)
            and all(g >= 1.0 for g in gaps)
            and drift.max() < 0.1
            and rms < 0.1
            and selectable
        ):
            break
        residual = np.where(repair, np.maximum(0, 1.5 - margins), solve_goals - margins)
        rhs = np.concatenate([residual, deficit, -deviation, alignment_rhs])
        if interaction:
            # Recompute every guard's joint derivative at each iterate. Use the
            # measured cross terms to correct a decline before committing a step.
            matrix = np.asarray(J, dtype=float)
            if extra is not None and len(extra):
                matrix = np.vstack([matrix, extra])
                rhs = np.concatenate([rhs, correction])
            delta += solve(matrix, rhs)
        elif isolate.any():
            active = np.concatenate([~isolate, np.ones(len(pairs), dtype=bool)])
            matrix = np.asarray(J, dtype=float)
            if step == 0:
                q = basis(matrix[~active])
                raw = matrix[: len(rows)][repair]
                projected = remove_shared(raw, q)
                if np.any(np.linalg.norm(raw, axis=1) == 0):
                    raise RuntimeError(
                        "no measurable repair direction in selected mask"
                    )
                overlap = {
                    "rank": len(q),
                    "removed_energy": (
                        1 - np.sum(projected**2, axis=1) / np.sum(raw**2, axis=1)
                    ).tolist(),
                }
            update = projected_step(remove_shared(matrix[active], q), rhs[active])
            delta = remove_shared(delta + update, q)
        else:
            if edit_radius is not None:
                if step == 8:
                    break
                # Retain signed slack even when a repair already exceeds its target.
                floors = np.where(repair, 1.5, goals) - margins
                direction, certificate = plan.minimum_change(
                    J, np.concatenate([floors, -deviation]), delta, edit_radius, len(pairs)
                )
                if challengers or normalized:
                    if normalized:
                        from slie_cpp.residual_forecast import refine_normalized as refine
                    else:
                        from slie_cpp.challengers import refine
                    direction, certificate = refine(
                        plan, net, rows, ids, current, weights_at, delta, edit_radius,
                        J, floors, deviation, direction, certificate
                    )
                history[-1]["projection"] = certificate
            else:
                if project_replay:
                    from slie_cpp.isolation import project_repairs

                    J, details = project_repairs(J, repair)
                    history[-1]["replay_projection"] = details
                direction = solve(J, rhs)
            if restore_confidence and step == 0:
                expected = margins + np.asarray(J[:len(rows)], dtype=float) @ direction
            if restore_confidence and step == 1 and not eligible:
                from slie_cpp.planner import recovery_radius, restore_step

                protected = ~repair
                forecast = np.maximum(0, baseline[protected] - expected[protected])
                actual = np.maximum(0, baseline[protected] - margins[protected])
                info = dict(predicted_shortfall=float(forecast.sum()),
                            measured_shortfall=float(actual.sum()), applied=False)
                history[-1]["restoration"] = info
                trial = restore_step(delta, J, baseline, margins, protected, plan)
                if trial is not None:
                    scale = plan.scale if plan else 1.0
                    radius = np.linalg.norm(delta / scale)
                    recovery_limit = recovery_radius(
                        radius, baseline[repair], expected[repair], margins[repair])
                    info.update(applied=True,
                                change_fraction=float(np.linalg.norm((trial - delta) / scale) / radius),
                                norm_ratio=float(np.linalg.norm(trial / scale) / radius))
                    # Spend the second ordinary iteration on the correction.
                    # The full forward pass and all selection gates run as usual.
                    delta = trial
                    continue
            # Keep the bound for subsequent ordinary steps only if the
            # correction preserved winners but still missed a repair.
            if step == 2 and (np.all(margins[repair] > 0)
                              or any(v["lost"] for v in checks.values())):
                recovery_limit = None
            if recovery_limit is not None and step < 8:
                from slie_cpp.planner import limit_recovery

                adjustment = None
                incomplete = np.any(margins[repair] <= 0)
                if feedback is not None and incomplete:
                    adjustment, history[-1]["feedback"] = feedback.correction(
                        history[-2]["lead_balance"]["fraction"], int(repair.sum()))
                direction, history[-1]["recovery"] = limit_recovery(
                    direction if adjustment is None else adjustment, recovery_limit, plan)
                if adjustment is None and repair.sum() > 1 and np.any(margins[repair] > 0):
                    from slie_cpp.repair_leads import balance, ForecastFeedback

                    # Mixed leads cannot trigger joint restoration here, so the
                    # next measurement unambiguously belongs to this proposal.
                    scratch = ForecastFeedback(direction) if incomplete and step < 7 else None
                    direction, info = balance(net, current, ids, direction, rows, margins,
                                              feedback=scratch)
                    history[-1]["lead_balance"] = info
                    if info["applied"] and scratch is not None and scratch.records:
                        pending_feedback = scratch
                    scratch = None
            if (restore_confidence and not joint_attempted and 1 < step < 8
                    and not eligible and np.all(margins[repair] > 0)
                    and all(g > 0 for g in gaps) and all(not v["lost"] for v in checks.values())
                    and np.any(margins[~repair] < baseline[~repair])):
                from slie_cpp.planner import restore_joint

                joint_attempted = True
                correction = restore_joint(delta, J, baseline, margins, repair, plan)
                info = dict(applied=correction is not None)
                history[-1]["joint_restoration"] = info
                if correction is not None:
                    deferred = delta + direction
                    delta, forecast = correction
                    info.update(forecast)
                    continue
            if not line_search and edit_radius is None:
                delta += direction
            else:

                probes = []

                def measure(trial, goals=goals):
                    weights = weights_at(trial)
                    values = []
                    winners = {}
                    for i, row in enumerate(rows):
                        value, winner = objective(weights, row)
                        if winner is not None:
                            winners[i] = int(winner.item())
                        values.append(float(value.item()))
                    m = np.asarray(values)
                    penalty = 0.0
                    if pairs:
                        diffs = []
                        for tokens, i, j in pairs:
                            logits = net.logits(weights, tokens)
                            diffs.append(float((logits[i] - logits[j]).item()))
                        penalty = float(np.sqrt(np.mean((np.asarray(diffs) - reference)**2)))
                    shortfall = float(np.maximum(0, 1.5 - m[repair]).sum())
                    drift_cost = float(np.maximum(0, goals[~repair] - m[~repair]).sum())
                    cost = shortfall + drift_cost + penalty
                    if not math.isfinite(cost):
                        probes.append(None)
                        return math.inf
                    checks = protection_check(rows, baseline, goals, m, winners)
                    probes.append(dict(loss=cost, repair=shortfall, guard=drift_cost,
                                       competitor_rms=penalty, protection=checks))
                    if not all(v["passed"] for v in checks.values()):
                        return math.inf
                    return cost

                if step == 8:
                    break
                delta, fraction = backtrack(delta, direction, loss, measure)
                history[-1]["fraction"] = fraction
                history[-1]["probes"] = probes
                if edit_radius is not None:
                    if folder is None and step == 0:
                        predicted = np.asarray(J[:len(rows)]) @ direction
                        preview = {
                            "full": weights_at(direction),
                            "accepted": weights_at(delta),
                            "expected_change": predicted.tolist(),
                            "step": history[-1],
                        }
                        if not complete_preview:
                            return preview
                if not fraction:
                    break
    native_check = history[best_step].get("native_preflight")
    if native_source is not None and best_step > 0 and not select_native:
        from slie_cpp.projection_preview import evaluate
        model, build = native_source
        native_check = evaluate(model, rows, build, masks, saved)
        history[best_step]["native_preflight"] = native_check
    if native_preview:
        # Return measurements only. No deltas, tensors or export capability.
        chosen = history[best_step]
        repaired = sum(chosen["margins"][i] > 0 for i in np.flatnonzero(repair))
        feasible = (best_step > 0 and chosen["eligible"] and repaired == int(repair.sum())
                    and all(g > 0 for g in chosen.get("answer_gaps", [])))
        if native_check is not None:
            feasible = feasible and native_check["feasible"]
        return dict(history=history, best_step=best_step, repaired=repaired,
                    repairs=int(repair.sum()), feasible=feasible)
    if folder is None:
        if preview is None:
            raise RuntimeError("no proposed update")
        return dict(preview, history=history, best=best, final=weights_at(saved))
    if not np.any(saved) or (native_check is not None and not native_check["feasible"]):
        (folder / "fit_rejected.json").write_text(
            json.dumps({"history": history, "best_step": best_step, "best": best})
        )
        if native_check is not None and not native_check["protected"]:
            raise NoImprovement("selected update failed native protection before export")
        if native_check is not None and not native_check["feasible"]:
            raise NoImprovement("selected update lacks verified native repairs before export")
        raise NoImprovement("no improving update")
    if isolate.any() and not interaction:
        overlap["relative_leakage"] = float(
            np.linalg.norm(q @ saved) / np.linalg.norm(saved)
        )
        if overlap["relative_leakage"] > 1e-6:
            raise ArithmeticError("leaky projection")
        (folder / "projection.json").write_text(json.dumps(overlap, indent=2))
    if plan:
        (folder / "plan.json").write_text(json.dumps(plan.describe(saved), indent=2))
    dest = folder / "edits"
    dest.mkdir()
    off = 0
    counts = {}
    for k, index in masks.items():
        base = np.asarray(original[k]).flatten()
        edit = np.zeros_like(base)
        edit[index] = saved[off : off + len(index)]
        off += len(index)
        changed = np.flatnonzero(base + edit != base)
        if (
            not len(changed)
            or not np.isin(changed, index).all()
            or not np.isfinite(edit).all()
        ):
            raise ValueError("mask mismatch")
        counts[k] = len(changed)
        edit.tofile(dest / (k + ".bin"))
    (folder / "fit.json").write_text(
        json.dumps({"history": history, "changed": counts, "best": best, "best_step": best_step})
    )


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def validate(rows, vocab, context):
    seen = set()
    for row in rows:
        tokens = row["x"]
        if (
            not isinstance(tokens, list)
            or not 0 < len(tokens) <= context
            or type(row["repair"]) is not bool
            or (
                "guard" in row
                and (
                    row["repair"]
                    or row["guard"] not in ("confidence", "behavior", "isolate", "profile")
                )
            )
            or any(
                type(t) is not int or not 0 <= t < vocab
                for t in [*tokens, row["target"]]
            )
            or tuple(tokens) in seen
        ):
            raise ValueError("invalid or duplicate training decision")
        seen.add(tuple(tokens))
    if {row["repair"] for row in rows} != {True, False}:
        raise ValueError("both repairs and guards required")


def load_decoder(model, root, build, *, analysis=False):
    """Read typed config and decoded tensors from the same validated native mapping."""
    bridge = build / "slie-attention-weights"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        with (folder / "shapes").open("x") as out:
            subprocess.run(
                [bridge, model, folder / "weights", "--analysis"],
                stdout=out,
                check=True,
            )
        cfg = dict(
            line.split()
            for line in (folder / "weights" / "config").read_text().splitlines()
        )
        if cfg["architecture"] != "qwen2" and not analysis:
            raise ValueError("architecture is restricted to read-only analysis")
        net = Decoder(folder, cfg, analysis=analysis)
    return net, cfg


def protect_positions(net, cfg, masks, protect_from, root, build):
    """Filter a ranked proposal using a trusted, pinned ancestor of the current model."""
    from slie_cpp.planner import unchanged_positions

    anchor, expected = protect_from
    if digest(anchor) != expected:
        raise ValueError("wrong protection checkpoint")
    ref, reference_cfg = load_decoder(anchor, root, build)
    if cfg != reference_cfg or ref.graph != net.graph or digest(anchor) != expected:
        raise ValueError("incompatible protection checkpoint")
    return unchanged_positions(ref.candidates, net.candidates, masks)


def build_candidate(
    model,
    rows,
    root,
    build,
    *,
    protect_rivals=False,
    interaction=False,
    profile_path=None,
    budget=None,
    factor_bytes=None,
    line_search=False,
    protect_from=None,
    audit_conversion=False,
    answer_pairs=None,
    edit_radius=None,
    selection_groups=None,
    challengers=False,
    normalized=False,
    project_replay=False,
    restore_confidence=False,
    align_native=False,
    preview_native=False,
    planning_windows=None,
    cpu_fit=False,
):
    """Fit a frozen GGUF or report native alignment feasibility without saving edits."""
    if type(cpu_fit) is not bool:
        raise ValueError("invalid CPU fitting policy")
    if type(preview_native) is not bool or (preview_native and (
        not align_native or audit_conversion
    )):
        raise ValueError("native preview requires alignment without export auditing")
    if type(align_native) is not bool or (align_native and (
        interaction or line_search or edit_radius is not None or project_replay
        or any(r.get("guard") == "isolate" for r in rows)
    )):
        raise ValueError("native alignment requires direct joint fitting")
    window_id = None
    if planning_windows is not None:
        from slie_cpp.window_preview import bind_rows as validate_windows
        if not align_native:
            raise ValueError("planning windows require native alignment")
        window_id = validate_windows(planning_windows, rows)
    sha = digest(model)
    root.mkdir()
    bridge = build / "slie-attention-weights"
    rows = [dict(r) for r in rows]
    net, cfg = load_decoder(model, root, build)
    profile = None
    if profile_path is not None:
        from slie_cpp.profile import SensitivityProfile

        profile = SensitivityProfile.load(
            profile_path, sha, {k: v.shape for k, v in net.candidates.items()}
        )
    validate(rows, net.w["token_embd.weight"].shape[0], int(cfg["context_length"]))
    from slie_cpp.answer_pairs import bind_pairs
    bound = bind_pairs(rows, answer_pairs, net.w["token_embd.weight"].shape[0], int(cfg["context_length"]))
    (root / "training.json").write_text(
        json.dumps(
            {
                "model": sha,
                "config": cfg,
                "rows": rows,
                "protect_rivals": protect_rivals,
                "interaction": interaction,
                "profile_sha256": digest(profile_path) if profile else None,
                "budget": budget,
                **({"factor_bytes": factor_bytes} if factor_bytes is not None else {}),
                "line_search": line_search,
                "edit_radius": edit_radius,
                "bounded_backtrack": edit_radius is not None,
                "selection_groups": selection_groups,
                "challengers": challengers,
                "normalized": normalized,
                "project_replay": project_replay,
                "restore_confidence": restore_confidence,
                "cpu_fit": cpu_fit,
                "align_native": align_native,
                **({"window_id": window_id} if window_id else {}),
                **({"answer_pairs": bound} if bound else {}),
            }
        )
    )
    diagnostics = {}
    masks, scores = rank(net, rows, diagnostics, budget, selection_groups=selection_groups,
                         factor_bytes=factor_bytes)
    if protect_from is not None:
        masks, counts = protect_positions(net, cfg, masks, protect_from, root, build)
        expected = protect_from[1]
        (root / "protection.json").write_text(
            json.dumps({"anchor": expected, "parent": sha, "matrices": counts})
        )
    if diagnostics:
        for key, mask in masks.items():
            info = diagnostics[key]
            if set(mask % info["width"]).intersection(info["frozen_columns"]):
                raise RuntimeError("selected frozen feature")
        (root / "features.json").write_text(json.dumps(diagnostics))
    (root / "selection.json").write_text(
        json.dumps(
            {
                "model": sha,
                "scores": scores,
                "mask": {k: v.tolist() for k, v in masks.items()},
                "rows": rows,
            }
        )
    )
    native_gaps = None
    if align_native:
        from slie_cpp.guard_audit import native_guard_gaps
        native_gaps = native_guard_gaps(model, rows, build)
    # Keep forward measurements and derivatives on the same device for every
    # iterate, including the original checkpoint and any restoration attempts.
    with mx.stream(mx.cpu) if cpu_fit else nullcontext():
        if cpu_fit and mx.default_device().type != mx.cpu:
            raise RuntimeError("CPU fitting stream unavailable")
        result = fit(
            net,
            rows,
            {k: v.tolist() for k, v in masks.items()},
            None if preview_native else root,
            protect_rivals,
            interaction,
            profile,
            line_search,
            bound,
            edit_radius,
            challengers,
            normalized,
            project_replay=project_replay,
            restore_confidence=restore_confidence,
            native_gaps=native_gaps,
            complete_preview=preview_native,
            native_source=(model, build) if align_native or audit_conversion else None,
            planning_windows=planning_windows,
        )
    if digest(model) != sha:
        raise ValueError("checkpoint changed")
    if planning_windows is not None and validate_windows(planning_windows, rows) != window_id:
        raise PermissionError("planning preview changed before export")
    if preview_native:
        report = root / "preview.json"
        report.write_text(json.dumps(result, allow_nan=False))
        return report
    candidate = root / "candidate.gguf"
    actual = subprocess.check_output(
        [bridge, model, root / "edits", candidate, "--internal"], text=True
    ).strip()
    if actual != digest(candidate) or digest(model) != sha:
        raise ValueError("GGUF integrity check failed")
    (root / "candidate.sha256").write_text(actual + "\n")
    if any("guard" in r for r in rows):
        from slie_cpp.guard_audit import audit

        if audit_conversion:
            from slie_cpp.conversion_audit import audit_export

            edits = {k: (root / "edits" / (k + ".bin")).stat().st_size for k in masks}
            report, evidence = audit_export(model, candidate, rows, build, edits, root)
            (root / "conversion.json").write_text(json.dumps(evidence, allow_nan=False))
        else:
            report = audit(model, candidate, rows, build)
        (root / "guard_audit.json").write_text(json.dumps(report, indent=2))
        if not all(group["passed"] for group in report.values()):
            raise RuntimeError(
                "candidate failed native guard checks, retained for diagnostics only"
            )
    return candidate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("decisions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--build", type=Path, default=Path("build-context"))
    parser.add_argument("--protect-rivals", action="store_true")
    parser.add_argument("--audit-conversion", action="store_true")
    parser.add_argument("--interaction-aware", action="store_true")
    parser.add_argument("--edit-radius", type=float)
    parser.add_argument("--challengers", action="store_true")
    parser.add_argument("--normalized", action="store_true")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--budget-per-matrix", type=int)
    parser.add_argument("--factor-bytes", type=int, help="CPU ranking factor storage budget in bytes")
    parser.add_argument(
        "--protect-from",
        type=Path,
        help="trusted ancestor GGUF matching protection_sha256 in decisions",
    )
    parser.add_argument("--align-native", action="store_true")
    parser.add_argument("--preview-native", action="store_true",
                        help="report native alignment feasibility without exporting weights")
    parser.add_argument("--restore-confidence", action="store_true")
    parser.add_argument("--cpu-fit", action="store_true",
                        help="use a CPU stream for all fitting measurements and gradients")
    args = parser.parse_args()
    data = json.loads(args.decisions.read_text())
    if digest(args.model) != data["model"]:
        raise ValueError("wrong checkpoint for decisions")
    try:
        candidate = build_candidate(
            args.model,
            data["rows"],
            args.output,
            args.build,
            protect_rivals=args.protect_rivals,
            interaction=args.interaction_aware,
            audit_conversion=args.audit_conversion,
            answer_pairs=data.get("answer_pairs"),
            selection_groups=data.get("selection_groups"),
            profile_path=args.profile,
            edit_radius=args.edit_radius,
            challengers=args.challengers,
            normalized=args.normalized,
            restore_confidence=args.restore_confidence,
            cpu_fit=args.cpu_fit,
            align_native=args.align_native or args.preview_native,
            preview_native=args.preview_native,
            planning_windows=data.get("planning_windows"),
            budget=args.budget_per_matrix,
            factor_bytes=args.factor_bytes,
            protect_from=(args.protect_from, data["protection_sha256"])
            if args.protect_from
            else None,
        )
    except NoImprovement as exc:
        from slie_cpp.training_scratch import NO_IMPROVEMENT
        print(exc)
        raise SystemExit(NO_IMPROVEMENT) from None
    print(candidate)
