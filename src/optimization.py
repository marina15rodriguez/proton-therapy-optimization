"""Cost functions and gradient descent optimization for proton therapy planning."""

import numpy as np


def cost_and_grad_one_region(d_r, B_r, u, typ, thr):
    """Compute cost and gradient for a single region of interest.

    Args:
        d_r: dose vector for the region
        B_r: beamlet submatrix for the region
        u:   optimization variable (x = u^2 ensures non-negativity)
        typ: constraint type — "max", "min", "mean_max", "body_max"
        thr: dose threshold [Gy]

    Returns:
        (cost, gradient)
    """
    if typ == "body_max":
        worst = np.max(d_r - thr)
        if worst <= 0:
            return 0.0, np.zeros_like(u)
        viol_idx = np.argmax(d_r - thr)
        v = np.zeros_like(d_r)
        v[viol_idx] = 2 * worst
        return worst ** 2, (B_r.T @ v) * 2 * u

    if typ == "max":
        diff = d_r - thr
        viol_mask = diff > 0
        if not np.any(viol_mask):
            return 0.0, np.zeros_like(u)
        diff_v = diff[viol_mask]
        v = np.zeros_like(d_r)
        v[viol_mask] = 2.0 * diff_v / len(diff_v)
        return np.mean(diff_v ** 2), (B_r.T @ v) * 2 * u

    if typ == "min":
        diff = thr - d_r
        viol_mask = diff > 0
        if not np.any(viol_mask):
            return 0.0, np.zeros_like(u)
        diff_v = diff[viol_mask]
        v = np.zeros_like(d_r)
        v[viol_mask] = -2.0 * diff_v / len(diff_v)
        return np.mean(diff_v ** 2), (B_r.T @ v) * 2 * u

    if typ == "mean_max":
        mu = d_r.mean()
        if mu <= thr:
            return 0.0, np.zeros_like(u)
        diff = mu - thr
        v = np.ones_like(d_r) / len(d_r)
        return diff ** 2, 2 * diff * (B_r.T @ v) * 2 * u

    raise ValueError(f"Unknown cost type: {typ}")


def compute_total_cost_and_gradient(u, B, masks, constraints, verbose=False):
    """Compute weighted total cost and gradient over all constrained regions.

    Args:
        u:           optimization variable
        B:           beamlet matrix (N_voxels x N_beamlets)
        masks:       dict of boolean masks per organ
        constraints: dict of {organ: (type, threshold, weight)}
        verbose:     print per-organ breakdown

    Returns:
        (total_cost, gradient)
    """
    x = u * u
    d = B @ x
    total_cost = 0.0
    grad = np.zeros_like(u)

    if verbose:
        print(f"\n{'Region':<15} {'Cost':>10} {'Type':<10} {'Threshold':>10}")

    for organ, (ctype, thr, w) in constraints.items():
        if organ not in masks or not np.any(masks[organ]):
            continue
        region_idx = np.where(masks[organ])[0]
        c, g = cost_and_grad_one_region(d[region_idx], B[region_idx, :], u, ctype, thr)
        total_cost += w * c
        grad += w * g
        if verbose:
            print(f"{organ:<15} {c:10.4f} {ctype:<10} {thr:10.1f}")

    if verbose:
        print(f"\nTotal cost: {total_cost:.4f}  |  Gradient norm: {np.linalg.norm(grad):.4f}")

    return total_cost, grad


def gradient_descent(u0, B, masks, constraints, lr=1e-3, iters=200):
    """Run gradient descent to minimize the treatment plan cost.

    Args:
        u0:          initial beamlet weights
        B:           beamlet matrix
        masks:       organ masks
        constraints: dose constraints per organ
        lr:          learning rate (step size)
        iters:       number of iterations

    Returns:
        (cost_history, optimized_u)
    """
    u = u0.copy()
    costs = []
    for k in range(iters):
        cost, g = compute_total_cost_and_gradient(u, B, masks, constraints)
        costs.append(cost)
        if k % 20 == 0 or k == iters - 1:
            print(f"  iter {k:4d}  cost {cost:.4f}")
        u -= lr * g
        u = np.clip(u, 0, None)
    return costs, u


def adaptive_weight_adjustment(u0, B, masks, constraints, lr=5e-3, inner_iters=80, max_iters=3):
    """Iteratively adjust constraint weights to improve satisfaction.

    Increases weight of violated constraints and decreases weight of
    well-satisfied ones, then re-optimizes.

    Returns:
        (optimized_u, final_constraints, last_cost_trace)
    """
    u = u0.copy()
    current_constraints = {k: list(v) for k, v in constraints.items()}

    for iteration in range(max_iters):
        print(f"\n--- Weight Adjustment Iteration {iteration + 1} ---")
        cost_trace, u = gradient_descent(u, B, masks, current_constraints, lr=lr, iters=inner_iters)

        d = B @ (u ** 2)
        weight_changed = False

        for organ, (typ, thr, w) in current_constraints.items():
            if organ not in masks or not np.any(masks[organ]):
                continue
            d_r = d[masks[organ]]
            if typ == "max":
                current_val = d_r.max()
            elif typ == "min":
                current_val = d_r.min()
            else:
                current_val = d_r.mean()

            violation = max(0, current_val - thr) if typ != "min" else max(0, thr - current_val)
            relative = violation / thr if thr else 0

            print(f"  {organ:<15}: {typ} {current_val:.2f}/{thr:.1f} Gy  violation {violation:.2f} ({relative*100:.1f}%)  w={w:.1f}")

            if relative > 0.05:
                mult = 1 + min(relative ** 0.8 * 3, 3.0)
                current_constraints[organ][2] = w * mult
                print(f"    -> weight ↑ {w:.1f} -> {w * mult:.1f}")
                weight_changed = True
            elif relative < 0.01 and w > 0.1:
                new_w = max(0.1, w * 0.8)
                if abs(new_w - w) > 0.05:
                    current_constraints[organ][2] = new_w
                    weight_changed = True

        if not weight_changed:
            print("All constraints satisfied — stopping.")
            break

    return u, {k: tuple(v) for k, v in current_constraints.items()}, cost_trace
