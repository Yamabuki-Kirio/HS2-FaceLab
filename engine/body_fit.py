"""Closed-loop damped Gauss-Newton body fitting against live HS2 renders."""
import hashlib
import numpy as np
from tools.client import ROOT
from .vision import image
from .body_vision import analyze_front, analyze_side

# Region groups (keeps 0=ssHeight out of region locks because target cm sets it; keeps 7,8,32 nipples untouched)
BODY_GROUPS = {
    '头身比': [9],
    '上身肩颈': [10, 11, 12, 13, 14, 15, 16, 17],
    '胸部': [1, 2, 3, 4, 5, 6],
    '腰臀': [18, 19, 20, 21, 22, 23, 24],
    '腿部': [25, 26, 27, 28],
    '手臂': [29, 30, 31],
}

# Typical normalization scales for 18 front features and 4 side features
FRONT_SCALE = np.array([
    0.015, 0.020, 0.012, 0.015, 0.015,
    0.015, 0.045, 0.018, 0.018, 0.015,
    0.012, 0.010, 0.010, 0.006,
    0.008, 0.007, 0.025, 0.015,
], dtype=np.float32)

SIDE_SCALE = np.array([0.015, 0.014, 0.016, 0.012], dtype=np.float32)

# Width -> Depth coupling when no side photo is given
WZ_PAIRS = [(10, 11), (12, 13), (14, 15), (16, 17), (19, 20), (21, 22)]


def load_body_profile(template=None):
    path = ROOT / 'models' / 'body_base.npz'
    if not path.exists():
        return None
    with np.load(path) as z:
        if str(z['version']) != '0.5.0':
            return None
        if template is not None:
            sha = hashlib.sha256(template.read_bytes()).hexdigest()
            exact = (str(z['sha']) == sha)
        else:
            exact = True
        return dict(
            J_front=z['J_front'].copy(),
            J_side=z['J_side'].copy(),
            J_abmx_f=z['J_abmx_f'].copy(),
            J_abmx_s=z['J_abmx_s'].copy(),
            exact=exact,
        )


def allowed_indices(locks):
    locked = {i for name in locks for i in BODY_GROUPS.get(name, ())}
    locked.update((0, 7, 8, 32))
    return [i for i in range(33) if i not in locked]


def inherit_body(x, anchor, locks):
    y = x.copy()
    for name in locks:
        idx = BODY_GROUPS.get(name, ())
        if idx:
            y[idx] = anchor[idx]
    return y


def body_loss(f_cur, f_goal, w_f, s_cur=None, s_goal=None, w_s=None):
    num = np.sum(w_f * ((f_cur - f_goal) / FRONT_SCALE) ** 2)
    den = np.sum(w_f)
    if s_cur is not None and s_goal is not None and w_s is not None and np.sum(w_s) > 0:
        num += np.sum(w_s * ((s_cur - s_goal) / SIDE_SCALE) ** 2)
        den += np.sum(w_s)
    return float(np.sqrt(num / max(den, 1e-6)))


def refine_step(b, abmx, f_cur, f_goal, w_f, prof, locks, s_cur=None, s_goal=None, w_s=None, use_abmx=False):
    active = allowed_indices(locks)
    if not active and not use_abmx:
        return b.copy(), abmx.copy()

    # Build weighted Jacobian A (m x k) and residual r (m)
    rows_A = []
    rows_r = []

    sqrt_wf = np.sqrt(w_f) / FRONT_SCALE
    Jf = prof['J_front'][:, active]
    rows_A.append(Jf * sqrt_wf[:, None])
    rows_r.append(np.clip((f_goal - f_cur) / FRONT_SCALE, -2.5, 2.5) * np.sqrt(w_f))

    has_side = s_cur is not None and s_goal is not None and w_s is not None and np.sum(w_s) > 0
    if has_side:
        sqrt_ws = np.sqrt(w_s) / SIDE_SCALE
        Js = prof['J_side'][:, active]
        rows_A.append(Js * sqrt_ws[:, None])
        rows_r.append(np.clip((s_goal - s_cur) / SIDE_SCALE, -2.5, 2.5) * np.sqrt(w_s))

    A_body = np.vstack(rows_A) if active else np.zeros((rows_A[0].shape[0], 0), dtype=np.float32)
    r = np.concatenate(rows_r)

    if use_abmx:
        parts = [prof['J_abmx_f'] * sqrt_wf[:, None]]
        if has_side:
            parts.append(prof['J_abmx_s'] * (np.sqrt(w_s) / SIDE_SCALE)[:, None])
        A_abmx = np.vstack(parts)
        A = np.hstack([A_body, A_abmx])
    else:
        A = A_body

    if A.shape[1] == 0:
        return b.copy(), abmx.copy()

    # Damped normal equations (Ridge regression in parameter space)
    lam = 0.65
    H = A.T @ A + lam * np.eye(A.shape[1], dtype=np.float32)
    delta = np.linalg.solve(H, A.T @ r)

    y = b.copy()
    z = abmx.copy()
    k = len(active)
    if k > 0:
        db = np.clip(delta[:k], -0.22, 0.22)
        for pos, idx in enumerate(active):
            y[idx] = float(np.clip(y[idx] + db[pos], -0.15, 1.15))
        # When no side photo is given, couple depth sliders mildly to width deltas
        if not has_side:
            active_set = set(active)
            for w_idx, z_idx in WZ_PAIRS:
                if w_idx in active_set and z_idx in active_set:
                    dw = y[w_idx] - b[w_idx]
                    # Keep gentle Z coherence with width change without fighting direct Z solve
                    y[z_idx] = float(np.clip(0.5 * y[z_idx] + 0.5 * (b[z_idx] + 0.60 * dw), -0.15, 1.15))
    if use_abmx:
        da = np.clip(delta[k:], -0.05, 0.05)
        for gi in range(5):
            lo, hi = (0.85, 1.15) if gi < 2 else (0.90, 1.10)
            z[gi] = float(np.clip(z[gi] + da[gi], lo, hi))
    return y, z


def optimize_body(b_init, abmx_init, target_cm, f_goal, w_f, prof, render_fn, solve_height_fn,
                  locks=('头身比',), s_goal=None, w_s=None, use_abmx=False, iterations=4):
    """Run closed-loop body optimization at exact target_cm."""
    b_cur, meas = solve_height_fn(target_cm, b_init, abmx_init)
    a_cur = np.asarray(abmx_init, dtype=np.float32).copy()
    best_b = b_cur.copy()
    best_a = a_cur.copy()
    best_meas = meas
    best_err = float('inf')
    history = []

    for step in range(iterations + 1):
        pf, ps = render_fn(step, b_cur, a_cur, s_goal is not None)
        try:
            f_cur, _, mf, _ = analyze_front(image(pf))
        except ValueError:
            break
        s_cur = None
        if ps is not None and s_goal is not None:
            try:
                s_cur, _, _, _ = analyze_side(image(ps))
            except ValueError:
                s_cur = None
        err = body_loss(f_cur, f_goal, w_f, s_cur, s_goal, w_s)
        if err < best_err - 1e-4:
            best_err = err
            best_b = b_cur.copy()
            best_a = a_cur.copy()
            best_meas = meas
            history.append(dict(step=step, error=err, height_cm=meas['height_cm'],
                                bust_cm=meas['bust_cm'], waist_cm=meas['waist_cm'], hip_cm=meas['hip_cm']))
        elif step > 0:
            # Try one damped midpoint before stopping so slight overshoot recovers cleanly
            b_damp = 0.5 * (best_b + b_cur)
            a_damp = 0.5 * (best_a + a_cur)
            b_damp, meas_damp = solve_height_fn(target_cm, b_damp, a_damp)
            pf_d, ps_d = render_fn(step + 100, b_damp, a_damp, s_goal is not None)
            try:
                f_d, _, _, _ = analyze_front(image(pf_d))
            except ValueError:
                break
            s_d = None
            if ps_d is not None and s_goal is not None:
                try:
                    s_d, _, _, _ = analyze_side(image(ps_d))
                except ValueError:
                    s_d = None
            err_d = body_loss(f_d, f_goal, w_f, s_d, s_goal, w_s)
            if err_d < best_err - 1e-4:
                best_err = err_d
                best_b = b_damp.copy()
                best_a = a_damp.copy()
                best_meas = meas_damp
                f_cur, s_cur = f_d, s_d
                b_cur, a_cur, meas = b_damp, a_damp, meas_damp
                history.append(dict(step=step, error=err_d, height_cm=meas_damp['height_cm'],
                                    bust_cm=meas_damp['bust_cm'], waist_cm=meas_damp['waist_cm'], hip_cm=meas_damp['hip_cm']))
            else:
                break
        if prof is None or step == iterations:
            break
        b_next, a_next = refine_step(b_cur, a_cur, f_cur, f_goal, w_f, prof, locks,
                                     s_cur, s_goal, w_s, use_abmx=use_abmx)
        b_cur, meas = solve_height_fn(target_cm, b_next, a_next)
        a_cur = a_next

    # Final exact height verification on best candidate
    best_b, best_meas = solve_height_fn(target_cm, best_b, best_a)
    return best_b, best_a, best_meas, best_err, history
