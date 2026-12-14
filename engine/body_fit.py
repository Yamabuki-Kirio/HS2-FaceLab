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


def clamp_body_sliders(b, has_side=False, b_anchor=None, clothed_loose=False):
    """Keep all mutable body sliders within realistic human bounds (preserving height 0 and nipples 7,8,32)."""
    y = np.asarray(b, dtype=np.float32).copy()
    for idx in range(1, 32):
        if idx in (7, 8):
            continue
        lo, hi = 0.12, 0.88
        if not has_side and idx == 1:
            lo, hi = (0.28, 0.52) if clothed_loose else (0.22, 0.78)
        elif not has_side and idx in (2, 3, 4, 5, 6):
            lo, hi = (0.35, 0.62) if clothed_loose else (0.25, 0.72)
        elif idx == 10:
            lo, hi = (0.24, 0.62) if clothed_loose else (0.18, 0.82)
        elif clothed_loose and idx in (14, 15, 16, 17, 18, 19, 20):
            lo, hi = 0.24, 0.56
        elif clothed_loose and idx in (21, 22, 23, 24):
            lo, hi = 0.28, 0.72
        elif idx == 25:
            lo, hi = (0.18, 0.78) if clothed_loose else (0.16, 0.84)
        elif idx in (29, 30, 31) and clothed_loose:
            lo, hi = 0.24, 0.65
        elif idx == 29:
            lo, hi = 0.18, 0.84
        y[idx] = float(np.clip(y[idx], lo, hi))
    return y


def refine_step(b, abmx, f_cur, f_goal, w_f, prof, locks, s_cur=None, s_goal=None, w_s=None, use_abmx=False, b_anchor=None, clothed_loose=False):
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

    # Damped normal equations with global anchor prior & adjacent limb/shoulder-neck smoothness
    if clothed_loose:
        anchor = np.full(33, 0.48, dtype=np.float32)
        anchor[1] = 0.42
        anchor[6] = 0.50
        anchor[14] = 0.45
        anchor[15] = 0.46
        anchor[16] = 0.42
        anchor[17] = 0.44
        anchor[18] = 0.44
        anchor[19] = 0.42
        anchor[20] = 0.44
    else:
        anchor = np.clip(np.asarray(b_anchor if b_anchor is not None else b, dtype=np.float32), 0.30, 0.68)
    lam_step = 0.75 if clothed_loose else 0.65
    lam_anc_base = 0.55 if clothed_loose else 0.18

    n_cols = A.shape[1]
    H = A.T @ A + lam_step * np.eye(n_cols, dtype=np.float32)
    rhs = A.T @ r
    pos_map = {idx: pos for pos, idx in enumerate(active)}

    for idx, pos in pos_map.items():
        w_anc = lam_anc_base
        if (not has_side) and idx in (1, 2, 3, 4, 5, 6):
            w_anc += (2.20 if (idx == 1 and clothed_loose) else (1.40 if clothed_loose else 0.20))
        if clothed_loose and idx in (14, 15, 16, 17, 18, 19, 20):
            w_anc += 1.25
        H[pos, pos] += w_anc
        rhs[pos] += w_anc * (float(anchor[idx]) - float(b[idx]))

    smooth_pairs = (
        (25, 26, 0.60), (26, 27, 0.55), (27, 28, 0.40),
        (29, 30, 0.55), (30, 31, 0.50),
        (10, 12, 0.45), (12, 14, 0.40), (14, 16, 0.40),
    )
    for i, j, w_sm in smooth_pairs:
        pi, pj = pos_map.get(i), pos_map.get(j)
        if pi is not None and pj is not None:
            w2 = float(w_sm * w_sm)
            diff = float(b[j] - b[i])
            H[pi, pi] += w2
            H[pj, pj] += w2
            H[pi, pj] -= w2
            H[pj, pi] -= w2
            rhs[pi] += w2 * diff
            rhs[pj] -= w2 * diff

    delta = np.linalg.solve(H, rhs)

    y = b.copy()
    z = abmx.copy()
    k = len(active)
    if k > 0:
        db = np.clip(delta[:k], -0.22, 0.22)
        for pos, idx in enumerate(active):
            y[idx] = float(np.clip(y[idx] + db[pos], 0.12, 0.88))
        # When no side photo is given, couple depth sliders mildly to width deltas
        if not has_side:
            active_set = set(active)
            for w_idx, z_idx in WZ_PAIRS:
                if w_idx in active_set and z_idx in active_set:
                    dw = y[w_idx] - b[w_idx]
                    # Keep gentle Z coherence with width change without fighting direct Z solve
                    y[z_idx] = float(np.clip(0.5 * y[z_idx] + 0.5 * (b[z_idx] + 0.60 * dw), 0.12, 0.88))
        y = clamp_body_sliders(y, has_side=has_side, b_anchor=anchor, clothed_loose=clothed_loose)
        y = inherit_body(y, b, locks)
    if use_abmx:
        da = np.clip(delta[k:], -0.05, 0.05)
        for gi in range(5):
            lo, hi = (0.85, 1.15) if gi < 2 else (0.90, 1.10)
            z[gi] = float(np.clip(z[gi] + da[gi], lo, hi))
    return y, z


def optimize_body(b_init, abmx_init, target_cm, f_goal, w_f, prof, render_fn, solve_height_fn,
                  locks=('头身比',), s_goal=None, w_s=None, use_abmx=False, iterations=4, clothed_loose=False):
    """Run closed-loop body optimization at exact target_cm."""
    b_init_use = np.asarray(b_init, dtype=np.float32)
    if clothed_loose:
        b_init_use = inherit_body(
            clamp_body_sliders(b_init_use, has_side=(s_goal is not None), clothed_loose=True),
            b_init_use, locks,
        )
    b_cur, meas = solve_height_fn(target_cm, b_init_use, abmx_init)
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
                                     s_cur, s_goal, w_s, use_abmx=use_abmx,
                                     b_anchor=b_init_use, clothed_loose=clothed_loose)
        b_cur, meas = solve_height_fn(target_cm, b_next, a_next)
        a_cur = a_next

    # Final exact height verification on best candidate
    best_b, best_meas = solve_height_fn(target_cm, best_b, best_a)
    return best_b, best_a, best_meas, best_err, history


def calibrate_merged_proportions(
    target_body_rgb,
    b_in,
    abmx_in,
    target_cm,
    render_bare_fn,
    render_clothed_fn,
    solve_height_fn,
):
    """Post-merge visual calibration of head-shoulder, neck transition & limb continuity with real hair active."""
    _, _, mt, _ = analyze_front(target_body_rgb)
    t_prop = mt.get('proportions', {})
    t_loose = bool(mt.get('clothed_loose', False))
    t_head_h = float(t_prop.get('true_head_height_ratio', 0.135))
    t_f2sh = float(t_prop.get('face_to_sh_bone', 0.62))
    t_vhs = float(t_prop.get('visual_head_to_shoulder', 0.58))
    t_neck = float(t_prop.get('neck_to_head_ratio', 0.34))

    # Clamp & enforce neck-shoulder-limb anatomical harmony first without mutating face sliders/hair
    b_work = clamp_body_sliders(b_in, has_side=False, b_anchor=b_in, clothed_loose=t_loose)
    b_work[10] = float(np.clip(b_work[10], 0.32, 0.54))
    b_work[12] = float(np.clip(b_work[12], 0.44, 0.66))
    b_work[29] = float(np.clip(b_work[29], 0.38, 0.58))
    if t_loose:
        b_work[30] = float(np.clip(b_work[30], 0.24, 0.65))
        b_work[31] = float(np.clip(b_work[31], 0.24, 0.65))
    if abs(b_work[25] - b_work[26]) > 0.16:
        b_work[25] = float(np.clip(b_work[26] + np.sign(b_work[25] - b_work[26]) * 0.16, 0.18, 0.78))
    if abs(b_work[26] - b_work[27]) > 0.16:
        mid_leg = 0.5 * (b_work[26] + b_work[27])
        b_work[26] = float(np.clip(mid_leg + np.sign(b_work[26] - mid_leg) * 0.08, 0.18, 0.78))
        b_work[27] = float(np.clip(mid_leg - np.sign(b_work[26] - mid_leg) * 0.08, 0.18, 0.78))

    def _eval(b_cand, tag):
        b_ex, meas = solve_height_fn(target_cm, b_cand, abmx_in)
        cp = None
        if render_clothed_fn is not None:
            pf_c = render_clothed_fn(f'pcal_c_{tag}', b_ex, abmx_in)
            try:
                _, _, mc_c, _ = analyze_front(image(pf_c))
                cp = mc_c.get('proportions', {})
            except ValueError:
                cp = None
        if cp is None:
            pf = render_bare_fn(f'pcal_b_{tag}', b_ex, abmx_in)
            _, _, mc, _ = analyze_front(image(pf))
            cp = mc.get('proportions', {})
        # Joint visual proportion error (true head height ratio + clothed visual head-to-shoulder + neck-head balance)
        e_h = abs(float(cp.get('true_head_height_ratio', t_head_h)) - t_head_h) / 0.015
        e_vhs = abs(float(cp.get('visual_head_to_shoulder', t_vhs)) - t_vhs) / 0.055
        e_neck = abs(float(cp.get('neck_to_head_ratio', t_neck)) - t_neck) / 0.12
        err = 0.50 * e_h + 0.38 * e_vhs + 0.12 * e_neck
        return err, b_ex, meas, cp

    best_err, best_b, best_meas, best_cp = _eval(b_work, 'init')
    init_err, init_cp = best_err, dict(best_cp)

    for it in range(3):
        dh = t_head_h - float(best_cp.get('true_head_height_ratio', t_head_h))
        dv = t_vhs - float(best_cp.get('visual_head_to_shoulder', t_vhs))
        if abs(dh) < 0.004 and abs(dv) < 0.025:
            break
        cand = best_b.copy()
        cand[9] = float(np.clip(best_b[9] + np.clip(dh * 5.0 + dv * 0.45, -0.14, 0.14), 0.36, 0.88))
        if dv < -0.04:
            cand[12] = float(np.clip(best_b[12] + min(0.06, -dv * 0.35), 0.44, 0.66))
            cand[29] = float(np.clip(best_b[29] + min(0.05, -dv * 0.25), 0.38, 0.58))
        elif dv > 0.04:
            cand[12] = float(np.clip(best_b[12] - min(0.06, dv * 0.35), 0.44, 0.66))
            cand[29] = float(np.clip(best_b[29] - min(0.05, dv * 0.25), 0.38, 0.58))
        err_c, b_c, m_c, cp_c = _eval(cand, f'it{it}')
        if err_c < best_err - 0.02:
            best_err, best_b, best_meas, best_cp = err_c, b_c, m_c, cp_c
        else:
            break

    cl_path = render_clothed_fn('pcal_clothed', best_b, abmx_in) if render_clothed_fn else None
    cl_cp = {}
    if cl_path is not None:
        try:
            _, _, m_cl, _ = analyze_front(image(cl_path))
            cl_cp = m_cl.get('proportions', {})
        except ValueError:
            cl_cp = {}

    diag = dict(
        init_err=round(float(init_err), 4),
        best_err=round(float(best_err), 4),
        target_proportions=t_prop,
        init_proportions=init_cp,
        final_proportions=best_cp,
        clothed_proportions=cl_cp,
        head_size_slider=round(float(best_b[9]), 4),
    )
    return best_b, best_meas, diag
