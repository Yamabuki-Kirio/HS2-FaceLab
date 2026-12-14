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
                  locks=('头身比',), s_goal=None, w_s=None, use_abmx=False, iterations=4, clothed_loose=False,
                  b_warm=None, a_warm=None):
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

    def _measure_cand(tag, b_cand, a_cand):
        pf, ps = render_fn(tag, b_cand, a_cand, s_goal is not None)
        f_c, _, _, _ = analyze_front(image(pf))
        s_c = None
        if ps is not None and s_goal is not None:
            try:
                s_c, _, _, _ = analyze_side(image(ps))
            except ValueError:
                s_c = None
        return body_loss(f_c, f_goal, w_f, s_c, s_goal, w_s), f_c, s_c

    if b_warm is not None:
        try:
            err_0, f_0, s_0 = _measure_cand(-1, b_cur, a_cur)
            best_err = err_0
            history.append(dict(step=0, error=err_0, height_cm=meas['height_cm'],
                                bust_cm=meas['bust_cm'], waist_cm=meas['waist_cm'], hip_cm=meas['hip_cm']))
            b_wu = inherit_body(np.asarray(b_warm, dtype=np.float32), b_init_use, locks)
            a_wu = np.asarray(a_warm if a_warm is not None else a_cur, dtype=np.float32).copy()
            b_wx, meas_w = solve_height_fn(target_cm, b_wu, a_wu)
            err_w, f_w, s_w = _measure_cand(-2, b_wx, a_wu)
            if err_w < best_err - 1e-4:
                best_err = err_w
                best_b, best_a, best_meas = b_wx.copy(), a_wu.copy(), meas_w
                b_cur, a_cur, meas = b_wx, a_wu, meas_w
                f_cur, s_cur = f_w, s_w
                history.append(dict(step=1, error=err_w, height_cm=meas_w['height_cm'],
                                    bust_cm=meas_w['bust_cm'], waist_cm=meas_w['waist_cm'], hip_cm=meas_w['hip_cm']))
            else:
                f_cur, s_cur = f_0, s_0
        except ValueError:
            b_warm = None

    start_step = 1 if (b_warm is not None and len(history) >= 1) else 0
    if start_step == 1 and prof is not None:
        b_cur, a_cur = refine_step(best_b, best_a, f_cur, f_goal, w_f, prof, locks,
                                   s_cur, s_goal, w_s, use_abmx=use_abmx,
                                   b_anchor=b_init_use, clothed_loose=clothed_loose)
        b_cur, meas = solve_height_fn(target_cm, b_cur, a_cur)

    for step in range(start_step, iterations + 1):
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
            history.append(dict(step=step + (1 if b_warm is not None else 0), error=err, height_cm=meas['height_cm'],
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
                history.append(dict(step=step + (1 if b_warm is not None else 0), error=err_d, height_cm=meas_damp['height_cm'],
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
    use_abmx=False,
):
    """Dual-system proportion calibration: 3D/bare skeletal ratios first, clothed+haired check second (non-destructive)."""
    from . import body_maker

    _, _, mt, _ = analyze_front(target_body_rgb)
    t_prop = mt.get('proportions', {})
    t_skel = mt.get('skeletal_proportions') or t_prop
    t_loose = bool(mt.get('clothed_loose', False))
    t_head_h = float(t_skel.get('true_head_height_ratio', 0.135))
    t_f2sh = float(t_skel.get('face_to_sh_bone', 0.62))
    t_sh_r = float(t_skel.get('sh_bone_ratio', 0.195))
    t_vhs = float(t_prop.get('visual_head_to_shoulder', 0.58))
    t_neck = float(t_skel.get('neck_to_head_ratio', 0.34))
    t_ul = float(t_skel.get('upper_lower_ratio', 0.0))
    t_tc = float(t_skel.get('thigh_to_calf_ratio', 0.0))
    t_arm_h = float(t_skel.get('arm_to_height_ratio', 0.0))
    t_h3d = float(np.clip(0.132 - 0.0005 * (float(target_cm) - 160.0), 0.122, 0.136))

    # Clamp & enforce neck-shoulder-limb anatomical harmony without touching face/hair
    b_work = clamp_body_sliders(b_in, has_side=False, b_anchor=b_in, clothed_loose=t_loose)
    b_work[[7, 8, 32]] = np.asarray(b_in, dtype=np.float32)[[7, 8, 32]]
    b_work[10] = float(np.clip(b_work[10], 0.34, 0.54))
    b_work[12] = float(np.clip(b_work[12], 0.42, 0.66))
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

    cur_abmx = np.asarray(abmx_in, dtype=np.float32).copy()
    cur_ext = {}
    body_maker.reset_body_ext_abmx()

    def _eval_bare(b_cand, a_cand, ext_cand, tag):
        if use_abmx:
            body_maker.apply_body_ext_abmx(ext_cand)
        b_ex, meas = solve_height_fn(target_cm, b_cand, a_cand)
        pf = render_bare_fn(f'pcal_b_{tag}', b_ex, a_cand)
        _, _, mc, _ = analyze_front(image(pf))
        sp = mc.get('skeletal_proportions') or mc.get('proportions', {})
        e_h = abs(float(sp.get('true_head_height_ratio', t_head_h)) - t_head_h) / 0.015
        e_f2sh = abs(float(sp.get('face_to_sh_bone', t_f2sh)) - t_f2sh) / 0.055
        e_sh = abs(float(sp.get('sh_bone_ratio', t_sh_r)) - t_sh_r) / 0.020
        e_neck = abs(float(sp.get('neck_to_head_ratio', t_neck)) - t_neck) / 0.12
        h3d = float(meas.get('head_h_ratio', -1.0))
        e_3d = abs(h3d - t_h3d) / 0.014 if h3d > 0 else 0.0
        err = 0.34 * e_h + 0.30 * e_f2sh + 0.16 * e_sh + 0.10 * e_neck + 0.10 * e_3d
        if t_ul > 0.1 and float(meas.get('upper_lower_3d', -1.0)) > 0:
            err += 0.10 * abs(float(sp.get('upper_lower_ratio', t_ul)) - t_ul) / 0.045
        return float(err), b_ex, a_cand.copy(), dict(ext_cand or {}), meas, sp

    best_err, best_b, best_a, best_ext, best_meas, best_sp = _eval_bare(b_work, cur_abmx, cur_ext, 'init')
    init_err, init_sp = best_err, dict(best_sp)

    # Stage 1: Clothing/hair-invariant skeletal loop
    for it in range(4):
        dh = t_head_h - float(best_sp.get('true_head_height_ratio', t_head_h))
        df = t_f2sh - float(best_sp.get('face_to_sh_bone', t_f2sh))
        dsh = t_sh_r - float(best_sp.get('sh_bone_ratio', t_sh_r))
        if abs(dh) < 0.004 and abs(df) < 0.025 and abs(dsh) < 0.010:
            break
        cand = best_b.copy()
        cand[9] = float(np.clip(best_b[9] + np.clip(dh * 4.5 + df * 0.35, -0.12, 0.12), 0.38, 0.84))
        sh_delta = float(np.clip(dsh * 2.2 - df * 0.18, -0.06, 0.06))
        cand[12] = float(np.clip(best_b[12] + sh_delta, 0.42, 0.66))
        cand[29] = float(np.clip(best_b[29] + 0.70 * sh_delta, 0.38, 0.58))
        if abs(cand[12] - cand[29]) > 0.12:
            cand[29] = float(np.clip(cand[12] - np.sign(cand[12] - cand[29]) * 0.12, 0.38, 0.58))
        cand[10] = float(np.clip(0.75 * best_b[10] + 0.25 * (cand[12] - 0.05), 0.34, 0.54))
        err_c, b_c, a_c, e_c, m_c, sp_c = _eval_bare(cand, best_a, best_ext, f'it{it}')
        if err_c < best_err - 0.015:
            best_err, best_b, best_a, best_ext, best_meas, best_sp = err_c, b_c, a_c, e_c, m_c, sp_c
        else:
            break

    # Optional Stage 1b: Safe skeletal ABMX polish (leg/spine/arm/shoulder + cf_J_Neck / cf_J_Hand)
    if use_abmx:
        cand_a = best_a.copy()
        cand_ext = dict(best_ext)
        if t_ul > 0.1 and float(best_sp.get('upper_lower_ratio', 0.0)) > 0.1:
            dul = t_ul - float(best_sp['upper_lower_ratio'])
            cand_a[2] = float(np.clip(cand_a[2] + np.clip(dul * 0.35, -0.05, 0.05), 0.92, 1.07))
            cand_a[0] = float(np.clip(cand_a[0] - np.clip(dul * 0.30, -0.05, 0.05), 0.92, 1.08))
            cand_a[1] = float(np.clip(cand_a[1] - np.clip(dul * 0.25, -0.05, 0.05), 0.92, 1.08))
        if t_tc > 0.5 and float(best_sp.get('thigh_to_calf_ratio', 0.0)) > 0.5:
            dtc = t_tc - float(best_sp['thigh_to_calf_ratio'])
            cand_a[0] = float(np.clip(cand_a[0] + np.clip(dtc * 0.12, -0.04, 0.04), 0.92, 1.08))
            cand_a[1] = float(np.clip(cand_a[1] - np.clip(dtc * 0.12, -0.04, 0.04), 0.92, 1.08))
        if t_arm_h > 0.1 and float(best_sp.get('arm_to_height_ratio', 0.0)) > 0.1:
            darm = t_arm_h - float(best_sp['arm_to_height_ratio'])
            cand_a[3] = float(np.clip(cand_a[3] + np.clip(darm * 0.45, -0.05, 0.05), 0.93, 1.06))
        dsh_a = t_sh_r - float(best_sp.get('sh_bone_ratio', t_sh_r))
        cand_a[4] = float(np.clip(cand_a[4] + np.clip(dsh_a * 0.60, -0.05, 0.05), 0.93, 1.07))

        # Subtle neck length from neck_to_head_ratio & slight realistic hand slimming
        dneck = t_neck - float(best_sp.get('neck_to_head_ratio', t_neck))
        nlen = float(np.clip(1.0 + np.clip(dneck * 0.25, -0.06, 0.05), 0.92, 1.06))
        cand_ext = {'neck_len': round(nlen, 4), 'hand_scale': 0.95}
        err_a, b_a, a_res, e_res, m_a, sp_a = _eval_bare(best_b, cand_a, cand_ext, 'abmx')
        if err_a <= best_err + 0.015:
            best_err, best_b, best_a, best_ext, best_meas, best_sp = err_a, b_a, a_res, e_res, m_a, sp_a
        else:
            body_maker.apply_body_ext_abmx(best_ext)

    # Stage 2: Clothed + haired visual check (NON-DESTRUCTIVE — never modifies shoulder/arm sliders!)
    cl_path = render_clothed_fn('pcal_clothed', best_b, best_a) if render_clothed_fn else None
    cl_cp = {}
    cl_rep = {}
    if cl_path is not None:
        try:
            _, _, m_cl, _ = analyze_front(image(cl_path))
            cl_cp = m_cl.get('proportions', {})
            cl_rep = m_cl.get('clothed_proportions', {})
            sh_ov = float(cl_rep.get('sh_overhang', 1.5))
            if (not t_loose) and sh_ov < 1.22:
                dv_cl = t_vhs - float(cl_rep.get('visual_head_to_shoulder', t_vhs))
                if abs(dv_cl) > 0.08:
                    cand_h = best_b.copy()
                    cand_h[9] = float(np.clip(best_b[9] + np.clip(dv_cl * 0.18, -0.03, 0.03), 0.38, 0.84))
                    err_h, b_h, a_h, e_h, m_h, sp_h = _eval_bare(cand_h, best_a, best_ext, 'cl_head')
                    if err_h <= best_err + 0.10:
                        pf_cl2 = render_clothed_fn('pcal_clothed2', b_h, a_h)
                        _, _, m_cl2, _ = analyze_front(image(pf_cl2))
                        cl_rep2 = m_cl2.get('clothed_proportions', {})
                        if abs(t_vhs - float(cl_rep2.get('visual_head_to_shoulder', t_vhs))) < abs(dv_cl) - 0.015:
                            best_err, best_b, best_a, best_ext, best_meas, best_sp = err_h, b_h, a_h, e_h, m_h, sp_h
                            cl_cp = m_cl2.get('proportions', {})
                            cl_rep = cl_rep2
        except ValueError:
            cl_cp = {}

    if use_abmx:
        body_maker.reset_body_ext_abmx()

    diag = dict(
        init_err=round(float(init_err), 4),
        best_err=round(float(best_err), 4),
        target_proportions=t_prop,
        target_skeletal=t_skel,
        init_proportions=init_sp,
        final_proportions=best_sp,
        skeletal_report=dict(bare_2d=best_sp, bodymeasure_3d=best_meas),
        clothed_report=dict(
            proportions=cl_rep,
            sleeve_warning=bool(float(cl_rep.get('sh_overhang', 1.0)) >= 1.22 or t_loose),
        ),
        clothed_proportions=cl_cp,
        abmx=best_a.tolist(),
        ext_abmx=best_ext,
        head_size_slider=round(float(best_b[9]), 4),
    )
    return best_b, best_meas, diag
