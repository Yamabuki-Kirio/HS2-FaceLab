"""Stage 1 dual closed-loop bone structure fitter (54 native sliders + 30 facial ABMX bones + brow pose)."""
import hashlib
import numpy as np
from tools.client import ROOT, WORK, request
from .vision import image, analyze
from .fde import FDE_BONES, predict, decode_full, native
from .face_metrics import DENSE_SCALE, dense_features, dense_loss

ABMX_SPECS = [
    ('cf_J_Mouthup', None, 1, 0.14, 0.72, 1.32),
    ('cf_J_MouthLow', None, 1, 0.14, 0.72, 1.32),
    ('cf_J_Mouthup', None, 5, 0.025, -0.04, 0.04),
    ('cf_J_MouthLow', None, 5, 0.025, -0.04, 0.04),
    ('cf_J_CheekLow_L', 'cf_J_CheekLow_R', 0, 0.14, 0.78, 1.24),
    ('cf_J_CheekUp_L', 'cf_J_CheekUp_R', 0, 0.12, 0.80, 1.20),
    ('cf_J_ChinTip_s', None, 0, 0.14, 0.76, 1.24),
    ('cf_J_ChinTip_s', None, 1, 0.14, 0.76, 1.24),
    ('cf_J_Nose_tip', None, 0, 0.14, 0.76, 1.24),
    ('cf_J_Nose_tip', None, 1, 0.14, 0.76, 1.24),
    ('cf_J_Eye02_s_L', 'cf_J_Eye02_s_R', 5, 0.025, -0.04, 0.04),
    ('cf_J_Eye04_s_L', 'cf_J_Eye04_s_R', 5, 0.025, -0.04, 0.04),
]


def read_face_abmx():
    fn = request('faceabmx')
    out = {}
    for line in (WORK / fn).read_text(encoding='utf8').splitlines():
        if ' ' in line:
            k, v = line.strip().split(' ', 1)
            out[k] = np.fromstring(v, dtype=np.float32, sep=',')
    return out


def apply_face_abmx(abmx):
    lines = [f"{k} {','.join(map(str, abmx[k].tolist()))}" for k in FDE_BONES]
    (WORK / 'faceabmx_req.txt').write_text('\n'.join(lines), encoding='utf8')
    request('faceabmx', 'faceabmx_req')


def load_head_profile(head_id, template_path=None):
    name = {1: 'head1.npz', 2: 'head2.npz'}.get(int(head_id))
    if not name:
        return None
    path = ROOT / 'models' / name
    if not path.exists():
        return None
    with np.load(path) as z:
        if str(z['version']) != '0.6.0' or z['J_native'].shape[0] != len(DENSE_SCALE):
            return None
        exact = True if template_path is None else (
            hashlib.sha256(template_path.read_bytes()).hexdigest() == str(z['sha'])
        )
        return dict(J_native=z['J_native'].copy(), J_abmx=z['J_abmx'].copy(), exact=exact, head_id=int(head_id))


def load_head2_profile(template_path=None):
    return load_head_profile(2, template_path=template_path)


def dual_loss(f_render, f_target, v_render, v_target):
    g = dense_loss(f_render, f_target)
    p = float(np.sqrt(np.mean((v_render[:54] - v_target[:54]) ** 2)) / 0.12)
    return 0.72 * g + 0.28 * p, g, p


def refine_bone_step(sliders, abmx, s0, ab0, f_render, f_target, v_render, v_target, prof, locks=()):
    """Tikhonov-regularized 40-dim dense Ridge step anchored to FDE init (s0, ab0)."""
    from .regions import GROUPS
    locked = {i for name in locks for i in GROUPS.get(name, ()) if i < 54}
    active_n = [i for i in range(54) if i not in locked]

    y = sliders.copy()
    ab = {k: v.copy() for k, v in abmx.items()}

    if prof is not None and active_n:
        Jn = prof['J_native'][:, active_n]
        Ja = prof['J_abmx'].copy()
        # Mask cross-region tracker drift in ABMX Jacobian (40-dim indices)
        for ci, (bone, _, _, _, _, _) in enumerate(ABMX_SPECS):
            keep = np.zeros(Ja.shape[0], dtype=bool)
            if 'Eye' in bone:
                keep[0:15] = True
                keep[38:40] = True
            elif 'Nose' in bone:
                keep[15:20] = True
                keep[32:34] = True
            elif 'Mouth' in bone:
                keep[19:26] = True
            elif 'Cheek' in bone or 'Chin' in bone:
                keep[26:32] = True
                keep[34:38] = True
            Ja[~keep, ci] = 0.0

        A_n = Jn / DENSE_SCALE[:, None]
        ab_scales = np.array([s[3] / 0.18 for s in ABMX_SPECS], dtype=np.float32)
        A_a = (Ja * ab_scales[None, :]) / DENSE_SCALE[:, None]
        A = np.hstack([A_n, A_a])
        r = np.clip((f_target - f_render) / DENSE_SCALE, -2.0, 2.0)

        kn = len(active_n)
        ka = len(ABMX_SPECS)
        lam_step = 0.85
        lam_prior_n = 0.45
        lam_prior_a = 1.4
        prior_w = np.r_[np.full(kn, lam_prior_n, dtype=np.float32), np.full(ka, lam_prior_a, dtype=np.float32)]
        H = A.T @ A + np.diag(lam_step + prior_w)

        delta_n = np.array([y[idx] - s0[idx] for idx in active_n], dtype=np.float32)
        delta_a = np.array([(ab[b][off] - ab0[b][off]) / max(ab_scales[ci], 1e-4)
                            for ci, (b, _, off, _, _, _) in enumerate(ABMX_SPECS)], dtype=np.float32)
        rhs = A.T @ r - prior_w * np.r_[delta_n, delta_a]
        d = np.linalg.solve(H, rhs)

        dn = np.clip(d[:kn], -0.12, 0.12)
        for pos, idx in enumerate(active_n):
            lo = max(0.04, float(s0[idx]) - 0.28)
            hi = min(0.96, float(s0[idx]) + 0.28)
            if idx == 17:
                hi = min(hi, max(0.68, float(s0[17])))
            y[idx] = float(np.clip(y[idx] + dn[pos], lo, hi))

        da = np.clip(d[kn:], -0.12, 0.12) * ab_scales
        for ci, (bone, twin, off, _, lo, hi) in enumerate(ABMX_SPECS):
            if '嘴唇' in locks and 'Mouth' in bone:
                continue
            if '脸型' in locks and ('Cheek' in bone or 'Face' in bone):
                continue
            if '下巴' in locks and 'Chin' in bone:
                continue
            if '鼻子' in locks and 'Nose' in bone:
                continue
            if '眼睛' in locks and 'Eye' in bone:
                continue
            b_lim = 0.14 if off < 4 else 0.025
            b_lo = max(lo, float(ab0[bone][off]) - b_lim)
            b_hi = min(hi, float(ab0[bone][off]) + b_lim)
            nv = float(np.clip(ab[bone][off] + da[ci], b_lo, b_hi))
            ab[bone][off] = nv
            if twin:
                ab[twin][off] = nv

    # Gentle FDE perceptual nudge bounded strictly inside the trust box around s0
    n_t = native(v_target, sliders)
    n_r = native(v_render, sliders)
    percep = np.clip(0.08 * (n_t[:54] - n_r[:54]), -0.03, 0.03)
    for idx in active_n:
        lo = max(0.04, float(s0[idx]) - 0.28)
        hi = min(0.96, float(s0[idx]) + 0.28)
        if idx == 17:
            hi = min(hi, max(0.68, float(s0[17])))
        y[idx] = float(np.clip(y[idx] + percep[idx], lo, hi))

    return y, ab


def fit_eyebrow_layout(target_rgb, render_brow_fn, z_init, steps=2):
    """Fit 5 eyebrow position/scale/tilt floats (z[:5]) against target brow landmarks."""
    f_target = dense_features(target_rgb)[10:15]
    b_scale = DENSE_SCALE[10:15]
    z = np.array(z_init, dtype=np.float32, copy=True)

    f0 = dense_features(image(render_brow_fn(z)))[10:15]
    best_err = float(np.sqrt(np.mean(((f0 - f_target) / b_scale) ** 2)))
    best_z = z.copy()

    # Probe finite-difference sensitivity of the 5 eyebrow controls once
    J = np.zeros((5, 5), dtype=np.float32)
    h = 0.08
    for j in range(5):
        zp = best_z.copy()
        zp[j] = float(np.clip(zp[j] + h, 0.15, 0.85))
        dx = zp[j] - best_z[j]
        if abs(dx) < 0.02:
            zp[j] = float(np.clip(best_z[j] - h, 0.15, 0.85))
            dx = zp[j] - best_z[j]
        fp = dense_features(image(render_brow_fn(zp)))[10:15]
        J[:, j] = (fp - f0) / dx

    A = J / b_scale[:, None]
    f_cur = f0
    for _ in range(steps):
        r = (f_target - f_cur) / b_scale
        dz = np.linalg.solve(A.T @ A + 0.8 * np.eye(5, dtype=np.float32), A.T @ r)
        cand = best_z.copy()
        cand[:5] = np.clip(cand[:5] + np.clip(dz, -0.14, 0.14), 0.15, 0.85)
        fc = dense_features(image(render_brow_fn(cand)))[10:15]
        err = float(np.sqrt(np.mean(((fc - f_target) / b_scale) ** 2)))
        if err < best_err - 1e-4:
            best_err = err
            best_z = cand
            f_cur = fc
        else:
            break
    render_brow_fn(best_z)
    return best_z, best_err


def fit_bone_structure(target_rgb, template_59, prof, render_fn, bone_strength=0.85, iterations=5):
    """Run Stage 1 FDE full init + prior-regularized closed-loop refinement."""
    crop_t, _, meta_t = analyze(target_rgb)
    if not meta_t['reliable']:
        raise ValueError('目标照片姿态偏移过大或清晰度不足，请使用正脸睁眼照片')
    f_target = dense_features(target_rgb)
    v_target = predict(crop_t)

    s0, ab0 = decode_full(v_target, template_59, bone_strength=bone_strength)
    best_s = s0.copy()
    best_ab = {k: v.copy() for k, v in ab0.items()}
    best_loss = float('inf')
    cur_s = best_s.copy()
    cur_ab = {k: v.copy() for k, v in best_ab.items()}
    history = []

    for step in range(iterations + 1):
        img_path = render_fn(step, cur_s, cur_ab)
        r_rgb = image(img_path)
        try:
            crop_r, _, meta_r = analyze(r_rgb)
            f_render = dense_features(r_rgb)
        except ValueError:
            break
        v_render = predict(crop_r)
        loss, g_err, p_err = dual_loss(f_render, f_target, v_render, v_target)
        history.append(dict(step=step, total=loss, geom=g_err, fde=p_err,
                            values=cur_s.tolist(), abmx={k: v.tolist() for k, v in cur_ab.items()}))
        improved = loss < best_loss - 0.003
        if loss < best_loss - 1e-4:
            best_loss = loss
            best_s = cur_s.copy()
            best_ab = {k: v.copy() for k, v in cur_ab.items()}
        if step > 0 and not improved:
            break
        if step == iterations:
            break
        cur_s, cur_ab = refine_bone_step(cur_s, cur_ab, s0, ab0, f_render, f_target, v_render, v_target, prof)

    return best_s, best_ab, dict(
        s0=s0.tolist(),
        target_dense=f_target.tolist(),
        target_fde=v_target.tolist(),
        detection=meta_t,
        crop=crop_t,
        history=history,
        best_loss=best_loss,
    )


_DEEP_SLIDER_ORDER = [
    # Eyes (13)
    22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 19, 20, 21,
    # Nose (11)
    35, 39, 46, 44, 45, 32, 33, 36, 37, 38, 40,
    # Mouth (7)
    48, 49, 51, 52, 53, 47, 50,
    # Contour / Cheeks / Jaw / Chin (12)
    0, 4, 5, 6, 7, 9, 10, 11, 13, 14, 15, 18,
]

_DEEP_ABMX_AXES = [
    ('cf_J_Mouthup', None, 1, 0.10, 0.72, 1.32),
    ('cf_J_MouthLow', None, 1, 0.10, 0.72, 1.32),
    ('cf_J_Nose_tip', None, 0, 0.09, 0.76, 1.24),
    ('cf_J_Nose_tip', None, 1, 0.09, 0.76, 1.24),
    ('cf_J_CheekLow_L', 'cf_J_CheekLow_R', 0, 0.09, 0.78, 1.24),
    ('cf_J_ChinTip_s', None, 0, 0.09, 0.76, 1.24),
    ('cf_J_ChinTip_s', None, 1, 0.09, 0.76, 1.24),
    ('cf_J_Eye02_s_L', 'cf_J_Eye02_s_R', 5, 0.018, -0.04, 0.04),
]

_IDENTITY_BLOCKS = [
    ('眼裂睁开度', [22, 25], (), 0.10),
    ('眼角倾角', [23, 24, 29, 30], (), 0.09),
    ('眼窝深浅距', [19, 20, 21], (), 0.08),
    ('山根鼻梁立体', [32, 33, 34, 38, 39], (), 0.10),
    ('鼻头鼻翼形态', [40, 42, 44, 46], [('cf_J_Nose_tip', None, 0, 0.07), ('cf_J_Nose_tip', None, 1, 0.07)], 0.10),
    ('嘴宽紧凑度', [48, 50], (), 0.10),
    ('上下唇厚平衡', [49, 51, 52], [('cf_J_Mouthup', None, 1, 0.08)], 0.10),
    ('苹果肌面颊', [14, 15, 16, 18], [('cf_J_CheekLow_L', 'cf_J_CheekLow_R', 0, 0.07)], 0.09),
    ('下颌线条', [0, 4, 5, 6], (), 0.09),
    ('下巴立体弧度', [7, 8, 9, 10, 11, 12], [('cf_J_ChinTip_s', None, 1, 0.07)], 0.09),
]


def optimize_identity_deep(target_rgb, init_sliders, init_abmx, s0, render_fn, max_evals=130, brow_fn=None, z_init=None):
    """Individual-slider + ABMX + optional brow-layout Dual-Identity (SFace + ArcFace_R50) optimizer."""
    from . import identity
    emb_t = identity.dual_embedding(target_rgb)
    best_z = np.array(z_init, dtype=np.float32, copy=True) if z_init is not None else None
    if emb_t is None:
        return init_sliders.copy(), {k: v.copy() for k, v in init_abmx.items()}, best_z, {}

    f_t = dense_features(target_rgb)

    def _eval_rgb(r_rgb, s):
        emb_r = identity.dual_embedding(r_rgb)
        sim_d = identity.dual_similarity(emb_r, emb_t)
        if sim_d is None:
            return -10.0, dict(sface=0.0, arcface=0.0, ensemble=0.0), 9.9, 0.0
        reg = identity.regional_scores(target_rgb, r_rgb)
        reg_mean = (reg['eyes'] + reg['nose'] + reg['mouth']) / 3.0 if reg else 0.0
        try:
            fr = dense_features(r_rgb)
            g = dense_loss(fr, f_t)
            lip_diff = abs(float(fr[23] - f_t[23])) / 0.14
        except ValueError:
            g, lip_diff = 2.0, 1.0
        prior_rms = float(np.sqrt(np.mean((s[:54] - s0[:54]) ** 2)))
        obj = (
            float(sim_d['ensemble'])
            + 0.08 * reg_mean
            - 0.10 * g
            - 0.04 * lip_diff
            - 0.04 * max(0.0, prior_rms - 0.14)
        )
        return obj, sim_d, g, reg_mean

    def evaluate(idx, s, ab):
        p = render_fn(idx, s, ab)
        return _eval_rgb(image(p), s)

    best_s = init_sliders.copy()
    best_ab = {k: v.copy() for k, v in init_abmx.items()}
    evals = 0
    best_obj, init_sim, init_geom, init_reg = evaluate(evals, best_s, best_ab)
    best_sim = dict(init_sim)
    best_geom = init_geom
    best_reg = init_reg
    evals += 1

    # Priority subset when running a quick budget (e.g. Round 1 UI)
    slider_pool = _DEEP_SLIDER_ORDER if max_evals >= 60 else [
        22, 23, 24, 25, 29, 30, 35, 39, 44, 46, 48, 49, 51, 52, 0, 5, 7, 14, 15,
    ]
    abmx_pool = _DEEP_ABMX_AXES if max_evals >= 50 else _DEEP_ABMX_AXES[:5]

    win_sliders = []
    win_abmx = []

    def try_slider(idx, delta):
        nonlocal evals
        lo = max(0.04, float(s0[idx]) - 0.32)
        hi = min(0.96, float(s0[idx]) + 0.32)
        nv = float(np.clip(best_s[idx] + delta, lo, hi))
        if abs(nv - float(best_s[idx])) < 1e-4:
            return None
        cand_s = best_s.copy()
        cand_s[idx] = nv
        obj, sim_d, geom, reg_m = evaluate(evals, cand_s, best_ab)
        evals += 1
        return obj, sim_d, geom, reg_m, cand_s

    def try_abmx(spec, delta):
        nonlocal evals
        bone, twin, off, _, lo, hi = spec
        nv = float(np.clip(best_ab[bone][off] + delta, lo, hi))
        if abs(nv - float(best_ab[bone][off])) < 1e-5:
            return None
        cand_ab = {k: v.copy() for k, v in best_ab.items()}
        cand_ab[bone][off] = nv
        if twin:
            cand_ab[twin][off] = nv
        obj, sim_d, geom, reg_m = evaluate(evals, best_s, cand_ab)
        evals += 1
        return obj, sim_d, geom, reg_m, cand_ab

    # Pass 1: Coarse individual slider sweep (step = 0.10)
    step_s = 0.10
    for idx in slider_pool:
        if evals >= max_evals:
            break
        res_p = try_slider(idx, +step_s)
        if res_p is not None and res_p[0] > best_obj + 0.0012:
            best_obj, best_sim, best_geom, best_reg, best_s = res_p
            win_sliders.append((idx, +1.0))
            continue
        if evals >= max_evals:
            break
        res_m = try_slider(idx, -step_s)
        if res_m is not None and res_m[0] > best_obj + 0.0012:
            best_obj, best_sim, best_geom, best_reg, best_s = res_m
            win_sliders.append((idx, -1.0))

    # Pass 1b: Coarse individual ABMX bone axes sweep
    for spec in abmx_pool:
        if evals >= max_evals:
            break
        step_a = spec[3]
        res_p = try_abmx(spec, +step_a)
        if res_p is not None and res_p[0] > best_obj + 0.0012:
            best_obj, best_sim, best_geom, best_reg, best_ab = res_p
            win_abmx.append((spec, +1.0))
            continue
        if evals >= max_evals:
            break
        res_m = try_abmx(spec, -step_a)
        if res_m is not None and res_m[0] > best_obj + 0.0012:
            best_obj, best_sim, best_geom, best_reg, best_ab = res_m
            win_abmx.append((spec, -1.0))

    # Pass 2: Fine bracket refinement on winning coordinates (+0.5x, else -0.45x to catch overshoot)
    for idx, sgn in win_sliders:
        if evals >= max_evals:
            break
        res_f = try_slider(idx, sgn * 0.5 * step_s)
        if res_f is not None and res_f[0] > best_obj + 0.0008:
            best_obj, best_sim, best_geom, best_reg, best_s = res_f
            continue
        if evals >= max_evals:
            break
        res_b = try_slider(idx, -sgn * 0.45 * step_s)
        if res_b is not None and res_b[0] > best_obj + 0.0008:
            best_obj, best_sim, best_geom, best_reg, best_s = res_b

    for spec, sgn in win_abmx:
        if evals >= max_evals:
            break
        step_a = spec[3]
        res_f = try_abmx(spec, sgn * 0.5 * step_a)
        if res_f is not None and res_f[0] > best_obj + 0.0008:
            best_obj, best_sim, best_geom, best_reg, best_ab = res_f
            continue
        if evals >= max_evals:
            break
        res_b = try_abmx(spec, -sgn * 0.45 * step_a)
        if res_b is not None and res_b[0] > best_obj + 0.0008:
            best_obj, best_sim, best_geom, best_reg, best_ab = res_b

    # Pass 3: Optional eyebrow layout z[:5] Dual-Identity polish
    win_brows = []
    if brow_fn is not None and best_z is not None:
        for j in range(5):
            if evals >= max_evals:
                break
            improved_j = False
            for dlt in (+0.05, -0.05):
                if evals >= max_evals:
                    break
                cand_z = best_z.copy()
                nv = float(np.clip(cand_z[j] + dlt, 0.15, 0.85))
                if abs(nv - float(best_z[j])) < 1e-4:
                    continue
                cand_z[j] = nv
                p = brow_fn(cand_z, best_s, best_ab)
                evals += 1
                obj, sim_d, geom, reg_m = _eval_rgb(image(p), best_s)
                if obj > best_obj + 0.0010:
                    best_obj, best_sim, best_geom, best_reg, best_z = obj, sim_d, geom, reg_m, cand_z
                    win_brows.append(f'brow[{j}]')
                    improved_j = True
                    break
            if not improved_j:
                brow_fn(best_z, best_s, best_ab)

    # Ensure live engine holds exact best state
    render_fn(evals, best_s, best_ab)

    improvements = (
        [f's{idx}' for idx, _ in win_sliders]
        + [f'{sp[0]}[{sp[2]}]' for sp, _ in win_abmx]
        + win_brows
    )
    return best_s, best_ab, best_z, dict(
        before_sim=float(init_sim['ensemble']),
        after_sim=float(best_sim['ensemble']),
        before_sface=float(init_sim['sface']),
        after_sface=float(best_sim['sface']),
        before_arcface=float(init_sim['arcface']),
        after_arcface=float(best_sim['arcface']),
        before_geom=float(init_geom),
        after_geom=float(best_geom),
        before_reg=float(init_reg),
        after_reg=float(best_reg),
        evals=evals,
        improvements=improvements,
    )


def optimize_identity_3d(target_rgb, init_sliders, init_abmx, s0, render_fn, max_evals=24):
    """Perceptual Dual-Identity + geometry coordinate search over 3D sliders & ABMX bones."""
    best_s, best_ab, _, info = optimize_identity_deep(
        target_rgb, init_sliders, init_abmx, s0, render_fn, max_evals=max_evals
    )
    return best_s, best_ab, info
