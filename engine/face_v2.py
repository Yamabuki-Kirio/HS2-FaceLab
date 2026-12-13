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


_IDENTITY_BLOCKS = [
    ('眼裂睁开度', [22, 25], (), 0.10),
    ('眼角倾角', [23, 24, 29, 30], (), 0.09),
    ('眼窝深浅距', [19, 20, 21], (), 0.08),
    ('山根鼻梁立体', [32, 33, 34, 38, 39], (), 0.10),
    ('鼻头鼻翼形态', [40, 42, 44, 46], [('cf_J_Nose_tip', None, 0, 0.07), ('cf_J_Nose_tip', None, 1, 0.07)], 0.10),
    ('嘴宽紧凑度', [48, 50], (), 0.10),
    ('上下唇厚平衡', [49, 51, 52], [('cf_J_Mouthup', None, 1, 0.08)], 0.10),
    ('苹果肌面颊', [14, 15, 16, 17, 18], [('cf_J_CheekLow_L', 'cf_J_CheekLow_R', 0, 0.07)], 0.09),
    ('下颌线条', [0, 4, 5, 6], (), 0.09),
    ('下巴立体弧度', [7, 8, 9, 10, 11, 12], [('cf_J_ChinTip_s', None, 1, 0.07)], 0.09),
]


def optimize_identity_3d(target_rgb, init_sliders, init_abmx, s0, render_fn, max_evals=24):
    """Perceptual SFace + geometry coordinate search over 3D depth/contour blocks invisible to 2D points."""
    from . import identity
    emb_t = identity.embedding(target_rgb)
    if emb_t is None:
        return init_sliders.copy(), {k: v.copy() for k, v in init_abmx.items()}, {}

    f_t = dense_features(target_rgb)

    def evaluate(idx, s, ab):
        p = render_fn(idx, s, ab)
        r_rgb = image(p)
        emb_r = identity.embedding(r_rgb)
        if emb_r is None:
            return -10.0, 0.0, 9.9
        sim = float(identity.cosine(emb_r, emb_t))
        try:
            fr = dense_features(r_rgb)
            g = dense_loss(fr, f_t)
            lip_diff = abs(float(fr[23] - f_t[23])) / 0.14
        except ValueError:
            g, lip_diff = 2.0, 1.0
        obj = sim - 0.12 * g - 0.06 * lip_diff
        return obj, sim, g

    best_s = init_sliders.copy()
    best_ab = {k: v.copy() for k, v in init_abmx.items()}
    evals = 0
    best_obj, init_sim, init_geom = evaluate(evals, best_s, best_ab)
    best_sim = init_sim
    best_geom = init_geom
    evals += 1
    winning = []

    def try_step(s_base, ab_base, name, n_idxs, ab_specs, scale):
        nonlocal evals
        cand_s = s_base.copy()
        cand_ab = {k: v.copy() for k, v in ab_base.items()}
        for idx in n_idxs:
            lo = max(0.04, float(s0[idx]) - 0.30)
            hi = min(0.96, float(s0[idx]) + 0.30)
            cand_s[idx] = float(np.clip(cand_s[idx] + scale, lo, hi))
        for bone, twin, off, stp in ab_specs:
            b_lo, b_hi = (0.72, 1.32) if off < 4 else (-0.05, 0.05)
            nv = float(np.clip(cand_ab[bone][off] + (scale / 0.10) * stp, b_lo, b_hi))
            cand_ab[bone][off] = nv
            if twin:
                cand_ab[twin][off] = nv
        obj, sim, geom = evaluate(evals, cand_s, cand_ab)
        evals += 1
        return obj, sim, geom, cand_s, cand_ab

    # Pass 1: coarse 3D coordinate directions
    for name, n_idxs, ab_specs, step in _IDENTITY_BLOCKS:
        if evals >= max_evals:
            break
        o_p, s_p, g_p, cs_p, ca_p = try_step(best_s, best_ab, name, n_idxs, ab_specs, +step)
        if o_p > best_obj + 0.0015:
            best_obj, best_sim, best_geom, best_s, best_ab = o_p, s_p, g_p, cs_p, ca_p
            winning.append((name, +step, o_p, s_p))
            continue
        if evals >= max_evals:
            break
        o_m, s_m, g_m, cs_m, ca_m = try_step(best_s, best_ab, name, n_idxs, ab_specs, -step)
        if o_m > best_obj + 0.0015:
            best_obj, best_sim, best_geom, best_s, best_ab = o_m, s_m, g_m, cs_m, ca_m
            winning.append((name, -step, o_m, s_m))

    # Pass 2: 0.5x fine pass on winning directions if budget remains
    win_names = {w[0]: (w[1] > 0) for w in winning}
    for name, n_idxs, ab_specs, step in _IDENTITY_BLOCKS:
        if evals >= max_evals or name not in win_names:
            continue
        sgn = +1.0 if win_names[name] else -1.0
        o_f, s_f, g_f, cs_f, ca_f = try_step(best_s, best_ab, name, n_idxs, ab_specs, sgn * 0.5 * step)
        if o_f > best_obj + 0.001:
            best_obj, best_sim, best_geom, best_s, best_ab = o_f, s_f, g_f, cs_f, ca_f

    return best_s, best_ab, dict(
        before_sim=init_sim,
        after_sim=best_sim,
        before_geom=init_geom,
        after_geom=best_geom,
        evals=evals,
        improvements=[w[0] for w in winning],
    )
