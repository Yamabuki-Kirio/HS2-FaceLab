"""V3 Stage C1: Photo-Driven Eyebrow Curve Extraction & EyebrowUnder Channel Synthesis."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from . import identity, appearance, face_overlay
from .vision import image, detectors

# Calibrated from workspace/v3_tpl_eyebrow.png (1024x1024): head on left (x=84), tail on right (x=766)
_BROW_X0, _BROW_X1 = 84, 766
_BROW_Y0, _BROW_Y1 = 514, 657

# Ordered left-to-right / right-to-left inner->outer MediaPipe brow landmark pairs (upper, lower)
_L_UPPER = [107, 66, 105, 63, 70]   # inner -> outer (viewer left eye, x decreases)
_L_LOWER = [55, 65, 52, 53, 46]
_R_UPPER = [336, 296, 334, 293, 300]  # inner -> outer (viewer right eye, x increases)
_R_LOWER = [285, 295, 282, 283, 276]


def extract_brow_profile(target_rgb):
    """Extract 9-knot arch curve, asymmetric thickness, spatial density, LAB curve & de-banged RGB from target portrait brows."""
    from .hair_head import align_to_hs2_frame
    warped, pts_w, valid_mask = align_to_hs2_frame(target_rgb, size=512)
    h, w = warped.shape[:2]
    lab = cv2.cvtColor(warped, cv2.COLOR_RGB2LAB).astype(np.float32)

    t5 = np.linspace(0.0, 1.0, 5)
    t9 = np.linspace(0.0, 1.0, 9)

    # Sample local forehead/upper-eyelid reference skin L* around each brow
    sides = []
    for upper_idx, lower_idx, _ in ((_L_UPPER, _L_LOWER, -1.0), (_R_UPPER, _R_LOWER, 1.0)):
        u5 = pts_w[upper_idx]
        l5 = pts_w[lower_idx]
        u9 = np.column_stack([np.interp(t9, t5, u5[:, 0]), np.interp(t9, t5, u5[:, 1])]).astype(np.float32)
        l9 = np.column_stack([np.interp(t9, t5, l5[:, 0]), np.interp(t9, t5, l5[:, 1])]).astype(np.float32)
        mid9 = 0.5 * (u9 + l9)

        # Clean reference skin just below the brow arch (less bang interference than upper forehead)
        skin_refs = []
        for k_i in range(2, 7):
            sx, sy = int(round(l9[k_i, 0])), int(round(min(h - 4, l9[k_i, 1] + 9.0)))
            if 4 <= sx < w - 4 and 4 <= sy < h - 4:
                skin_refs.append(lab[sy - 3:sy + 4, sx - 3:sx + 4, 0].reshape(-1))
        ref_skin_l = float(np.percentile(np.concatenate(skin_refs), 65)) if skin_refs else 175.0

        occ_hits = 0
        occ_tot = 0
        px_samples = []
        knot_labs = []
        knot_dens = []
        for k_i, p in enumerate(mid9):
            px0, py0 = int(round(p[0])), int(round(p[1]))
            if 6 <= px0 < w - 6 and 16 <= py0 < h - 6:
                half_h = max(4, int(round(0.75 * abs(l9[k_i, 1] - u9[k_i, 1]))))
                patch = warped[max(0, py0 - half_h):min(h, py0 + half_h + 1), px0 - 5:px0 + 6]
                lab_patch = lab[max(0, py0 - half_h):min(h, py0 + half_h + 1), px0 - 5:px0 + 6]
                l_patch = lab_patch[..., 0]
                skin_above = lab[max(0, py0 - 16):max(1, py0 - 8), px0 - 4:px0 + 5, 0]
                if skin_above.size:
                    occ_hits += int((skin_above < 95.0).sum())
                    occ_tot += skin_above.size
                flat_rgb = patch.reshape(-1, 3)
                flat_lab = lab_patch.reshape(-1, 3)
                fl = l_patch.reshape(-1)
                sel = (fl <= np.percentile(fl, 50)) & (fl >= np.percentile(fl, 10))
                if np.any(sel):
                    px_samples.append(flat_rgb[sel])
                    knot_labs.append(np.median(flat_lab[sel], axis=0))
                    k_l = float(np.percentile(fl, 28))
                    knot_dens.append(float(np.clip((ref_skin_l - k_l) / max(ref_skin_l, 80.0), 0.08, 0.72)))
                else:
                    knot_labs.append(np.array([70.0, 129.0, 132.0], np.float32))
                    knot_dens.append(0.32)
            else:
                knot_labs.append(np.array([70.0, 129.0, 132.0], np.float32))
                knot_dens.append(0.32)

        bang_frac = occ_hits / max(occ_tot, 1)
        span_w = max(20.0, abs(float(mid9[-1, 0] - mid9[0, 0])))
        base_y = float(mid9[0, 1])
        dy_rel = [(float(p[1]) - base_y) / span_w for p in mid9]
        th_up = [max(0.03, float(mid9[k, 1] - u9[k, 1]) / span_w) for k in range(9)]
        th_lo = [max(0.03, float(l9[k, 1] - mid9[k, 1]) / span_w) for k in range(9)]
        th_tot = [th_up[k] + th_lo[k] for k in range(9)]

        peak_d = max(max(knot_dens), 0.18)
        d_norm = [float(np.clip(d / peak_d, 0.25, 1.0)) for d in knot_dens]

        brow_l = float(np.median(np.vstack(px_samples) @ np.array([0.299, 0.587, 0.114]))) if px_samples else 75.0
        col_med = np.median(np.vstack(px_samples), axis=0) if px_samples else np.array([72.0, 62.0, 56.0], np.float32)
        sides.append(dict(
            bang_frac=bang_frac, dy_rel=dy_rel, thick_rel=th_tot,
            thick_up=th_up, thick_lo=th_lo, density_curve=d_norm,
            color_lab=np.array(knot_labs, dtype=np.float32),
            brow_l=brow_l, col=col_med, span_w=span_w,
        ))

    # Prefer less bang-occluded side; blend gently if both clean
    s_l, s_r = sides
    if abs(s_l['bang_frac'] - s_r['bang_frac']) > 0.12:
        chosen = s_l if s_l['bang_frac'] < s_r['bang_frac'] else s_r
        w_l, w_r = (0.85, 0.15) if chosen is s_l else (0.15, 0.85)
    else:
        w_l, w_r = 0.5, 0.5

    dy_curve = (w_l * np.array(s_l['dy_rel']) + w_r * np.array(s_r['dy_rel'])).tolist()
    thick_curve = (w_l * np.array(s_l['thick_rel']) + w_r * np.array(s_r['thick_rel'])).tolist()
    thick_up_curve = (w_l * np.array(s_l['thick_up']) + w_r * np.array(s_r['thick_up'])).tolist()
    thick_lo_curve = (w_l * np.array(s_l['thick_lo']) + w_r * np.array(s_r['thick_lo'])).tolist()
    density_curve = (w_l * np.array(s_l['density_curve']) + w_r * np.array(s_r['density_curve'])).tolist()
    color_lab_curve = (w_l * s_l['color_lab'] + w_r * s_r['color_lab']).tolist()
    brow_rgb = (w_l * s_l['col'] + w_r * s_r['col']).astype(np.float32)
    brow_luma = float(w_l * s_l['brow_l'] + w_r * s_r['brow_l'])
    density = float(np.clip(1.15 - brow_luma / 145.0, 0.45, 0.92))

    # Peak position along [0..1] (lowest y = minimum dy_rel)
    peak_idx = int(np.argmin(dy_curve))
    return dict(
        dy_curve=[round(float(v), 4) for v in dy_curve],
        thick_curve=[round(float(v), 4) for v in thick_curve],
        thick_up_curve=[round(float(v), 4) for v in thick_up_curve],
        thick_lo_curve=[round(float(v), 4) for v in thick_lo_curve],
        density_curve=[round(float(v), 3) for v in density_curve],
        color_lab_curve=[[round(float(c), 2) for c in row] for row in color_lab_curve],
        peak_t=round(peak_idx / 8.0, 2),
        density=round(density, 3),
        brow_luma=round(brow_luma, 1),
        brow_rgb=[round(float(x), 1) for x in brow_rgb],
        brow_color_01=[round(float(np.clip(x / 255.0 * 1.15, 0.06, 0.65)), 4) for x in brow_rgb] + [1.0],
        bang_occlusion=[round(s_l['bang_frac'], 3), round(s_r['bang_frac'], 3)],
    )


def synthesize_eyebrow_under(brow_profile, out_png, tpl_path=None, size=1024, tex_size=None):
    """Synthesize crisp 1024px HS2 EyebrowUnder using 9-knot asymmetric contour & directional micro-hairs."""
    if tex_size is not None:
        size = int(tex_size)
    scale = size / 1024.0
    x0 = _BROW_X0 * scale
    x1 = _BROW_X1 * scale
    y_mid = 0.5 * (_BROW_Y0 + _BROW_Y1) * scale
    span = x1 - x0

    dy_vals = np.array(brow_profile['dy_curve'], dtype=np.float32)
    dy_vals_c = dy_vals - float(np.mean(dy_vals))
    t_knots = np.linspace(0.0, 1.0, len(dy_vals_c))
    th_vals = np.array(brow_profile['thick_curve'], dtype=np.float32)
    th_up_vals = np.array(brow_profile.get('thick_up_curve', th_vals * 0.5), dtype=np.float32)
    th_lo_vals = np.array(brow_profile.get('thick_lo_curve', th_vals * 0.5), dtype=np.float32)
    d_vals = np.array(brow_profile.get('density_curve', np.ones_like(dy_vals_c)), dtype=np.float32)

    y_curve = lambda t: y_mid + float(np.interp(t, t_knots, dy_vals_c)) * span * 0.42
    up_curve = lambda t: float(np.clip(np.interp(t, t_knots, th_up_vals) * span * 0.54, 7.0 * scale, 24.0 * scale))
    lo_curve = lambda t: float(np.clip(np.interp(t, t_knots, th_lo_vals) * span * 0.54, 7.0 * scale, 24.0 * scale))
    dens_curve = lambda t: float(np.interp(t, t_knots, d_vals))

    # Delicate skin-root undertone (keeps arch body anchored while skin shows naturally between hairs)
    base_layer = np.zeros((size, size), dtype=np.float32)
    ts = np.linspace(0.03, 0.96, 260)
    for t in ts:
        cx = int(round(x0 + t * span))
        uh, lh = up_curve(t), lo_curve(t)
        cy = int(round(y_curve(t) + 0.5 * (lh - uh)))
        rx = max(2, int(round(0.32 * (uh + lh))))
        ry = max(2, int(round(0.32 * (uh + lh))))
        taper = min(1.0, (t + 0.02) / 0.24) * min(1.0, (1.02 - t) / 0.20)
        val = float(0.22 * taper * brow_profile['density'] * (0.45 + 0.55 * dens_curve(t)))
        cv2.ellipse(base_layer, (cx, cy), (rx, ry), 0, 0, 360, val, -1)
    base_layer = cv2.GaussianBlur(base_layer, (0, 0), max(0.8, 2.0 * scale))

    # Multi-scale crisp directional hair strokes accumulated across 14 passes so overlaps build rich density
    stroke_layer = np.zeros((size, size), dtype=np.float32)
    rng = np.random.default_rng(107)
    for n_passes, n_per_pass, lw_px, amp_lo, amp_hi, sl_lo, sl_hi in (
        (10, 140, max(1, int(round(1.05 * scale))), 0.28, 0.52, 22.0, 52.0),
        (4, 130, max(1, int(round(0.75 * scale))), 0.16, 0.34, 14.0, 34.0),
    ):
        for _ in range(n_passes):
            pass_buf = np.zeros((size, size), dtype=np.float32)
            for _ in range(n_per_pass):
                t = float(rng.uniform(0.01, 0.985))
                bx = x0 + t * span
                by_c = y_curve(t)
                uh, lh = up_curve(t), lo_curve(t)
                u_rel = float(rng.triangular(-1.0, 0.0, 1.0))
                y_off = u_rel * (lh if u_rel >= 0.0 else uh) * 1.15
                dt = 0.035
                slope = (y_curve(min(1.0, t + dt)) - y_curve(max(0.0, t - dt))) / max(2.0 * dt * span, 1.0)
                base_ang = float(np.arctan(slope))
                fan = -1.02 * max(0.0, 0.24 - t) / 0.24 - 0.14 * min(1.0, t / 0.55)
                if y_off > 0.15 * lh:
                    fan -= 0.20 * (1.0 - 0.6 * t)
                elif y_off < -0.15 * uh:
                    fan += 0.18 * (1.0 - 0.5 * t)
                angle = base_ang + fan + float(rng.normal(0, 0.075))
                slen = float(rng.uniform(sl_lo, sl_hi)) * scale * (0.52 + 0.48 * (1.0 - 0.42 * t))
                mid_x = bx + np.cos(angle) * slen * 0.52
                mid_y = by_c + y_off + np.sin(angle) * slen * 0.52
                ex = bx + np.cos(angle + 0.10) * slen
                ey = by_c + y_off + np.sin(angle + 0.10) * slen
                taper = min(1.0, (t + 0.015) / 0.22) * min(1.0, (1.025 - t) / 0.16)
                dc = 0.45 + 0.55 * dens_curve(t)
                val = float(rng.uniform(amp_lo, amp_hi) * taper * dc * brow_profile['density'])
                p0 = (int(round(bx)), int(round(by_c + y_off)))
                p1 = (int(round(mid_x)), int(round(mid_y)))
                p2 = (int(round(ex)), int(round(ey)))
                cv2.line(pass_buf, p0, p1, val, lw_px, cv2.LINE_AA)
                cv2.line(pass_buf, p1, p2, val * 0.78, lw_px, cv2.LINE_AA)
            stroke_layer = np.clip(stroke_layer + pass_buf, 0.0, 1.0)

    stroke_layer = cv2.GaussianBlur(stroke_layer, (0, 0), max(0.3, 0.35 * scale))

    dens = np.clip(base_layer + 0.94 * stroke_layer, 0.0, 0.98)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., 0] = np.round(219.0 + dens * 36.0).astype(np.uint8)
    rgba[..., 1] = np.round(99.0 + dens * 156.0).astype(np.uint8)
    rgba[..., 2] = np.round(dens * 255.0).astype(np.uint8)
    rgba[..., 3] = 255
    Image.fromarray(rgba, 'RGBA').save(out_png)
    return out_png


def optimize_eyebrows_live(target_rgb, init_ap, z_init, abmx, sliders, render_fn, apply_abmx_fn, out_dir):
    """Search realistic vanilla brow IDs + EyebrowUnder with dark natural pigment & tune layout/tilt live."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prof = extract_brow_profile(target_rgb)
    brow_png = out_dir / 'v3_eyebrow_under.png'
    synthesize_eyebrow_under(prof, brow_png)

    emb_t = identity.dual_embedding(target_rgb)
    hair_keys = {'hairBackId', 'hairFrontId', 'hairSideId', 'hairColor', 'hairSmoothness', 'hairMetallic', 'hairSpecular',
                 'hairFrontPos', 'hairFrontRot', 'hairSidePos', 'hairSideRot'}
    def _nohair(ap):
        return {k: v for k, v in ap.items() if k not in hair_keys}

    at_512 = identity._align_512(target_rgb)

    def _poly_brow_contrast(rgb):
        res = detectors()[1].process(rgb).multi_face_landmarks or []
        if not res:
            return 0.25
        h_r, w_r = rgb.shape[:2]
        pts = np.array([(lm.x * w_r, lm.y * h_r) for lm in res[0].landmark], dtype=np.float32)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        ratios = []
        for u_idx, l_idx in ((_L_UPPER, _L_LOWER), (_R_UPPER, _R_LOWER)):
            poly = np.vstack([pts[u_idx], pts[l_idx][::-1]])
            bm = np.zeros((h_r, w_r), dtype=np.uint8)
            cv2.fillPoly(bm, [np.round(poly).astype(np.int32)], 1)
            sm = np.zeros((h_r, w_r), dtype=np.uint8)
            skin_poly = poly + np.array([0.0, 11.0], np.float32)
            cv2.fillPoly(sm, [np.round(skin_poly).astype(np.int32)], 1)
            sm = sm & (~bm)
            if np.any(bm) and np.any(sm):
                b_luma = float(np.percentile(gray[bm > 0], 30))
                s_luma = float(np.median(gray[sm > 0]))
                ratios.append(float(np.clip((s_luma - b_luma) / max(s_luma, 80.0), 0.0, 1.0)))
        return float(np.mean(ratios)) if ratios else 0.25

    t_brow_contrast = _poly_brow_contrast(target_rgb)

    def brow_patch_score(c_rgb):
        ac = identity._align_512(c_rgb)
        if at_512 is None or ac is None:
            return 0.0, 0.2
        gt = cv2.cvtColor(at_512[168:214, 144:368], cv2.COLOR_RGB2GRAY).astype(np.float32)
        gc = cv2.cvtColor(ac[168:214, 144:368], cv2.COLOR_RGB2GRAY).astype(np.float32)
        gt = (gt - gt.mean()) / max(float(gt.std()), 1.0)
        gc = (gc - gc.mean()) / max(float(gc.std()), 1.0)
        corr = float(np.clip(np.mean(gt * gc), -1.0, 1.0))
        c_pen = abs(_poly_brow_contrast(c_rgb) - t_brow_contrast)
        return corr, c_pen

    best_ap = dict(init_ap)
    best_z = np.array(z_init, dtype=np.float32)

    def eval_brow(tag, ap_val, z_val, use_ov=True):
        cand = dict(ap_val)
        cand['eyebrowLayout'] = [float(v) for v in z_val[:4]]
        cand['eyebrowTilt'] = float(z_val[4])
        face_overlay.set_overlay(brow_png if use_ov else None, mode='eyebrow')
        appearance.set_appear(_nohair(cand))
        apply_abmx_fn(abmx)
        p = render_fn(f'v3b_{tag}', sliders, 0.18)
        rr = image(p)
        ds = identity.dual_similarity(identity.dual_embedding(rr), emb_t) or dict(ensemble=0.0, arcface=0.0, sface=0.0)
        br, c_pen = brow_patch_score(rr)
        rg = identity.regional_scores(target_rgb, rr) or dict(eyes=0.0)
        eye_b = float(rg.get('eyes', 0.0))
        obj = 0.35 * float(ds['ensemble']) + 0.35 * br + 0.15 * eye_b - 0.15 * c_pen
        return obj, ds, br, cand

    init_obj, init_ds, init_br, _ = eval_brow('init_vanilla', best_ap, best_z, use_ov=False)
    best_obj, best_ds, best_br = init_obj, dict(init_ds), init_br
    best_ov = None
    changes = []

    base_col = np.array(prof['brow_color_01'][:3], dtype=np.float32)

    # 1. Search realistic vanilla brow IDs FIRST at dark natural pigment, then tune brow darkness
    dark_init = [round(float(np.clip(x * 0.26, 0.03, 0.14)), 4) for x in base_col] + [1.0]
    for bid in (9, 6, 11, 16, 0, 5, 8, 10, 15, 17):
        cand_ap = dict(best_ap, eyebrowId=int(bid), eyebrowColor=dark_init)
        o, ds, br, eff = eval_brow(f'vid_{bid}', cand_ap, best_z, use_ov=False)
        if o > best_obj + 0.0005 and ds['ensemble'] >= best_ds['ensemble'] - 0.012:
            best_obj, best_ds, best_br, best_ap, best_ov = o, ds, br, eff, None
            changes.append(f'eyebrowId={bid}')

    for g in (0.14, 0.26, 0.42):
        bcol = [round(float(np.clip(x * g, 0.03, 0.22)), 4) for x in base_col] + [1.0]
        cand_ap = dict(best_ap, eyebrowColor=bcol)
        o, ds, br, eff = eval_brow(f'vcol_{int(g*100)}', cand_ap, best_z, use_ov=False)
        if o > best_obj + 0.0005 and ds['ensemble'] >= best_ds['ensemble'] - 0.012:
            best_obj, best_ds, best_br, best_ap, best_ov = o, ds, br, eff, None
            changes.append(f'browCol_g{int(g*100)}')

    # 2. Try synthesized EyebrowUnder across dark-to-medium natural pigment scales
    for g in (0.18, 0.32, 0.50, 0.75):
        bcol = [round(float(np.clip(x * g, 0.035, 0.42)), 4) for x in base_col] + [1.0]
        cand_ap = dict(best_ap, eyebrowId=0, eyebrowColor=bcol)
        o, ds, br, eff = eval_brow(f'u_g{int(g*100)}', cand_ap, best_z, use_ov=True)
        if o > best_obj + 0.0005 and ds['ensemble'] >= best_ds['ensemble'] - 0.012:
            best_obj, best_ds, best_br, best_ap, best_ov = o, ds, br, eff, brow_png
            changes.append(f'eyebrowUnder_g{int(g*100)}')

    # 3. Fine-tune layout & tilt around z_best
    use_flag = best_ov is not None
    steps = [(1, 0.05), (1, -0.05), (3, 0.05), (3, -0.05), (2, 0.05), (2, -0.05), (4, 0.04), (4, -0.04)]
    for idx_z, delta in steps:
        nz = best_z.copy()
        nz[idx_z] = float(np.clip(nz[idx_z] + delta, 0.0, 1.15 if idx_z < 4 else 1.0))
        o, ds, br, eff = eval_brow(f'z{idx_z}', best_ap, nz, use_ov=use_flag)
        if o > best_obj + 0.0008 and ds['ensemble'] >= best_ds['ensemble'] - 0.004:
            best_obj, best_ds, best_br, best_z, best_ap = o, ds, br, nz, eff
            changes.append(f'z{idx_z}{"+" if delta > 0 else "-"}')

    return best_ap, best_z, best_ov, dict(
        profile=prof,
        init_obj=float(init_obj),
        best_obj=float(best_obj),
        init_ds=init_ds,
        best_ds=best_ds,
        init_brow_reg=float(init_br),
        best_brow_reg=float(best_br),
        changes=changes,
    )
