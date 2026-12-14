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
    """Extract arch curve, thickness, density, peak, & de-banged RGB from target portrait brows."""
    from .hair_head import align_to_hs2_frame
    warped, pts_w, valid_mask = align_to_hs2_frame(target_rgb, size=512)
    h, w = warped.shape[:2]
    lab = cv2.cvtColor(warped, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Sample local forehead/upper-eyelid reference skin L* around each brow
    sides = []
    for upper_idx, lower_idx, sign_dir in ((_L_UPPER, _L_LOWER, -1.0), (_R_UPPER, _R_LOWER, 1.0)):
        u_pts = pts_w[upper_idx]
        l_pts = pts_w[lower_idx]
        mid_pts = 0.5 * (u_pts + l_pts)  # 5 points inner -> outer

        # Measure bangs occlusion just above upper brow contour (y - 12 .. y - 4)
        occ_hits = 0
        occ_tot = 0
        px_samples = []
        for p in mid_pts:
            px0, py0 = int(round(p[0])), int(round(p[1]))
            if 6 <= px0 < w - 6 and 16 <= py0 < h - 6:
                patch = warped[py0 - 5:py0 + 6, px0 - 5:px0 + 6]
                l_patch = lab[py0 - 5:py0 + 6, px0 - 5:px0 + 6, 0]
                skin_above = lab[max(0, py0 - 16):max(1, py0 - 8), px0 - 4:px0 + 5, 0]
                if skin_above.size:
                    # Bangs dark strands sit right above the brow (<110 L)
                    occ_hits += int((skin_above < 95.0).sum())
                    occ_tot += skin_above.size
                # Take darkest 45% (hair strokes) excluding extreme speculars
                flat = patch.reshape(-1, 3)
                fl = l_patch.reshape(-1)
                sel = flat[(fl <= np.percentile(fl, 55)) & (fl >= np.percentile(fl, 10))]
                if len(sel):
                    px_samples.append(sel)

        bang_frac = occ_hits / max(occ_tot, 1)
        span_w = max(20.0, abs(float(mid_pts[-1, 0] - mid_pts[0, 0])))
        base_y = float(mid_pts[0, 1])
        # Normalized vertical offsets from inner head (negative = higher arch)
        dy_rel = [(float(p[1]) - base_y) / span_w for p in mid_pts]
        thick_rel = [max(0.06, abs(float(l_pts[k, 1] - u_pts[k, 1])) / span_w) for k in range(len(mid_pts))]
        # Estimate contrast/density vs skin just below brow
        brow_l = float(np.median(np.vstack(px_samples) @ np.array([0.299, 0.587, 0.114]))) if px_samples else 75.0
        col_med = np.median(np.vstack(px_samples), axis=0) if px_samples else np.array([72.0, 62.0, 56.0], np.float32)
        sides.append(dict(bang_frac=bang_frac, dy_rel=dy_rel, thick_rel=thick_rel, brow_l=brow_l, col=col_med, span_w=span_w))

    # Prefer less bang-occluded side; blend gently if both clean
    s_l, s_r = sides
    if abs(s_l['bang_frac'] - s_r['bang_frac']) > 0.12:
        chosen = s_l if s_l['bang_frac'] < s_r['bang_frac'] else s_r
        w_l, w_r = (0.85, 0.15) if chosen is s_l else (0.15, 0.85)
    else:
        w_l, w_r = 0.5, 0.5

    dy_curve = (w_l * np.array(s_l['dy_rel']) + w_r * np.array(s_r['dy_rel'])).tolist()
    thick_curve = (w_l * np.array(s_l['thick_rel']) + w_r * np.array(s_r['thick_rel'])).tolist()
    brow_rgb = (w_l * s_l['col'] + w_r * s_r['col']).astype(np.float32)
    brow_luma = float(w_l * s_l['brow_l'] + w_r * s_r['brow_l'])
    density = float(np.clip(1.15 - brow_luma / 145.0, 0.45, 0.92))

    # Peak position along [0..1] (lowest y = minimum dy_rel)
    peak_idx = int(np.argmin(dy_curve))
    return dict(
        dy_curve=[round(float(v), 4) for v in dy_curve],
        thick_curve=[round(float(v), 4) for v in thick_curve],
        peak_t=round(peak_idx / 4.0, 2),
        density=round(density, 3),
        brow_luma=round(brow_luma, 1),
        brow_rgb=[round(float(x), 1) for x in brow_rgb],
        brow_color_01=[round(float(np.clip(x / 255.0 * 1.15, 0.06, 0.65)), 4) for x in brow_rgb] + [1.0],
        bang_occlusion=[round(s_l['bang_frac'], 3), round(s_r['bang_frac'], 3)],
    )


def synthesize_eyebrow_under(brow_profile, out_png, tpl_path=None, size=1024):
    """Synthesize HS2 channel-packed EyebrowUnder (bg=[219,99,0,255], peak=[255,255,255,255])."""
    scale = size / 1024.0
    x0 = _BROW_X0 * scale
    x1 = _BROW_X1 * scale
    y_mid = 0.5 * (_BROW_Y0 + _BROW_Y1) * scale
    span = x1 - x0

    t_knots = np.linspace(0.0, 1.0, 5)
    dy_vals = np.array(brow_profile['dy_curve'], dtype=np.float32)
    th_vals = np.array(brow_profile['thick_curve'], dtype=np.float32)
    # Match HS2 UV vertical span with soft natural arch thickness & misty translucent density
    y_curve = lambda t: y_mid + float(np.interp(t, t_knots, dy_vals)) * span * 0.42
    h_curve = lambda t: float(np.clip(np.interp(t, t_knots, th_vals) * span * 0.54, 15.0 * scale, 42.0 * scale))

    # Draw soft translucent base tint + 950 fine curved brow hairs (no solid crayon blocks!)
    base_layer = np.zeros((size, size), dtype=np.float32)
    ts = np.linspace(0.02, 0.98, 260)
    for t in ts:
        cx = int(round(x0 + t * span))
        cy = int(round(y_curve(t)))
        rx = max(2, int(round(h_curve(t) * 0.42)))
        ry = max(2, int(round(h_curve(t) * 0.42)))
        taper = min(1.0, (t + 0.01) / 0.22) * min(1.0, (1.03 - t) / 0.22)
        cv2.ellipse(base_layer, (cx, cy), (rx, ry), 0, 0, 360, float(0.28 * taper * brow_profile['density']), -1)
    base_layer = cv2.GaussianBlur(base_layer, (0, 0), max(1.0, 6.5 * scale))

    stroke_layer = np.zeros((size, size), dtype=np.float32)
    rng = np.random.default_rng(107)
    n_strokes = 950
    for _ in range(n_strokes):
        t = float(rng.uniform(0.01, 0.98))
        bx = x0 + t * span
        by_c = y_curve(t)
        bh = h_curve(t)
        y_off = float(rng.uniform(-0.70, 0.70)) * bh
        dt = 0.04
        slope = (y_curve(min(1.0, t + dt)) - y_curve(max(0.0, t - dt))) / max(2.0 * dt * span, 1.0)
        base_ang = float(np.arctan(slope))
        fan = -0.95 * max(0.0, 0.25 - t) / 0.25 - 0.16 * min(1.0, t / 0.5)
        if y_off > 0.12 * bh:
            fan -= 0.18
        elif y_off < -0.15 * bh:
            fan += 0.14
        angle = base_ang + fan + float(rng.normal(0, 0.09))
        slen = float(rng.uniform(26.0, 60.0)) * scale * (0.55 + 0.45 * (1.0 - 0.45 * t))
        mid_x = bx + np.cos(angle) * slen * 0.50
        mid_y = by_c + y_off + np.sin(angle) * slen * 0.50
        ex = bx + np.cos(angle + 0.12) * slen
        ey = by_c + y_off + np.sin(angle + 0.12) * slen
        taper = min(1.0, (t + 0.02) / 0.20) * min(1.0, (1.04 - t) / 0.20)
        val = float(rng.uniform(0.30, 0.65) * taper * brow_profile['density'])
        pts = np.array([
            [int(round(bx)), int(round(by_c + y_off))],
            [int(round(mid_x)), int(round(mid_y))],
            [int(round(ex)), int(round(ey))],
        ], dtype=np.int32)
        cv2.polylines(stroke_layer, [pts], False, val, max(1, int(round(1.15 * scale))), cv2.LINE_AA)
    stroke_layer = cv2.GaussianBlur(stroke_layer, (0, 0), 0.7 * scale)

    dens = np.clip(base_layer + 0.88 * stroke_layer, 0.0, 0.96)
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
    for g in (0.16, 0.30, 0.48, 0.70):
        bcol = [round(float(np.clip(x * g, 0.035, 0.28)), 4) for x in base_col] + [1.0]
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
