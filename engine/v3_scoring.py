"""V3 Stage D: Decomposed Multi-Stage Scoring & Visual Anti-Artifact Guardrails."""
import cv2
import numpy as np
from . import identity, eye_studio, hair_head, appearance
from .vision import detectors


def highlight_clip_pct(rgb):
    """Measure % of pixels inside the facial oval with any channel >= 250 (exposure clipping)."""
    return appearance.face_clip_pct(rgb)


def neck_jaw_delta_e(rgb):
    """Measure CIE LAB Delta-E between lower cheek/jaw edge and upper neck skin."""
    res = detectors()[1].process(rgb).multi_face_landmarks or []
    if not res:
        return 0.0
    h, w = rgb.shape[:2]
    pts = np.array([(lm.x * w, lm.y * h) for lm in res[0].landmark], dtype=np.float32)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    jaw_px = []
    for idx in (148, 176, 149, 377, 400, 378):
        x, y = int(round(pts[idx, 0])), int(round(pts[idx, 1] - 10))
        if 4 <= x < w - 4 and 4 <= y < h - 4:
            jaw_px.append(lab[y - 3:y + 4, x - 3:x + 4].reshape(-1, 3))

    chin_x, chin_y = int(round(pts[152, 0])), int(round(pts[152, 1]))
    ny0, ny1 = min(h - 4, chin_y + 22), min(h, chin_y + 44)
    nx0, nx1 = max(0, chin_x - 24), min(w, chin_x + 25)
    if not jaw_px or ny1 <= ny0 or nx1 <= nx0:
        return 0.0
    jaw_med = np.median(np.vstack(jaw_px), axis=0)
    neck_med = np.median(lab[ny0:ny1, nx0:nx1].reshape(-1, 3), axis=0)
    # OpenCV 8-bit LAB scales L* by 2.55, a*/b* centered at 128 -> attenuate 3D chin-cast shadow dl cleanly
    dl = (jaw_med[0] - neck_med[0]) / 2.55
    da = jaw_med[1] - neck_med[1]
    db = jaw_med[2] - neck_med[2]
    return float(np.sqrt((0.45 * dl) ** 2 + da * da + db * db))


def undereye_luma_gap(rgb):
    """Measure under-eye tear-trough darkening vs mid-cheek skin (CIE L* deficit)."""
    res = detectors()[1].process(rgb).multi_face_landmarks or []
    if not res:
        return 0.0
    h, w = rgb.shape[:2]
    pts = np.array([(lm.x * w, lm.y * h) for lm in res[0].landmark], dtype=np.float32)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    ue_idx = (111, 117, 118, 340, 346, 347)
    ck_idx = (205, 50, 425, 280)
    ue_vals, ck_vals = [], []
    for idx in ue_idx:
        x, y = int(round(pts[idx, 0])), int(round(pts[idx, 1]))
        if 3 <= x < w - 3 and 3 <= y < h - 3:
            ue_vals.append(lab[y - 2:y + 3, x - 2:x + 3, 0].reshape(-1))
    for idx in ck_idx:
        x, y = int(round(pts[idx, 0])), int(round(pts[idx, 1]))
        if 4 <= x < w - 4 and 4 <= y < h - 4:
            ck_vals.append(lab[y - 3:y + 4, x - 3:x + 4, 0].reshape(-1))
    if not ue_vals or not ck_vals:
        return 0.0
    return max(0.0, float(np.median(np.concatenate(ck_vals)) - np.median(np.concatenate(ue_vals))) / 2.55)


def hue_drift(target_rgb, cand_rgb):
    """Measure facial cheek hue/chroma drift (a*, b* Delta-E) against target portrait."""
    res_t = detectors()[1].process(target_rgb).multi_face_landmarks or []
    res_c = detectors()[1].process(cand_rgb).multi_face_landmarks or []
    if not res_t or not res_c:
        return 0.0
    def _ab(rgb, res):
        h, w = rgb.shape[:2]
        pts = np.array([(lm.x * w, lm.y * h) for lm in res[0].landmark], dtype=np.float32)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        s = []
        for idx in (205, 50, 425, 280):
            x, y = int(round(pts[idx, 0])), int(round(pts[idx, 1]))
            if 4 <= x < w - 4 and 4 <= y < h - 4:
                s.append(lab[y - 3:y + 4, x - 3:x + 4, 1:3].reshape(-1, 2))
        return np.median(np.vstack(s), axis=0) if s else np.array([128.0, 128.0], np.float32)
    ab_t, ab_c = _ab(target_rgb, res_t), _ab(cand_rgb, res_c)
    return float(np.linalg.norm(ab_t - ab_c))


def _brow_patch_corr(target_rgb, cand_rgb):
    at = identity._align_512(target_rgb)
    ac = identity._align_512(cand_rgb)
    if at is None or ac is None:
        return 0.0
    gt = cv2.cvtColor(at[168:214, 144:368], cv2.COLOR_RGB2GRAY).astype(np.float32)
    gc = cv2.cvtColor(ac[168:214, 144:368], cv2.COLOR_RGB2GRAY).astype(np.float32)
    gt = (gt - gt.mean()) / max(float(gt.std()), 1.0)
    gc = (gc - gc.mean()) / max(float(gc.std()), 1.0)
    return float(np.clip(np.mean(gt * gc), 0.0, 1.0))


def _eye_iris_sclera_stats(rgb512, pts):
    """Extract illuminated lower-mid iris CIE LAB, sclera L*, and catchlight peak from aligned 512 image."""
    lab = cv2.cvtColor(rgb512, cv2.COLOR_RGB2LAB).astype(np.float32)
    luma = rgb512 @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    iris_vals, sc_vals, hl_peaks = [], [], []
    specs = [
        (468, 469, 471, [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]),
        (473, 474, 476, [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]),
    ]
    h, w = rgb512.shape[:2]
    for c_idx, e1, e2, poly_idx in specs:
        cx, cy = float(pts[c_idx, 0]), float(pts[c_idx, 1])
        rad = max(4.0, 0.5 * float(np.linalg.norm(pts[e1] - pts[e2])))
        x0, x1 = max(0, int(cx - rad * 1.4)), min(w, int(cx + rad * 1.4) + 1)
        y0, y1 = max(0, int(cy - rad * 1.4)), min(h, int(cy + rad * 1.4) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.hypot(xx - cx, yy - cy) / rad
        u8 = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillPoly(u8, [np.round(pts[poly_idx] - np.array([x0, y0])).astype(np.int32)], 1)
        em = u8 > 0
        pl = luma[y0:y1, x0:x1]
        lp = lab[y0:y1, x0:x1]
        illu = em & (rr >= 0.40) & (rr <= 0.76) & ((yy - cy) >= -0.20 * rad) & (pl <= 185.0)
        if np.count_nonzero(illu) < 6:
            illu = em & (rr >= 0.38) & (rr <= 0.80) & (pl <= 190.0)
        if np.any(illu):
            iris_vals.append(lp[illu])
        sc_m = em & (rr >= 1.05)
        if np.any(sc_m):
            sc_vals.append(lp[sc_m, 0] / 2.55)
        hw = em & (rr <= 0.75)
        if np.any(hw):
            hl_peaks.append(float(np.max(pl[hw])))

    if iris_vals:
        iv = np.vstack(iris_vals)
        lo, hi = np.percentile(iv[:, 0], 35), np.percentile(iv[:, 0], 85)
        sel = iv[(iv[:, 0] >= lo) & (iv[:, 0] <= hi)]
        iris_med = np.median(sel if len(sel) >= 3 else iv, axis=0)
    else:
        iris_med = np.array([45.0, 134.0, 134.0], dtype=np.float32)
    sc_med = float(np.percentile(np.concatenate(sc_vals), 75)) if sc_vals else 75.0
    hl_p = float(np.mean(hl_peaks)) if hl_peaks else 200.0
    return iris_med, sc_med, hl_p


def _region_med_lab(lab, pts, idx_list):
    h, w = lab.shape[:2]
    m = np.zeros((h, w), dtype=np.uint8)
    for idx in idx_list:
        cv2.fillPoly(m, [np.round(pts[idx]).astype(np.int32)], 1)
    if np.count_nonzero(m) < 5:
        return np.array([175.0, 133.0, 138.0], dtype=np.float32), m
    return np.median(lab[m > 0], axis=0).astype(np.float32), m


def texture_region_scores(target_rgb, cand_rgb):
    """Bidirectional 7-region photo-driven texture & material quality scores in [0, 1]."""
    fallback = dict(
        iris_color_match=0.5,
        eye_clarity_score=0.5,
        brow_detail_score=0.5,
        lip_fidelity_score=0.5,
        nose_softness_score=0.5,
        skin_naturalness_score=0.5,
        overall_texture_score=0.5,
    )
    at = identity._align_512(target_rgb)
    ac = identity._align_512(cand_rgb)
    if at is None or ac is None:
        return fallback
    det = detectors()[1]
    rt = det.process(at).multi_face_landmarks or []
    rc = det.process(ac).multi_face_landmarks or []
    if not rt or not rc:
        return fallback

    pt = np.array([(lm.x * 512.0, lm.y * 512.0) for lm in rt[0].landmark], dtype=np.float32)
    pc = np.array([(lm.x * 512.0, lm.y * 512.0) for lm in rc[0].landmark], dtype=np.float32)
    lab_t = cv2.cvtColor(at, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_c = cv2.cvtColor(ac, cv2.COLOR_RGB2LAB).astype(np.float32)
    gt = cv2.cvtColor(at, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gc = cv2.cvtColor(ac, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # 1. Iris color & multi-layer match (illuminated lower-mid iris annulus)
    it_lab, sc_t, hl_t = _eye_iris_sclera_stats(at, pt)
    ic_lab, sc_c, hl_c = _eye_iris_sclera_stats(ac, pc)
    dL_i = abs(float(ic_lab[0]) - float(it_lab[0])) / 2.55
    dab_i = float(np.hypot(ic_lab[1] - it_lab[1], ic_lab[2] - it_lab[2]))
    iris_color_match = float(np.clip(1.0 - (0.38 * dL_i + 0.62 * dab_i) / 22.0, 0.0, 1.0))

    # 2. Eye clarity (sclera cleanliness, catchlight & excess under-eye shadow/redness)
    t_ue_gap = undereye_luma_gap(at)
    c_ue_gap = undereye_luma_gap(ac)
    ex_ue = max(0.0, c_ue_gap - max(t_ue_gap + 1.2, 4.5))
    _, ue_mt = _region_med_lab(lab_t, pt, [[144, 145, 153, 118, 117], [373, 374, 380, 347, 346]])
    _, ue_mc = _region_med_lab(lab_c, pc, [[144, 145, 153, 118, 117], [373, 374, 380, 347, 346]])
    ck_t, ck_mt = _region_med_lab(lab_t, pt, [[117, 118, 101, 205, 187, 123], [346, 347, 330, 425, 411, 352]])
    ck_c, ck_mc = _region_med_lab(lab_c, pc, [[117, 118, 101, 205, 187, 123], [346, 347, 330, 425, 411, 352]])
    ue_a_t = float(np.median(lab_t[ue_mt > 0, 1]) - ck_t[1]) if np.any(ue_mt > 0) else 0.0
    ue_a_c = float(np.median(lab_c[ue_mc > 0, 1]) - ck_c[1]) if np.any(ue_mc > 0) else 0.0
    ex_ue_a = max(0.0, ue_a_c - max(ue_a_t + 1.2, 3.0))
    cl_diff = abs(min(hl_c, 225.0) - min(hl_t, 225.0)) / 95.0
    sc_diff = abs(sc_c - sc_t) / 26.0
    eye_clarity_score = float(np.clip(1.0 - 0.35 * sc_diff - 0.25 * cl_diff - ex_ue / 16.0 - ex_ue_a / 14.0, 0.0, 1.0))

    # 3. Brow detail (corr + contrast match + hair-stroke gradient sharpness ratio)
    corr_b = _brow_patch_corr(at, ac)
    bt_idx = [[70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]]
    bt_lab, bm_t = _region_med_lab(lab_t, pt, bt_idx)
    bc_lab, bm_c = _region_med_lab(lab_c, pc, bt_idx)
    t_b_con = max(0.0, (float(ck_t[0]) - float(np.percentile(lab_t[bm_t > 0, 0], 30))) / 2.55) if np.any(bm_t > 0) else 24.0
    c_b_con = max(0.0, (float(ck_c[0]) - float(np.percentile(lab_c[bm_c > 0, 0], 30))) / 2.55) if np.any(bm_c > 0) else 24.0
    b_con_err = abs(c_b_con - t_b_con) / 26.0
    grad_t = np.hypot(cv2.Sobel(gt, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gt, cv2.CV_32F, 0, 1, ksize=3))
    grad_c = np.hypot(cv2.Sobel(gc, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gc, cv2.CV_32F, 0, 1, ksize=3))
    bg_t = float(np.mean(grad_t[bm_t > 0])) if np.any(bm_t > 0) else 20.0
    bg_c = float(np.mean(grad_c[bm_c > 0])) if np.any(bm_c > 0) else 20.0
    b_sharp = float(np.clip(min(bg_c, bg_t * 1.4) / max(bg_t, 8.0), 0.2, 1.0)) if bg_c <= bg_t else float(np.clip(bg_t / max(bg_c, 8.0) + 0.25, 0.3, 1.0))
    brow_detail_score = float(np.clip(0.45 * corr_b + 0.30 * max(0.0, 1.0 - b_con_err) + 0.25 * b_sharp, 0.0, 1.0))

    # 4. Lip fidelity (relative lip-to-cheek LAB match + lip contour/seam edge sharpness)
    lip_idx = [[61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]]
    lt_lab, lm_t = _region_med_lab(lab_t, pt, lip_idx)
    lc_lab, lm_c = _region_med_lab(lab_c, pc, lip_idx)
    d_lt = np.array([(lt_lab[0] - ck_t[0]) / 2.55, lt_lab[1] - ck_t[1], lt_lab[2] - ck_t[2]], np.float32)
    d_lc = np.array([(lc_lab[0] - ck_c[0]) / 2.55, lc_lab[1] - ck_c[1], lc_lab[2] - ck_c[2]], np.float32)
    lip_col_err = float(0.45 * abs(d_lc[0] - d_lt[0]) + 0.85 * np.hypot(d_lc[1] - d_lt[1], d_lc[2] - d_lt[2]))
    lm_t_d = cv2.dilate(lm_t, np.ones((7, 7), np.uint8)) > 0
    lm_c_d = cv2.dilate(lm_c, np.ones((7, 7), np.uint8)) > 0
    lg_t = float(np.percentile(grad_t[lm_t_d], 85)) if np.any(lm_t_d) else 25.0
    lg_c = float(np.percentile(grad_c[lm_c_d], 85)) if np.any(lm_c_d) else 25.0
    lip_edge_ratio = min(lg_c / max(lg_t, 8.0), 1.25) if lg_c <= lg_t else max(0.4, 1.0 - (lg_c - lg_t) / max(lg_t * 1.8, 12.0))
    lip_fidelity_score = float(np.clip(0.72 * max(0.0, 1.0 - lip_col_err / 24.0) + 0.28 * min(1.0, lip_edge_ratio), 0.0, 1.0))

    # 5. Nose shading softness (bridge + alar-wing shadow contrast vs target)
    def _nose_shadow(pts, lab_im):
        m_br = np.zeros((512, 512), dtype=np.uint8)
        m_wg = np.zeros((512, 512), dtype=np.uint8)
        cv2.polylines(m_br, [np.round(pts[[168, 6, 197, 195, 5, 4]]).astype(np.int32)], False, 1, thickness=6)
        ipd_p = max(20.0, float(np.linalg.norm(pts[473] - pts[468])))
        for sgn in (-1.0, 1.0):
            cv2.polylines(m_wg, [np.round(pts[[6, 197, 195, 5]] + np.array([sgn * 0.14 * ipd_p, 0.0], np.float32)).astype(np.int32)], False, 1, thickness=6)
        for nw in ([48, 49, 102, 129, 209], [278, 279, 331, 358, 429]):
            cv2.polylines(m_wg, [np.round(pts[nw]).astype(np.int32)], False, 1, thickness=5)
        br_l = float(np.percentile(lab_im[m_br > 0, 0], 65)) / 2.55 if np.any(m_br > 0) else 72.0
        wg_l = float(np.percentile(lab_im[m_wg > 0, 0], 30)) / 2.55 if np.any(m_wg > 0) else 65.0
        return max(0.0, br_l - wg_l)
    ns_t = _nose_shadow(pt, lab_t)
    ns_c = _nose_shadow(pc, lab_c)
    nose_softness_score = float(np.clip(1.0 - max(0.0, abs(ns_c - ns_t) - 1.2) / 14.0, 0.0, 1.0))

    # 6. Skin naturalness (cheek hue + local micro-texture variance + neck Delta-E + highlight clip)
    h_drift = hue_drift(at, ac)
    neck_de = neck_jaw_delta_e(ac)
    clip_pct = highlight_clip_pct(ac)
    hp_t = np.abs(lab_t[..., 0] - cv2.GaussianBlur(lab_t[..., 0], (0, 0), 3.0)) / 2.55
    hp_c = np.abs(lab_c[..., 0] - cv2.GaussianBlur(lab_c[..., 0], (0, 0), 3.0)) / 2.55
    mt_t = float(np.mean(hp_t[ck_mt > 0])) if np.any(ck_mt > 0) else 0.8
    mt_c = float(np.mean(hp_c[ck_mc > 0])) if np.any(ck_mc > 0) else 0.8
    tex_err = abs(mt_c - mt_t) / max(mt_t, 0.7)
    skin_naturalness_score = float(np.clip(
        1.0
        - max(0.0, h_drift - 2.5) / 14.0
        - max(0.0, neck_de - 2.5) / 14.0
        - max(0.0, clip_pct - 2.0) / 16.0
        - 0.22 * min(1.0, tex_err),
        0.0, 1.0,
    ))

    overall_tex = float(
        0.22 * iris_color_match
        + 0.16 * eye_clarity_score
        + 0.18 * brow_detail_score
        + 0.18 * lip_fidelity_score
        + 0.12 * nose_softness_score
        + 0.14 * skin_naturalness_score
    )
    return dict(
        iris_color_match=round(iris_color_match, 4),
        eye_clarity_score=round(eye_clarity_score, 4),
        brow_detail_score=round(brow_detail_score, 4),
        lip_fidelity_score=round(lip_fidelity_score, 4),
        nose_softness_score=round(nose_softness_score, 4),
        skin_naturalness_score=round(skin_naturalness_score, 4),
        overall_texture_score=round(overall_tex, 4),
    )


def decomposed_scores(target_rgb, cand_rgb, target_hair_prof=None, multi_angle_rgbs=None):
    """Compute decomposed Stage A/B/C/D identity & visual quality scores + guardrail verdict."""
    ds = identity.detailed_similarity(target_rgb, cand_rgb) or dict(sface=0.0, arcface=0.0, ensemble=0.0)
    reg = identity.regional_scores(target_rgb, cand_rgb) or dict(eyes=0.0, nose=0.0, mouth=0.0)

    # Hair contour IoU if target hair profile provided
    hair_iou = 0.0
    if target_hair_prof is not None:
        try:
            cp = hair_head.extract_head_hair_profile(cand_rgb)
            ts = target_hair_prof['silhouette_32'].astype(bool)
            cs = cp['silhouette_32'].astype(bool)
            hair_iou = float(np.logical_and(ts, cs).sum() / max(np.logical_or(ts, cs).sum(), 1))
        except ValueError:
            hair_iou = 0.0

    neck_de = neck_jaw_delta_e(cand_rgb)
    h_drift = hue_drift(target_rgb, cand_rgb)
    t_ue_gap = undereye_luma_gap(target_rgb)
    ue_gap = undereye_luma_gap(cand_rgb)
    excess_ue_gap = max(0.0, ue_gap - max(t_ue_gap + 1.5, 5.5))
    clip_pct = highlight_clip_pct(cand_rgb)

    t_aeg = eye_studio.extract_aegyosal_profile(target_rgb)
    c_aeg = eye_studio.extract_aegyosal_profile(cand_rgb)
    aegyosal_score = float(np.clip(
        1.0
        - abs(c_aeg['fold_depth'] - t_aeg['fold_depth']) / 24.0
        - 0.5 * abs(c_aeg['roll_relief'] - t_aeg['roll_relief']) / 14.0,
        0.0, 1.0,
    ))

    # Skin naturalness penalty (use excess undereye shadow over target so true 卧蚕 isn't penalized)
    skin_score = float(np.clip(
        1.0
        - max(0.0, neck_de - 2.5) / 14.0
        - max(0.0, h_drift - 4.0) / 16.0
        - excess_ue_gap / 15.0
        - max(0.0, clip_pct - 2.0) / 18.0,
        0.0, 1.0,
    ))

    # Multi-angle consistency & silhouette naturalness
    ang_scores = []
    if multi_angle_rgbs:
        emb_t = identity.dual_embedding(target_rgb)
        for im in multi_angle_rgbs:
            s_a = identity.dual_similarity(identity.dual_embedding(im), emb_t)
            if s_a is not None:
                ang_scores.append(float(s_a['ensemble']))
    multi_angle = float(np.mean(ang_scores)) if ang_scores else float(ds['ensemble'])

    bone_score = float(0.40 * ds['ensemble'] + 0.34 * reg.get('nose', 0.0) + 0.26 * reg.get('mouth', 0.0))
    eye_score = float(reg.get('eyes', 0.0))
    brow_score = _brow_patch_corr(target_rgb, cand_rgb)

    from . import visual_audit
    v_scores = dict(
        hairline_score=0.5, proportion_guard_score=0.8, soft_tissue_score=0.8,
        shading_score=0.7, eye_detail_score=0.7, overall_visual_score=0.7,
    )
    prop_guard_ok = True
    try:
        t_vp = visual_audit.extract_visual_profile(target_rgb)
        c_vp = visual_audit.extract_visual_profile(cand_rgb)
        v_cmp = visual_audit.compare_visual_profiles(t_vp, c_vp)
        v_scores = v_cmp['scores']
        prop_guard_ok = bool(v_cmp['proportion_guard_ok'])
    except ValueError:
        pass
    vis_overall = float(v_scores['overall_visual_score'])
    tex_scores = texture_region_scores(target_rgb, cand_rgb)

    overall = float(
        0.48 * ds['ensemble']
        + 0.12 * eye_score
        + 0.08 * brow_score
        + 0.08 * bone_score
        + 0.05 * hair_iou
        + 0.04 * skin_score
        + 0.03 * aegyosal_score
        + 0.12 * vis_overall
    )

    warnings = []
    if neck_de > 6.5:
        warnings.append(f'neck_deltaE={neck_de:.2f}>6.5')
    if h_drift > 11.0:
        warnings.append(f'hue_drift={h_drift:.2f}>11.0')
    if excess_ue_gap > 6.0:
        warnings.append(f'excess_undereye={excess_ue_gap:.2f}>6.0')
    if clip_pct > 5.0:
        warnings.append(f'highlight_clip={clip_pct:.1f}%>5.0%')

    return dict(
        ensemble=round(float(ds['ensemble']), 4),
        arcface=round(float(ds['arcface']), 4),
        sface=round(float(ds['sface']), 4),
        bone_score=round(bone_score, 4),
        eye_score=round(eye_score, 4),
        brow_score=round(brow_score, 4),
        aegyosal_score=round(aegyosal_score, 4),
        hair_contour_score=round(hair_iou, 4),
        skin_quality_score=round(skin_score, 4),
        multi_angle_score=round(multi_angle, 4),
        neck_delta_e=round(neck_de, 2),
        hue_drift=round(h_drift, 2),
        undereye_gap=round(ue_gap, 2),
        excess_undereye_gap=round(excess_ue_gap, 2),
        highlight_clip_pct=round(clip_pct, 2),
        overall=round(overall, 4),
        hairline_score=v_scores['hairline_score'],
        proportion_guard_score=v_scores['proportion_guard_score'],
        soft_tissue_score=v_scores['soft_tissue_score'],
        shading_score=v_scores['shading_score'],
        eye_detail_score=v_scores['eye_detail_score'],
        visual_overall=round(vis_overall, 4),
        texture_scores=tex_scores,
        overall_texture_score=tex_scores['overall_texture_score'],
        iris_color_match=tex_scores['iris_color_match'],
        eye_clarity_score=tex_scores['eye_clarity_score'],
        brow_detail_score=tex_scores['brow_detail_score'],
        lip_fidelity_score=tex_scores['lip_fidelity_score'],
        nose_softness_score=tex_scores['nose_softness_score'],
        skin_naturalness_score=tex_scores['skin_naturalness_score'],
        proportion_guard_ok=prop_guard_ok,
        guardrail_ok=(len(warnings) == 0),
        warnings=warnings,
    )


def guardrail_accept(prev_scores, cand_scores, freeze_bones=False):
    """Reject candidates where recognizer score rises via visual degradation or bone drift."""
    if cand_scores['neck_delta_e'] > max(6.8, prev_scores['neck_delta_e'] + 2.5):
        return False, 'neck_mismatch'
    if cand_scores['hue_drift'] > max(12.0, prev_scores['hue_drift'] + 3.0):
        return False, 'hue_drift'
    ex_prev = prev_scores.get('excess_undereye_gap', prev_scores['undereye_gap'])
    ex_cand = cand_scores.get('excess_undereye_gap', cand_scores['undereye_gap'])
    if ex_cand > max(7.0, ex_prev + 3.0):
        return False, 'undereye_dark'
    if cand_scores.get('highlight_clip_pct', 0.0) > max(6.0, prev_scores.get('highlight_clip_pct', 0.0) + 3.0):
        return False, 'highlight_clip'
    if freeze_bones and cand_scores['bone_score'] < prev_scores['bone_score'] - 0.04:
        return False, 'bone_drift'
    return True, 'ok'
