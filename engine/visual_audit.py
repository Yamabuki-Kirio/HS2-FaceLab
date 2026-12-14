"""Generalized IPD-Normalized Visual Audit & Bidirectional Curvature Refinement."""
from collections import OrderedDict
import copy
import cv2
import numpy as np
from . import hair_head, identity
from .vision import detectors

_VP_CACHE = OrderedDict()

_LEFT_OVAL = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152]
_RIGHT_OVAL = [454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152]
_LEFT_LASH = [246, 161, 160, 159, 158, 157, 173]
_RIGHT_LASH = [398, 384, 385, 386, 387, 388, 466]
_LEFT_EYE_POLY = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
_RIGHT_EYE_POLY = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
_LIP_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]

_GUARD_KEYS = (
    'mid_third', 'lower_third', 'intercanthal', 'eye_width',
    'face_width_in_eyes', 'eye_to_chin', 'eye_to_mouth',
)
_HAIRLINE_KEYS = ('visible_upper_third', 'fh_area', 'fh_taper', 'fh_w_055', 'fh_w_070', 'fh_w_085', 'fh_asym', 'brow_tail_vis')
_SOFT_KEYS = ('chin_roundness', 'cheek_fullness', 'mid_cheek_w', 'jaw_width_ipd', 'lower_jaw_w', 'jaw_taper')
_PROMINENCE_KEYS = (
    'mouth_w_over_jaw', 'mouth_h_over_face', 'eye_w_over_face', 'eye_h_over_face',
    'mouth_w_ipd', 'mouth_h_ipd', 'eye_h_ipd', 'head_area_ipd2', 'head_w_eye',
)
_SHADING_KEYS = ('undereye_luma_gap', 'undereye_a_gap', 'midface_local_contrast', 'nose_bridge_contrast', 'lip_edge_sharpness')
_EYE_KEYS = ('iris_aperture_ratio', 'upper_lid_iris_cov', 'iris_vert_offset', 'sclera_luma', 'lash_edge_strength', 'eye_area', 'dark_iris_area')

ALL_METRIC_KEYS = _HAIRLINE_KEYS + _GUARD_KEYS + _SOFT_KEYS + _PROMINENCE_KEYS + _SHADING_KEYS + _EYE_KEYS


def _chain_x_at_y(pts_chain, target_y):
    ys = pts_chain[:, 1]
    xs = pts_chain[:, 0]
    for i in range(len(ys) - 1):
        y0, y1 = float(ys[i]), float(ys[i + 1])
        if (y0 <= target_y <= y1) or (y1 <= target_y <= y0):
            denom = y1 - y0
            if abs(denom) < 1e-4:
                return 0.5 * (float(xs[i]) + float(xs[i + 1]))
            t = (target_y - y0) / denom
            return float(xs[i]) + t * (float(xs[i + 1]) - float(xs[i]))
    idx = int(np.argmin(np.abs(ys - target_y)))
    return float(xs[idx])


def _forehead_widths_and_hairline(lab, hair_mask, valid_mask, oval_mask, skin_lab, eye_y, mid_x, brow_avg_y, ipd, valid_top_y):
    h, w = lab.shape[:2]
    # Use clean inner-face skin color across the full upper forehead (not masked by outer hair_mask)
    l_diff = np.abs(lab[..., 0] - float(skin_lab[0]))
    ab_diff = np.hypot(lab[..., 1] - float(skin_lab[1]), lab[..., 2] - float(skin_lab[2]))
    fh_skin = valid_mask & (l_diff < 42.0) & (ab_diff < 24.0) & (lab[..., 0] > float(skin_lab[0]) - 28.0)

    # Scan upward from just above brows in central forehead band, bridging thin wispy gaps (<= 9 rows)
    bx0 = max(0, int(round(mid_x - 0.35 * ipd)))
    bx1 = min(w, int(round(mid_x + 0.35 * ipd)) + 1)
    y_start = max(valid_top_y, int(round(brow_avg_y)) - 4)
    y_min = max(valid_top_y, int(round(eye_y - 1.75 * ipd)))

    band_frac = fh_skin[:, bx0:bx1].mean(axis=1)
    best_y = y_start
    gap = 0
    for yy in range(y_start, y_min - 1, -1):
        if band_frac[yy] >= 0.16:
            best_y = yy
            gap = 0
        else:
            gap += 1
            if gap >= 10:
                break
    visible_hairline_y = float(best_y)

    fy0 = max(valid_top_y, int(round(brow_avg_y - 1.20 * ipd)))
    fy1 = max(fy0 + 1, int(round(brow_avg_y)))
    fx0 = max(0, int(round(mid_x - 0.75 * ipd)))
    fx1 = min(w, int(round(mid_x + 0.75 * ipd)))
    fh_area = float(fh_skin[fy0:fy1, fx0:fx1].mean()) if (fy1 > fy0 and fx1 > fx0) else 0.0

    # Measure total contiguous forehead skin width between outer hair/temple walls at 0.55, 0.70, 0.85 IPD.
    x_lo = max(0, int(round(mid_x - 1.15 * ipd)))
    x_hi = min(w, int(round(mid_x + 1.15 * ipd)) + 1)
    cx = int(round(mid_x))

    def _span_at_row(yy):
        row = fh_skin[yy]
        # Start from the exposed forehead skin nearest mid_x (handles thin wispy center strands cleanly)
        seed_xs = np.where(row[max(x_lo, cx - 18):min(x_hi, cx + 19)])[0]
        if len(seed_xs) == 0:
            return 0.0, 0.0
        sx = int(max(x_lo, cx - 18) + seed_xs[np.argmin(np.abs((max(x_lo, cx - 18) + seed_xs) - cx))])
        l_edge = sx
        miss = 0
        for x in range(sx, x_lo - 1, -1):
            if row[x]:
                l_edge = x
                miss = 0
            else:
                miss += 1
                if miss >= 5:
                    break
        r_edge = sx
        miss = 0
        for x in range(sx, x_hi):
            if row[x]:
                r_edge = x
                miss = 0
            else:
                miss += 1
                if miss >= 5:
                    break
        # Count actual exposed skin width + left-vs-right symmetry around mid_x
        span_skin = float(row[l_edge:r_edge + 1].sum())
        l_skin = float(row[l_edge:cx].sum()) / ipd
        r_skin = float(row[cx:r_edge + 1].sum()) / ipd
        asym = (l_skin - r_skin) / max(l_skin + r_skin, 0.25)
        return max(0.0, span_skin) / ipd, asym

    widths, asyms = [], []
    for frac in (0.55, 0.70, 0.85):
        yc = int(np.clip(round(eye_y - frac * ipd), valid_top_y, h - 1))
        rows = range(max(valid_top_y, yc - 3), min(h, yc + 4))
        pairs = [_span_at_row(yy) for yy in rows]
        widths.append(float(np.mean([p[0] for p in pairs])) if pairs else 0.0)
        asyms.append(float(np.mean([p[1] for p in pairs])) if pairs else 0.0)

    fh_taper = (widths[1] + widths[2]) / max(2.0 * widths[0], 0.30)
    return visible_hairline_y, widths[0], widths[1], widths[2], (float(np.mean(asyms)) if asyms else 0.0), fh_area, fh_taper


def extract_visual_profile(rgb, align_cache=None):
    """Extract universal IPD-normalized facial geometry, hairline, shading & eye-detail profile."""
    vp_key = identity.image_key(rgb) if align_cache is None else None
    if vp_key is not None:
        hit, val = identity.cache_get(_VP_CACHE, vp_key)
        if hit:
            return copy.deepcopy(val)
    if align_cache is None:
        warped, pts_w, valid_mask = hair_head.align_to_hs2_frame(rgb, size=512)
        lab = cv2.cvtColor(warped, cv2.COLOR_RGB2LAB).astype(np.float32)
        skin_lab = hair_head._sample_cheek_lab(lab, pts_w, valid_mask)
        oval_mask, brow_exclude, neck_box = hair_head._face_anatomy_masks(pts_w, h=512, w=512)
        hair_mask = hair_head._segment_hair_mask(
            warped, pts_w, valid_mask, lab=lab, skin_lab=skin_lab,
            oval_mask=oval_mask, brow_exclude=brow_exclude, neck_box=neck_box,
        )
    else:
        warped, pts_w, valid_mask, lab, skin_lab, oval_mask, brow_exclude, neck_box, hair_mask = align_cache

    h, w = warped.shape[:2]
    ipd = max(20.0, float(np.linalg.norm(pts_w[473] - pts_w[468])))
    eye_y = 0.5 * (float(pts_w[468, 1]) + float(pts_w[473, 1]))
    mid_x = 0.5 * (float(pts_w[468, 0]) + float(pts_w[473, 0]))
    brow_avg_y = float(np.mean(pts_w[[105, 66, 334, 296], 1]))
    nose_base_y = float(pts_w[2, 1])
    chin_y = float(pts_w[152, 1])
    mouth_mid_y = 0.5 * (float(pts_w[13, 1]) + float(pts_w[14, 1]))

    v_rows = np.where(valid_mask.any(axis=1))[0]
    valid_top_y = int(v_rows.min()) if len(v_rows) else 0
    ys_h, _ = np.where(hair_mask)
    crown_top_y = int(ys_h.min()) if len(ys_h) else valid_top_y
    crown_cropped = bool(crown_top_y <= valid_top_y + 4)

    vis_hl_y, fh_w_055, fh_w_070, fh_w_085, fh_asym, fh_area, fh_taper = _forehead_widths_and_hairline(
        lab, hair_mask, valid_mask, oval_mask, skin_lab, eye_y, mid_x, brow_avg_y, ipd, valid_top_y,
    )
    visible_upper_third = max(0.05, (brow_avg_y - vis_hl_y) / ipd)
    visible_hairline_above_eye = max(0.20, (eye_y - vis_hl_y) / ipd)

    # Outer eyebrow tail exposure
    bt_vals = []
    for idx in (70, 63, 46, 300, 293, 276):
        px, py = int(round(pts_w[idx, 0])), int(round(pts_w[idx, 1]))
        x0, x1 = max(0, px - 7), min(w, px + 8)
        y0, y1 = max(0, py - 7), min(h, py + 8)
        if x1 > x0 and y1 > y0 and valid_mask[y0:y1, x0:x1].any():
            vis_patch = valid_mask[y0:y1, x0:x1] & (~hair_mask[y0:y1, x0:x1])
            bt_vals.append(float(vis_patch.mean()))
    brow_tail_vis = float(np.mean(bt_vals)) if bt_vals else 0.75

    # 3-Thirds & 5-Eyes guard metrics
    mid_third = (nose_base_y - brow_avg_y) / ipd
    lower_third = (chin_y - nose_base_y) / ipd
    intercanthal = float(np.linalg.norm(pts_w[362] - pts_w[133])) / ipd
    ew_l = float(np.linalg.norm(pts_w[133] - pts_w[33]))
    ew_r = float(np.linalg.norm(pts_w[263] - pts_w[362]))
    eye_width_px = 0.5 * (ew_l + ew_r)
    eye_width = eye_width_px / ipd
    face_w_px = max(20.0, float(np.linalg.norm(pts_w[454] - pts_w[234])))
    face_width_in_eyes = face_w_px / max(eye_width_px, 1.0)
    eye_to_chin = (chin_y - eye_y) / ipd
    eye_to_mouth = (mouth_mid_y - eye_y) / ipd

    # Bidirectional soft-tissue contour curvature
    l_chain = pts_w[_LEFT_OVAL]
    r_chain = pts_w[_RIGHT_OVAL]
    y_c1 = chin_y - 0.14 * max(12.0, chin_y - mouth_mid_y)
    y_c2 = chin_y - 0.28 * max(12.0, chin_y - mouth_mid_y)
    w_c1 = abs(_chain_x_at_y(r_chain, y_c1) - _chain_x_at_y(l_chain, y_c1)) / face_w_px
    w_c2 = abs(_chain_x_at_y(r_chain, y_c2) - _chain_x_at_y(l_chain, y_c2)) / face_w_px
    chin_roundness = 0.55 * w_c1 + 0.45 * w_c2
    cheek_fullness = (
        0.5 * (float(np.linalg.norm(pts_w[361] - pts_w[132])) + float(np.linalg.norm(pts_w[397] - pts_w[172])))
        / face_w_px
    )
    mid_cheek_w = (
        0.5 * (float(np.linalg.norm(pts_w[323] - pts_w[93])) + float(np.linalg.norm(pts_w[361] - pts_w[132])))
        / ipd
    )
    jaw_width_ipd = (
        0.5 * (float(np.linalg.norm(pts_w[288] - pts_w[58])) + float(np.linalg.norm(pts_w[397] - pts_w[172])))
        / ipd
    )
    lower_jaw_w = (
        0.5 * (float(np.linalg.norm(pts_w[365] - pts_w[136])) + float(np.linalg.norm(pts_w[379] - pts_w[150])))
        / ipd
    )
    jaw_taper = jaw_width_ipd / max(face_w_px / ipd, 1.0)
    mouth_w_ipd = float(np.linalg.norm(pts_w[291] - pts_w[61])) / ipd
    mouth_h_ipd = float(np.linalg.norm(pts_w[17] - pts_w[0])) / ipd
    mouth_w_over_jaw = mouth_w_ipd / max(jaw_width_ipd, 0.5)
    mouth_h_over_face = mouth_h_ipd / max(eye_to_chin, 0.8)
    eye_w_over_face = eye_width / max(face_w_px / ipd, 1.0)
    eye_h_ipd = 0.5 * (
        float(np.linalg.norm(pts_w[159] - pts_w[145])) + float(np.linalg.norm(pts_w[386] - pts_w[374]))
    ) / ipd
    eye_h_over_face = eye_h_ipd / max(eye_to_chin, 0.8)

    head_mask = hair_mask | (oval_mask > 0)
    chin_end = max(1, min(h, int(round(chin_y)) + 1))
    head_area_ipd2 = float(head_mask[:chin_end, :].sum()) / (ipd * ipd)
    ey_hi = max(0, int(round(eye_y)) - 5)
    ey_lo = min(h, int(round(eye_y)) + 6)
    hx = np.where(head_mask[ey_hi:ey_lo].any(axis=0))[0] if ey_lo > ey_hi else np.array([], dtype=np.int64)
    head_w_eye = (float(hx[-1] - hx[0]) / ipd) if len(hx) else (face_w_px / ipd)

    # Local shading & redness contrast in CIE L* [0..100] and OpenCV a* [0..255]
    L_cie = lab[..., 0] / 2.55
    ue_vals, ck_vals = [], []
    ue_a_vals, ck_a_vals = [], []
    for idx in (111, 117, 118, 340, 346, 347):
        x, y = int(round(pts_w[idx, 0])), int(round(pts_w[idx, 1]))
        if 3 <= x < w - 3 and 3 <= y < h - 3 and valid_mask[y, x]:
            ue_vals.append(L_cie[y - 2:y + 3, x - 2:x + 3].reshape(-1))
            ue_a_vals.append(lab[y - 2:y + 3, x - 2:x + 3, 1].reshape(-1))
    for idx in (205, 50, 425, 280):
        x, y = int(round(pts_w[idx, 0])), int(round(pts_w[idx, 1]))
        if 4 <= x < w - 4 and 4 <= y < h - 4 and valid_mask[y, x]:
            ck_vals.append(L_cie[y - 3:y + 4, x - 3:x + 4].reshape(-1))
            ck_a_vals.append(lab[y - 3:y + 4, x - 3:x + 4, 1].reshape(-1))
    undereye_luma_gap = (
        max(-5.0, float(np.median(np.concatenate(ck_vals)) - np.median(np.concatenate(ue_vals))))
        if (ue_vals and ck_vals) else 0.0
    )
    undereye_a_gap = (
        max(-4.0, float(np.median(np.concatenate(ue_a_vals)) - np.median(np.concatenate(ck_a_vals))))
        if (ue_a_vals and ck_a_vals) else 0.0
    )

    yy_g, xx_g = np.mgrid[0:h, 0:w]
    mf_mask = (
        (oval_mask > 0)
        & valid_mask
        & (yy_g >= int(eye_y + 0.18 * ipd))
        & (yy_g <= int(mouth_mid_y))
        & (np.abs(xx_g - mid_x) > 0.12 * ipd)
    )
    cheek_occ_zone = (
        (oval_mask > 0)
        & valid_mask
        & (yy_g >= int(eye_y + 0.18 * ipd))
        & (yy_g <= int(mouth_mid_y))
        & (np.abs(xx_g - mid_x) >= 0.24 * ipd)
        & (np.abs(xx_g - mid_x) <= 0.88 * ipd)
    )
    cheek_hair_occ = (
        float((hair_mask | (lab[..., 0] < min(130.0, float(skin_lab[0]) - 72.0)))[cheek_occ_zone].mean())
        if np.any(cheek_occ_zone) else 0.0
    )
    hp_L = np.abs(L_cie - cv2.GaussianBlur(L_cie, (0, 0), 9.0))
    midface_local_contrast = float(hp_L[mf_mask].mean()) if np.any(mf_mask) else 2.0

    # Nose bridge vs adjacent nasal wall contrast
    br_vals, side_vals = [], []
    for idx in (6, 197, 195, 5):
        nx, ny = int(round(pts_w[idx, 0])), int(round(pts_w[idx, 1]))
        if 2 <= nx < w - 2 and 2 <= ny < h - 2:
            br_vals.append(float(L_cie[ny - 1:ny + 2, nx - 2:nx + 3].mean()))
        for sgn in (-1.0, 1.0):
            sx = int(round(pts_w[idx, 0] + sgn * 0.14 * ipd))
            if 2 <= sx < w - 2 and 2 <= ny < h - 2:
                side_vals.append(float(L_cie[ny - 2:ny + 3, sx - 2:sx + 3].mean()))
    nose_bridge_contrast = max(0.0, (max(br_vals) - min(side_vals))) if (br_vals and side_vals) else 0.0

    # Lip outer contour edge sharpness
    gx = cv2.Sobel(L_cie, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(L_cie, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    gmag = np.hypot(gx, gy)
    lip_band = np.zeros((h, w), dtype=np.uint8)
    cv2.polylines(lip_band, [np.round(pts_w[_LIP_OUTER]).astype(np.int32)], True, 1, thickness=3)
    lip_edge_sharpness = float(gmag[lip_band > 0].mean()) if np.any(lip_band > 0) else 2.0

    # Eye-detail metrics
    specs = [
        (468, 469, 471, 33, 133, 159, 145, _LEFT_EYE_POLY, _LEFT_LASH),
        (473, 474, 476, 362, 263, 386, 374, _RIGHT_EYE_POLY, _RIGHT_LASH),
    ]
    ap_ratios, covs, v_offs, sc_lumas, lash_strs, eye_areas, dark_irises = [], [], [], [], [], [], []
    gray_w = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)
    cheek_L_med = float(np.median(np.concatenate(ck_vals))) if ck_vals else 70.0
    for c_i, e1, e2, c_in, c_out, u_lid, l_lid, poly_idx, lash_idx in specs:
        cx_e, cy_e = float(pts_w[c_i, 0]), float(pts_w[c_i, 1])
        rad = max(3.5, 0.5 * float(np.linalg.norm(pts_w[e1] - pts_w[e2])))
        eh = max(3.0, abs(float(pts_w[l_lid, 1] - pts_w[u_lid, 1])))
        ap_ratios.append((2.0 * rad) / eh)
        cov = float(np.clip((float(pts_w[u_lid, 1]) - (cy_e - rad)) / (2.0 * rad), 0.0, 0.8))
        covs.append(cov)
        mid_ly = 0.5 * (float(pts_w[u_lid, 1]) + float(pts_w[l_lid, 1]))
        v_offs.append((cy_e - mid_ly) / eh)
        eye_poly_full = np.round(pts_w[poly_idx]).astype(np.int32)
        eye_areas.append(float(cv2.contourArea(eye_poly_full)) / (ipd * ipd))
        em_full = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(em_full, [eye_poly_full], 1)
        dark_irises.append(float(((em_full > 0) & (gray_w < 85)).sum()) / (ipd * ipd))

        ex0, ex1 = max(0, int(cx_e - rad * 1.4)), min(w, int(cx_e + rad * 1.4) + 1)
        ey0, ey1 = max(0, int(cy_e - rad * 1.4)), min(h, int(cy_e + rad * 1.4) + 1)
        if ex1 > ex0 and ey1 > ey0:
            py_g, px_g = np.mgrid[ey0:ey1, ex0:ex1]
            rr = np.hypot(px_g - cx_e, py_g - cy_e) / rad
            em = np.zeros((ey1 - ey0, ex1 - ex0), dtype=np.uint8)
            cv2.fillPoly(em, [np.round(pts_w[poly_idx] - np.array([ex0, ey0])).astype(np.int32)], 1)
            sc = warped[ey0:ey1, ex0:ex1][(em > 0) & (rr >= 1.05)].astype(np.float32)
            if len(sc) >= 4:
                sc_l = sc[:, 0] * 0.299 + sc[:, 1] * 0.587 + sc[:, 2] * 0.114
                sc_lumas.append(float(np.percentile(sc_l, 75)))

        # Upper lash dark edge strength normalized by cheek luminance
        l_pts = np.round(pts_w[lash_idx]).astype(np.int32)
        lm = np.zeros((h, w), dtype=np.uint8)
        cv2.polylines(lm, [l_pts], False, 1, thickness=3)
        if np.any(lm > 0):
            # Compare upper lash darkness relative to cheek L*
            lash_drop = max(0.0, cheek_L_med - float(np.percentile(L_cie[lm > 0], 25))) / max(cheek_L_med, 20.0)
            lash_strs.append(lash_drop)

    res_out = dict(
        ipd=round(ipd, 2),
        crown_cropped=crown_cropped,
        crown_top_y=int(crown_top_y),
        valid_top_y=int(valid_top_y),
        visible_hairline_y=round(vis_hl_y, 2),
        visible_upper_third=round(float(visible_upper_third), 4),
        visible_hairline_above_eye=round(float(visible_hairline_above_eye), 4),
        fh_area=round(float(fh_area), 4),
        fh_taper=round(float(fh_taper), 4),
        fh_w_055=round(float(fh_w_055), 4),
        fh_w_070=round(float(fh_w_070), 4),
        fh_w_085=round(float(fh_w_085), 4),
        fh_asym=round(float(fh_asym), 4),
        brow_tail_vis=round(float(brow_tail_vis), 4),
        mid_third=round(float(mid_third), 4),
        lower_third=round(float(lower_third), 4),
        intercanthal=round(float(intercanthal), 4),
        eye_width=round(float(eye_width), 4),
        face_width_in_eyes=round(float(face_width_in_eyes), 4),
        eye_to_chin=round(float(eye_to_chin), 4),
        eye_to_mouth=round(float(eye_to_mouth), 4),
        chin_roundness=round(float(chin_roundness), 4),
        cheek_fullness=round(float(cheek_fullness), 4),
        mid_cheek_w=round(float(mid_cheek_w), 4),
        jaw_width_ipd=round(float(jaw_width_ipd), 4),
        lower_jaw_w=round(float(lower_jaw_w), 4),
        jaw_taper=round(float(jaw_taper), 4),
        mouth_w_over_jaw=round(float(mouth_w_over_jaw), 4),
        mouth_h_over_face=round(float(mouth_h_over_face), 4),
        eye_w_over_face=round(float(eye_w_over_face), 4),
        eye_h_over_face=round(float(eye_h_over_face), 4),
        mouth_w_ipd=round(float(mouth_w_ipd), 4),
        mouth_h_ipd=round(float(mouth_h_ipd), 4),
        eye_h_ipd=round(float(eye_h_ipd), 4),
        head_area_ipd2=round(float(head_area_ipd2), 4),
        head_w_eye=round(float(head_w_eye), 4),
        undereye_luma_gap=round(float(undereye_luma_gap), 4),
        undereye_a_gap=round(float(undereye_a_gap), 4),
        midface_local_contrast=round(float(midface_local_contrast), 4),
        nose_bridge_contrast=round(float(nose_bridge_contrast), 4),
        lip_edge_sharpness=round(float(lip_edge_sharpness), 4),
        iris_aperture_ratio=round(float(np.mean(ap_ratios)) if ap_ratios else 1.2, 4),
        upper_lid_iris_cov=round(float(np.mean(covs)) if covs else 0.18, 4),
        iris_vert_offset=round(float(np.mean(v_offs)) if v_offs else -0.05, 4),
        sclera_luma=round(float(np.mean(sc_lumas)) if sc_lumas else 185.0, 2),
        lash_edge_strength=round(float(np.mean(lash_strs)) if lash_strs else 0.45, 4),
        eye_area=round(float(np.mean(eye_areas)) if eye_areas else 0.054, 4),
        dark_iris_area=round(float(np.mean(dark_irises)) if dark_irises else 0.030, 4),
        cheek_hair_occ=round(float(cheek_hair_occ), 4),
    )
    if vp_key is not None:
        identity.cache_put(_VP_CACHE, vp_key, copy.deepcopy(res_out))
    return res_out


def compare_visual_profiles(target_prof, cand_prof):
    """Compare target vs candidate visual profiles symmetrically (signed deltas = cand - target)."""
    deltas = {}
    for k in ALL_METRIC_KEYS:
        if k in target_prof and k in cand_prof:
            deltas[k] = round(float(cand_prof[k]) - float(target_prof[k]), 4)

    def _s(key, scale):
        return max(0.0, 1.0 - abs(deltas.get(key, 0.0)) / float(scale))

    hairline_score = (
        0.26 * _s('visible_upper_third', 0.35)
        + 0.14 * _s('fh_area', 0.28)
        + 0.12 * _s('fh_taper', 0.45)
        + 0.12 * _s('fh_w_055', 0.55)
        + 0.12 * _s('fh_w_070', 0.55)
        + 0.10 * _s('fh_w_085', 0.55)
        + 0.08 * _s('fh_asym', 0.25)
        + 0.06 * _s('brow_tail_vis', 0.45)
    )
    proportion_guard_score = (
        0.22 * _s('mid_third', 0.12)
        + 0.22 * _s('lower_third', 0.12)
        + 0.16 * _s('intercanthal', 0.09)
        + 0.16 * _s('eye_width', 0.08)
        + 0.10 * _s('face_width_in_eyes', 0.65)
        + 0.14 * _s('eye_to_chin', 0.15)
    )
    soft_tissue_score = (
        0.16 * _s('chin_roundness', 0.09)
        + 0.14 * _s('cheek_fullness', 0.07)
        + 0.16 * _s('mid_cheek_w', 0.16)
        + 0.24 * _s('jaw_width_ipd', 0.15)
        + 0.16 * _s('lower_jaw_w', 0.14)
        + 0.14 * _s('jaw_taper', 0.08)
    )
    feature_prominence_score = (
        0.32 * _s('mouth_w_over_jaw', 0.08)
        + 0.22 * _s('mouth_h_over_face', 0.035)
        + 0.26 * _s('eye_w_over_face', 0.04)
        + 0.20 * _s('eye_h_over_face', 0.025)
    )
    shading_score = (
        0.28 * _s('undereye_luma_gap', 7.0)
        + 0.18 * _s('undereye_a_gap', 5.0)
        + 0.20 * _s('midface_local_contrast', 2.2)
        + 0.18 * _s('nose_bridge_contrast', 8.0)
        + 0.16 * _s('lip_edge_sharpness', 3.0)
    )
    eye_detail_score = (
        0.22 * _s('iris_aperture_ratio', 0.35)
        + 0.20 * _s('upper_lid_iris_cov', 0.18)
        + 0.16 * _s('iris_vert_offset', 0.15)
        + 0.10 * _s('sclera_luma', 45.0)
        + 0.14 * _s('lash_edge_strength', 0.25)
        + 0.10 * _s('eye_area', 0.015)
        + 0.08 * _s('dark_iris_area', 0.012)
    )
    overall = (
        0.26 * hairline_score
        + 0.22 * proportion_guard_score
        + 0.16 * soft_tissue_score
        + 0.14 * shading_score
        + 0.12 * eye_detail_score
        + 0.10 * feature_prominence_score
    )

    guard_ok = bool(
        abs(deltas.get('mid_third', 0.0)) <= 0.045
        and abs(deltas.get('lower_third', 0.0)) <= 0.045
        and abs(deltas.get('intercanthal', 0.0)) <= 0.035
        and abs(deltas.get('eye_width', 0.0)) <= 0.030
        and abs(deltas.get('eye_to_chin', 0.0)) <= 0.055
    )

    tols = [
        ('visible_upper_third', 0.08, '可见上庭'),
        ('fh_area', 0.09, '额露面积'),
        ('fh_taper', 0.18, '发际收窄比'),
        ('fh_w_055', 0.18, '额宽0.55'),
        ('fh_w_070', 0.18, '额宽0.70'),
        ('fh_w_085', 0.18, '额宽0.85'),
        ('chin_roundness', 0.030, '下巴圆度'),
        ('cheek_fullness', 0.025, '面颊饱满度'),
        ('mid_cheek_w', 0.055, '面颊宽度'),
        ('jaw_width_ipd', 0.045, '下颌宽度'),
        ('lower_jaw_w', 0.045, '下颌收窄'),
        ('jaw_taper', 0.025, '下颌收束比'),
        ('mouth_w_over_jaw', 0.030, '嘴颌比例'),
        ('eye_w_over_face', 0.015, '眼脸比例'),
        ('undereye_luma_gap', 2.0, '眼下暗差'),
        ('undereye_a_gap', 1.8, '眼下偏红'),
        ('nose_bridge_contrast', 2.5, '鼻梁对比'),
        ('upper_lid_iris_cov', 0.06, '上睑遮瞳'),
        ('lash_edge_strength', 0.10, '睫毛边缘'),
        ('eye_area', 0.006, '眼裂面积'),
        ('dark_iris_area', 0.005, '黑瞳面积'),
    ]
    diags = []
    for k, tol, label in tols:
        d = deltas.get(k, 0.0)
        if abs(d) > tol:
            diags.append(f'{label}: {d:+.3f}')

    return dict(
        deltas=deltas,
        scores=dict(
            hairline_score=round(float(hairline_score), 4),
            proportion_guard_score=round(float(proportion_guard_score), 4),
            soft_tissue_score=round(float(soft_tissue_score), 4),
            feature_prominence_score=round(float(feature_prominence_score), 4),
            shading_score=round(float(shading_score), 4),
            eye_detail_score=round(float(eye_detail_score), 4),
            overall_visual_score=round(float(overall), 4),
        ),
        proportion_guard_ok=guard_ok,
        diagnostics=diags,
    )


def refine_soft_tissue_live(
    target_rgb,
    init_sliders,
    init_abmx,
    init_ap,
    render_fn,
    apply_abmx_fn,
    headscale=None,
):
    """Bidirectional IPD-normalized jaw, cheek & chin curvature refinement guarded by 3-thirds & 5-eyes."""
    from .vision import image as load_img

    t_prof = extract_visual_profile(target_rgb)
    emb_t = identity.dual_embedding(target_rgb)

    best_s = np.asarray(init_sliders, dtype=np.float32).copy()
    best_ab = {k: np.asarray(v, dtype=np.float32).copy() for k, v in init_abmx.items()}

    def _eval(tag, s_val, ab_val):
        apply_abmx_fn(ab_val)
        p = render_fn(tag, s_val, 0.16)
        rr = load_img(p)
        cp = extract_visual_profile(rr)
        cmp_res = compare_visual_profiles(t_prof, cp)
        ds = identity.dual_similarity(identity.dual_embedding(rr), emb_t) or dict(ensemble=0.0)
        return cp, cmp_res, float(ds['ensemble']), p

    def _contour_err(cmp_r):
        dd = cmp_r['deltas']
        return (
            abs(dd.get('jaw_width_ipd', 0.0)) / 0.040
            + 0.85 * abs(dd.get('lower_jaw_w', 0.0)) / 0.040
            + 0.80 * abs(dd.get('mid_cheek_w', 0.0)) / 0.050
            + 0.65 * abs(dd.get('cheek_fullness', 0.0)) / 0.025
            + 0.60 * abs(dd.get('chin_roundness', 0.0)) / 0.030
            + 0.70 * abs(dd.get('jaw_taper', 0.0)) / 0.025
        )

    def _prom_err(cmp_r):
        dd = cmp_r['deltas']
        return (
            abs(dd.get('mouth_w_over_jaw', 0.0)) / 0.025
            + 0.85 * abs(dd.get('mouth_h_over_face', 0.0)) / 0.010
            + 0.90 * abs(dd.get('eye_w_over_face', 0.0)) / 0.012
            + 0.80 * abs(dd.get('eye_h_over_face', 0.0)) / 0.008
        )

    def _need_prom(dd):
        d_mwj = float(dd.get('mouth_w_over_jaw', 0.0))
        d_mwr = float(dd.get('mouth_w_ipd', 0.0))
        d_mhf = float(dd.get('mouth_h_over_face', 0.0))
        d_mhr = float(dd.get('mouth_h_ipd', 0.0))
        d_ewf = float(dd.get('eye_w_over_face', 0.0))
        d_ewr = float(dd.get('eye_width', 0.0))
        d_ehf = float(dd.get('eye_h_over_face', 0.0))
        d_ehr = float(dd.get('eye_h_ipd', 0.0))
        return bool(
            (abs(d_mwj) > 0.030 and abs(d_mwr) > 0.020 and (d_mwj * d_mwr) > 0.0)
            or (abs(d_mhf) > 0.008 and abs(d_mhr) > 0.012 and (d_mhf * d_mhr) > 0.0)
            or (abs(d_ewf) > 0.015 and abs(d_ewr) > 0.015 and (d_ewf * d_ewr) > 0.0)
            or (abs(d_ehf) > 0.008 and abs(d_ehr) > 0.012 and (d_ehf * d_ehr) > 0.0)
        )

    base_cp, base_cmp, base_ens, _ = _eval('st_base', best_s, best_ab)
    d_base = base_cmp['deltas']
    need_s17 = bool(
        float(best_s[17]) > 0.75
        or (
            float(best_s[17]) > 0.68
            and (
                float(d_base.get('jaw_width_ipd', 0.0)) > 0.030
                or float(d_base.get('mid_cheek_w', 0.0)) > 0.035
                or float(t_prof.get('midface_local_contrast', 5.0)) < 5.5
            )
        )
    )
    need_prom = _need_prom(d_base)
    if (
        abs(d_base.get('jaw_width_ipd', 0.0)) <= 0.035
        and abs(d_base.get('lower_jaw_w', 0.0)) <= 0.035
        and abs(d_base.get('mid_cheek_w', 0.0)) <= 0.045
        and abs(d_base.get('cheek_fullness', 0.0)) <= 0.022
        and abs(d_base.get('chin_roundness', 0.0)) <= 0.028
        and abs(d_base.get('jaw_taper', 0.0)) <= 0.025
        and not need_prom
        and not need_s17
    ):
        return best_s, best_ab, dict(skipped=True, base_cmp=base_cmp, changes=[])

    base_mid = float(base_cp['mid_third'])
    base_low = float(base_cp['lower_third'])
    base_ew = float(base_cp['eye_width'])
    base_ic = float(base_cp['intercanthal'])
    base_etc = float(base_cp['eye_to_chin'])
    base_guard_ok = bool(base_cmp['proportion_guard_ok'])
    best_soft = float(base_cmp['scores']['soft_tissue_score'])
    best_cerr = _contour_err(base_cmp)
    best_ens = base_ens
    best_cmp = base_cmp
    changes = []

    def _guard_ok(cp, cmp_r, ens):
        if ens < base_ens - 0.018:
            return False
        if abs(float(cp['mid_third']) - base_mid) > 0.024:
            return False
        if abs(float(cp['lower_third']) - base_low) > 0.024:
            return False
        if abs(float(cp['eye_width']) - base_ew) > 0.016:
            return False
        if abs(float(cp['intercanthal']) - base_ic) > 0.016:
            return False
        if abs(float(cp['eye_to_chin']) - base_etc) > 0.028:
            return False
        if base_guard_ok and (not cmp_r['proportion_guard_ok']):
            return False
        return True

    def _accept(cp, cmp_r, ens):
        return (
            _guard_ok(cp, cmp_r, ens)
            and _contour_err(cmp_r) < best_cerr - 0.04
            and float(cmp_r['scores']['soft_tissue_score']) > best_soft + 0.004
        )

    def _try_slider(s_idx, deltas, lo=0.06, hi=0.94):
        nonlocal best_s, best_soft, best_cerr, best_ens, best_cmp
        improved = False
        for d_val in deltas:
            cand_s = best_s.copy()
            cand_s[s_idx] = float(np.clip(best_s[s_idx] + d_val, lo, hi))
            if abs(cand_s[s_idx] - best_s[s_idx]) < 1e-3:
                continue
            cp, cmp_r, ens, _ = _eval(f'st_s{s_idx}_{d_val:+.2f}', cand_s, best_ab)
            if _accept(cp, cmp_r, ens):
                best_s = cand_s
                best_soft = float(cmp_r['scores']['soft_tissue_score'])
                best_cerr = _contour_err(cmp_r)
                best_ens = ens
                best_cmp = cmp_r
                changes.append(f's{s_idx}={cand_s[s_idx]:.3f}')
                improved = True
                break
        return improved

    def _try_abmx_x(bones, deltas, lo=0.84, hi=1.16, label='CheekLowX'):
        nonlocal best_ab, best_soft, best_cerr, best_ens, best_cmp
        improved = False
        for dx in deltas:
            cand_ab = {k: v.copy() for k, v in best_ab.items()}
            moved = False
            for bn in bones:
                vec = cand_ab.get(bn, np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], np.float32)).copy()
                nv = float(np.clip(vec[0] + dx, lo, hi))
                if abs(nv - vec[0]) > 1e-4:
                    moved = True
                vec[0] = nv
                cand_ab[bn] = vec
            if not moved:
                continue
            cp, cmp_r, ens, _ = _eval(f'st_{label}_{dx:+.2f}', best_s, cand_ab)
            if _accept(cp, cmp_r, ens):
                best_ab = cand_ab
                best_soft = float(cmp_r['scores']['soft_tissue_score'])
                best_cerr = _contour_err(cmp_r)
                best_ens = ens
                best_cmp = cmp_r
                changes.append(f'{label}={cand_ab[bones[0]][0]:.3f}')
                improved = True
                break
        return improved

    # 1. ssFaceLowW (s04): primary jaw & lower-face width lever
    d_jaw = float(best_cmp['deltas'].get('jaw_width_ipd', 0.0))
    d_ck = float(best_cmp['deltas'].get('mid_cheek_w', 0.0))
    s04_steps = (-0.14, -0.26, 0.12) if d_jaw > 0 else (0.14, 0.26, -0.12)
    _try_slider(4, s04_steps)

    # 2. ssCheekLowY (s13): lower cheek height/fullness vs jaw width
    d_jaw = float(best_cmp['deltas'].get('jaw_width_ipd', 0.0))
    d_ck = float(best_cmp['deltas'].get('mid_cheek_w', 0.0))
    s13_steps = (-0.14, -0.26, 0.12) if (d_jaw + d_ck) > 0 else (0.14, 0.26, -0.12)
    _try_slider(13, s13_steps)

    # 3. ABMX cf_J_CheekLow_L/R [0]: 3D lower cheek width
    d_jaw = float(best_cmp['deltas'].get('jaw_width_ipd', 0.0))
    d_ck = float(best_cmp['deltas'].get('mid_cheek_w', 0.0))
    ck_steps = (-0.08, -0.15, 0.07) if (d_jaw + d_ck) > 0 else (0.08, 0.15, -0.07)
    _try_abmx_x(('cf_J_CheekLow_L', 'cf_J_CheekLow_R'), ck_steps, lo=0.84, hi=1.16, label='CheekLowX')

    # 4. ssCheekLowW (s15): direct lower cheek width
    d_jaw = float(best_cmp['deltas'].get('jaw_width_ipd', 0.0))
    s15_steps = (-0.18, 0.18) if d_jaw > 0 else (0.18, -0.18)
    _try_slider(15, s15_steps)

    # 5. ssChinW (s05): chin & lower-jaw width
    d_jaw = float(best_cmp['deltas'].get('jaw_width_ipd', 0.0))
    d_lj = float(best_cmp['deltas'].get('lower_jaw_w', 0.0))
    s05_steps = (-0.16, -0.26) if (d_jaw + d_lj) > 0 else (0.16, 0.26)
    _try_slider(5, s05_steps)

    # 6. ssCheekUpW (s18): upper/mid cheek width when still off
    d_ck = float(best_cmp['deltas'].get('mid_cheek_w', 0.0))
    if abs(d_ck) > 0.035:
        s18_steps = (-0.16, 0.16) if d_ck > 0 else (0.16, -0.16)
        _try_slider(18, s18_steps)

    # 7. ssChinTipW (s10) + cf_J_ChinTip_s [0, 1] curvature
    d_cr = float(best_cmp['deltas'].get('chin_roundness', 0.0))
    d_lj = float(best_cmp['deltas'].get('lower_jaw_w', 0.0))
    if abs(d_cr) > 0.028 or abs(d_lj) > 0.035:
        s10_steps = (-0.16, 0.16) if (d_cr + d_lj) > 0 else (0.16, -0.16)
        _try_slider(10, s10_steps)
        if abs(best_cmp['deltas'].get('chin_roundness', 0.0)) > 0.028:
            ctip_pairs = ((0.06, -0.05), (-0.06, 0.05)) if float(best_cmp['deltas']['chin_roundness']) < 0 else ((-0.06, 0.05), (0.06, -0.05))
            for dx, dy in ctip_pairs:
                cand_ab = {k: v.copy() for k, v in best_ab.items()}
                vec = cand_ab.get('cf_J_ChinTip_s', np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], np.float32)).copy()
                vec[0] = float(np.clip(vec[0] + dx, 0.90, 1.12))
                vec[1] = float(np.clip(vec[1] + dy, 0.90, 1.12))
                cand_ab['cf_J_ChinTip_s'] = vec
                cp, cmp_r, ens, _ = _eval(f'st_ctip_{dx:+.2f}_{dy:+.2f}', best_s, cand_ab)
                if _accept(cp, cmp_r, ens):
                    best_ab = cand_ab
                    best_soft = float(cmp_r['scores']['soft_tissue_score'])
                    best_cerr = _contour_err(cmp_r)
                    best_ens = ens
                    best_cmp = cmp_r
                    changes.append(f'ChinTip=({vec[0]:.3f},{vec[1]:.3f})')
                    break

    # 8. Half-step polish pass if jaw width still differs noticeably
    if abs(float(best_cmp['deltas'].get('jaw_width_ipd', 0.0))) > 0.030:
        d_jaw = float(best_cmp['deltas'].get('jaw_width_ipd', 0.0))
        _try_slider(4, (-0.08, 0.08) if d_jaw > 0 else (0.08, -0.08))
        _try_slider(13, (-0.08, 0.08) if float(best_cmp['deltas'].get('jaw_width_ipd', 0.0)) > 0 else (0.08, -0.08))
        _try_abmx_x(('cf_J_CheekLow_L', 'cf_J_CheekLow_R'), (-0.05, 0.05) if float(best_cmp['deltas'].get('jaw_width_ipd', 0.0)) > 0 else (0.05, -0.05), lo=0.84, hi=1.16, label='CheekLowX')

    # 8b. Photo-conditioned s17 (ssCheekUpZ) 3D cheek-puff convergence (preserves mature sculpted cheekbones)
    if (
        float(best_s[17]) > 0.75
        or (
            float(best_s[17]) > 0.68
            and (
                float(d_base.get('jaw_width_ipd', 0.0)) > 0.030
                or float(d_base.get('mid_cheek_w', 0.0)) > 0.035
                or float(t_prof.get('midface_local_contrast', 5.0)) < 5.5
            )
        )
    ):
        for target_17 in (
            max(0.48, min(float(best_s[17]) - 0.22, 0.58)),
            max(0.52, min(float(best_s[17]) - 0.12, 0.66)),
        ):
            cand_s = best_s.copy()
            cand_s[17] = target_17
            if abs(cand_s[17] - float(best_s[17])) <= 0.02:
                continue
            cp, cmp_r, ens, _ = _eval(f'st_s17_{target_17:.2f}', cand_s, best_ab)
            if _guard_ok(cp, cmp_r, ens) and _contour_err(cmp_r) <= best_cerr + 0.08:
                best_s = cand_s
                best_soft = float(cmp_r['scores']['soft_tissue_score'])
                best_cerr = _contour_err(cmp_r)
                best_ens = ens
                best_cmp = cmp_r
                changes.append(f's17={cand_s[17]:.3f}')
                break

    # 9. Secondary bidirectional feature-to-face polish (ONLY if raw feature also differs in the same direction)
    best_perr = _prom_err(best_cmp)
    best_p_score = float(best_cmp['scores']['feature_prominence_score'])

    def _accept_prom(cp, cmp_r, ens):
        return (
            ens >= max(base_ens - 0.012, best_ens - 0.008)
            and _guard_ok(cp, cmp_r, ens)
            and _contour_err(cmp_r) <= best_cerr + 0.08
            and _prom_err(cmp_r) < best_perr - 0.08
            and float(cmp_r['scores']['feature_prominence_score']) > best_p_score + 0.006
        )

    def _try_prom_slider(s_idx, deltas, lo=0.08, hi=0.92):
        nonlocal best_s, best_soft, best_cerr, best_ens, best_cmp, best_perr, best_p_score
        for d_val in deltas:
            cand_s = best_s.copy()
            cand_s[s_idx] = float(np.clip(best_s[s_idx] + d_val, lo, hi))
            if abs(cand_s[s_idx] - best_s[s_idx]) < 1e-3:
                continue
            cp, cmp_r, ens, _ = _eval(f'st_p_s{s_idx}_{d_val:+.2f}', cand_s, best_ab)
            if _accept_prom(cp, cmp_r, ens):
                best_s = cand_s
                best_soft = float(cmp_r['scores']['soft_tissue_score'])
                best_cerr = _contour_err(cmp_r)
                best_ens = ens
                best_cmp = cmp_r
                best_perr = _prom_err(cmp_r)
                best_p_score = float(cmp_r['scores']['feature_prominence_score'])
                changes.append(f's{s_idx}={cand_s[s_idx]:.3f}')
                return True
        return False

    dd_p = best_cmp['deltas']
    d_mwj = float(dd_p.get('mouth_w_over_jaw', 0.0))
    d_mwr = float(dd_p.get('mouth_w_ipd', 0.0))
    if abs(d_mwj) > 0.030 and abs(d_mwr) > 0.020 and (d_mwj * d_mwr) > 0.0:
        _try_prom_slider(48, (0.07, 0.12) if d_mwj < 0 else (-0.07, -0.12))

    dd_p = best_cmp['deltas']
    d_mhf = float(dd_p.get('mouth_h_over_face', 0.0))
    d_mhr = float(dd_p.get('mouth_h_ipd', 0.0))
    if abs(d_mhf) > 0.008 and abs(d_mhr) > 0.012 and (d_mhf * d_mhr) > 0.0:
        _try_prom_slider(49, (0.08, 0.14) if d_mhf < 0 else (-0.08, -0.14))

    dd_p = best_cmp['deltas']
    d_ewf = float(dd_p.get('eye_w_over_face', 0.0))
    d_ewr = float(dd_p.get('eye_width', 0.0))
    if abs(d_ewf) > 0.015 and abs(d_ewr) > 0.015 and (d_ewf * d_ewr) > 0.0:
        _try_prom_slider(22, (0.06, 0.10) if d_ewf < 0 else (-0.06, -0.10))

    dd_p = best_cmp['deltas']
    d_ehf = float(dd_p.get('eye_h_over_face', 0.0))
    d_ehr = float(dd_p.get('eye_h_ipd', 0.0))
    if abs(d_ehf) > 0.008 and abs(d_ehr) > 0.012 and (d_ehf * d_ehr) > 0.0:
        _try_prom_slider(23, (0.06, 0.12) if d_ehf < 0 else (-0.06, -0.12))

    dd_p = best_cmp['deltas']
    d_ewf = float(dd_p.get('eye_w_over_face', 0.0))
    d_ewr = float(dd_p.get('eye_width', 0.0))
    d_ehr = float(dd_p.get('eye_h_ipd', 0.0))
    if abs(d_ewr) > 0.018 and abs(d_ehr) > 0.014 and (d_ewr * d_ehr) > 0.0 and (d_ewf * d_ewr) > 0.0:
        d_es = 0.025 if d_ewr < 0 else -0.025
        cand_ab = {k: v.copy() for k, v in best_ab.items()}
        for bn in ('cf_J_Eye_s_L', 'cf_J_Eye_s_R'):
            vec = cand_ab.get(bn, np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], np.float32)).copy()
            vec[:3] = np.clip(vec[:3] * (1.0 + d_es), 0.95, 1.05)
            cand_ab[bn] = vec
        cp, cmp_r, ens, _ = _eval(f'st_p_eyes_{d_es:+.2f}', best_s, cand_ab)
        if _accept_prom(cp, cmp_r, ens):
            best_ab = cand_ab
            best_soft = float(cmp_r['scores']['soft_tissue_score'])
            best_cerr = _contour_err(cmp_r)
            best_ens = ens
            best_cmp = cmp_r
            best_perr = _prom_err(cmp_r)
            best_p_score = float(cmp_r['scores']['feature_prominence_score'])
            changes.append(f'EyeScale={cand_ab["cf_J_Eye_s_L"][0]:.3f}')

    apply_abmx_fn(best_ab)
    return best_s, best_ab, dict(skipped=False, base_cmp=base_cmp, final_cmp=best_cmp, changes=changes)
