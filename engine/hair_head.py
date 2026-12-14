"""V3 Stage B2: Head Proportion (headscale), Hair Segmentation, Local DB Ranking & Live Hair Framing."""
import json
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from . import identity, appearance, face_overlay
from .vision import detectors, image

# HS2 512x512 camera iris coordinates calibrated directly from live Maker captures
HS2_EYE_L = (206.5, 240.4)
HS2_EYE_R = (306.0, 240.4)

_FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
    148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]
_LEFT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
_RIGHT_BROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]


def align_to_hs2_frame(rgb, size=512):
    """Warp portrait into exact HS2 512x512 eye frame while masking letterbox & out-of-frame borders."""
    res = detectors()[1].process(rgb).multi_face_landmarks or []
    if not res:
        raise ValueError('无法对齐头部：未检测到人脸')
    h, w = rgb.shape[:2]
    # Detect solid black/white letterbox bars on raw image so they never masquerade as hair/bg
    row_std = rgb.astype(np.float32).std(axis=(1, 2))
    col_std = rgb.astype(np.float32).std(axis=(0, 2))
    valid_src = np.ones((h, w), dtype=np.uint8)
    valid_src[row_std < 3.5, :] = 0
    valid_src[:, col_std < 3.5] = 0

    pts = np.array([(lm.x * w, lm.y * h) for lm in res[0].landmark], dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(
        np.array([pts[468], pts[473]], dtype=np.float32),
        np.array([HS2_EYE_L, HS2_EYE_R], dtype=np.float32),
    )
    warped = cv2.warpAffine(rgb, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128, 128))
    valid_mask = cv2.warpAffine(valid_src, M, (size, size), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    pts_w = cv2.transform(pts.reshape(1, -1, 2), M).reshape(-1, 2)
    return warped, pts_w, valid_mask


def _face_anatomy_masks(pts_w, h=512, w=512):
    """Build face oval, eyebrow exclusion, and neck masks in 512x512 aligned frame."""
    oval_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(oval_mask, [np.round(pts_w[_FACE_OVAL]).astype(np.int32)], 1)
    brow_exclude = np.zeros((h, w), dtype=np.uint8)
    for b_idx in (_LEFT_BROW, _RIGHT_BROW):
        bpoly = np.round(pts_w[b_idx]).astype(np.int32)
        cv2.fillPoly(brow_exclude, [bpoly], 1)
    brow_exclude = cv2.dilate(brow_exclude, np.ones((7, 7), np.uint8)) > 0
    chin_y = float(pts_w[152, 1])
    neck_box = (
        (np.arange(h)[:, None] > chin_y - 22)
        & (np.arange(w)[None, :] > pts_w[172, 0] - 8)
        & (np.arange(w)[None, :] < pts_w[397, 0] + 8)
    )
    return oval_mask, brow_exclude, neck_box


def _sample_cheek_lab(lab, pts_w, valid_mask):
    h, w = lab.shape[:2]
    skin_pts = np.array([pts_w[116], pts_w[117], pts_w[118], pts_w[345], pts_w[346], pts_w[347], pts_w[6]], dtype=np.int32)
    skin_vals = []
    for sx, sy in skin_pts:
        if 4 <= sx < w - 4 and 4 <= sy < h - 4 and valid_mask[sy, sx]:
            skin_vals.append(lab[sy - 3:sy + 4, sx - 3:sx + 4].reshape(-1, 3))
    return np.median(np.vstack(skin_vals), axis=0) if skin_vals else np.array([180.0, 134.0, 142.0], np.float32)


def _segment_hair_mask(warped_rgb, pts_w, valid_mask, lab=None, skin_lab=None, oval_mask=None, brow_exclude=None, neck_box=None):
    """Segment photo hair mask cleanly across arbitrary backgrounds while isolating wispy bangs."""
    h, w = warped_rgb.shape[:2]
    if lab is None:
        lab = cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    if skin_lab is None:
        skin_lab = _sample_cheek_lab(lab, pts_w, valid_mask)
    if oval_mask is None or brow_exclude is None or neck_box is None:
        oval_mask, brow_exclude, neck_box = _face_anatomy_masks(pts_w, h=h, w=w)

    # Sample true background strictly from upper-left & upper-right valid corners (avoid hair at cheek height!)
    v_rows = np.where(valid_mask.any(axis=1))[0]
    v_cols = np.where(valid_mask.any(axis=0))[0]
    y_top = int(v_rows.min()) if len(v_rows) else 0
    xl_v = int(v_cols.min()) if len(v_cols) else 0
    xr_v = int(v_cols.max()) if len(v_cols) else w - 1
    bg_roi = np.zeros((h, w), dtype=bool)
    bg_roi[y_top:min(h, y_top + 55), xl_v:min(w, xl_v + 42)] = True
    bg_roi[y_top:min(h, y_top + 55), max(0, xr_v - 42):xr_v + 1] = True
    bg_roi &= valid_mask
    bg_px = lab[bg_roi]
    if len(bg_px) < 20:
        bg_px = lab[valid_mask & ((np.arange(w)[None, :] < xl_v + 24) | (np.arange(w)[None, :] > xr_v - 24))]
    bg_med = np.median(bg_px, axis=0) if len(bg_px) else np.array([130.0, 128.0, 128.0], np.float32)
    diff_bg = np.linalg.norm(lab - bg_med[None, None, :], axis=2)

    chin_y = float(pts_w[152, 1])
    diff_skin = np.linalg.norm(lab - skin_lab[None, None, :], axis=2)

    outside_face = (oval_mask == 0) & valid_mask
    upper_bg_not_cloth = np.zeros((h, w), dtype=bool)
    upper_bg_not_cloth[:min(h, int(chin_y + 72)), :] = True
    hair_outer = outside_face & upper_bg_not_cloth & (~neck_box) & (diff_bg > 18.0) & (diff_skin > 18.0)

    # Inside forehead: true dark hair strands (exclude soft facial shading)
    forehead_zone = valid_mask & (oval_mask > 0) & (np.arange(h)[:, None] < HS2_EYE_L[1] - 16) & (~brow_exclude)
    bangs_mask = forehead_zone & (lab[..., 0] < skin_lab[0] - 32.0)

    mask = hair_outer | bangs_mask
    u8 = cv2.morphologyEx((mask.astype(np.uint8) * 255), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
    clean = np.zeros((h, w), dtype=bool)
    for lbl in range(1, num):
        area = stats[lbl, cv2.CC_STAT_AREA]
        y0_c = stats[lbl, cv2.CC_STAT_TOP]
        x0_c = stats[lbl, cv2.CC_STAT_LEFT]
        x1_c = x0_c + stats[lbl, cv2.CC_STAT_WIDTH]
        if area >= 220 and y0_c < 295 and x1_c > 110 and x0_c < 402:
            clean |= (labels == lbl)
    return clean & valid_mask


def _brow_visibility_and_density(warped_rgb, lab, pts_w, valid_mask, skin_lab, oval_mask, brow_exclude, hair_mask):
    """Measure eyebrow open-skin visibility [L, R] and continuous forehead bang density [L, M, R]."""
    h, w = warped_rgb.shape[:2]
    skin_l = float(skin_lab[0])
    fh_zone = valid_mask & (oval_mask > 0) & (np.arange(h)[:, None] < HS2_EYE_L[1] - 16) & (~brow_exclude)
    soft_hair = np.clip((skin_l - lab[..., 0] - 12.0) / 95.0, 0.0, 1.0) * fh_zone
    fh_density = [
        round(float(soft_hair[130:215, 175:229].mean()), 4),
        round(float(soft_hair[130:215, 229:283].mean()), 4),
        round(float(soft_hair[130:215, 283:337].mean()), 4),
    ]

    brow_vis = []
    for b_idx in (_LEFT_BROW, _RIGHT_BROW):
        bpts = pts_w[b_idx]
        bx0 = max(0, int(np.floor(bpts[:, 0].min())) - 4)
        bx1 = min(w, int(np.ceil(bpts[:, 0].max())) + 4)
        by0 = max(0, int(np.floor(bpts[:, 1].min())) - 6)
        by1 = min(h, int(np.ceil(bpts[:, 1].max())) + 4)
        if bx1 <= bx0 or by1 <= by0:
            brow_vis.append(0.8)
            continue
        vm = valid_mask[by0:by1, bx0:bx1]
        if not np.any(vm):
            brow_vis.append(0.8)
            continue
        open_skin = lab[by0:by1, bx0:bx1, 0][vm] > (skin_l - 58.0)
        brow_vis.append(round(float(open_skin.mean()), 4))

    return fh_density, brow_vis


def extract_head_hair_profile(target_rgb):
    """Extract target hair contour, cranium ratio, true hairline, 3-band forehead widths, color & gloss."""
    from . import visual_audit

    warped, pts_w, valid_mask = align_to_hs2_frame(target_rgb, size=512)
    lab = cv2.cvtColor(warped, cv2.COLOR_RGB2LAB).astype(np.float32)
    skin_lab = _sample_cheek_lab(lab, pts_w, valid_mask)
    oval_mask, brow_exclude, neck_box = _face_anatomy_masks(pts_w, h=512, w=512)
    hair_mask = _segment_hair_mask(warped, pts_w, valid_mask, lab=lab, skin_lab=skin_lab, oval_mask=oval_mask, brow_exclude=brow_exclude, neck_box=neck_box)
    vp = visual_audit.extract_visual_profile(
        target_rgb,
        align_cache=(warped, pts_w, valid_mask, lab, skin_lab, oval_mask, brow_exclude, neck_box, hair_mask),
    )

    chin_y = float(pts_w[152, 1])
    forehead_y = float(pts_w[10, 1])
    eye_y = 0.5 * (float(pts_w[468, 1]) + float(pts_w[473, 1]))
    face_h = max(40.0, chin_y - forehead_y)
    jaw_w = max(40.0, float(pts_w[454, 0] - pts_w[234, 0]))

    ys, xs = np.where(hair_mask)
    crown_top_y = int(ys.min()) if len(ys) else int(forehead_y - 35)
    cranium_ratio = (eye_y - crown_top_y) / face_h

    row_band = hair_mask[int(eye_y - 35):int(eye_y + 45), :]
    _, rx = np.where(row_band)
    hair_w = float(rx.max() - rx.min()) if len(rx) > 10 else jaw_w * 1.15
    head_face_width_ratio = hair_w / jaw_w

    forehead_occ = [
        round(float(hair_mask[130:215, 175:229].mean()), 4),
        round(float(hair_mask[130:215, 229:283].mean()), 4),
        round(float(hair_mask[130:215, 283:337].mean()), 4),
    ]
    cheek_wrap = [
        round(float(hair_mask[215:355, 130:190].mean()), 4),
        round(float(hair_mask[215:355, 322:382].mean()), 4),
    ]
    fh_density, brow_vis = _brow_visibility_and_density(warped, lab, pts_w, valid_mask, skin_lab, oval_mask, brow_exclude, hair_mask)
    jaw_band_occ = float((hair_mask[250:360, :] & (oval_mask[250:360, :] == 0)).mean())
    below_chin_occ = float((hair_mask[370:490, :] & (~neck_box[370:490, :])).mean())
    lower_occ = [round(jaw_band_occ, 4), round(below_chin_occ, 4)]

    # Measure high-frequency horizontal dither/straw noise in outer hair boundary (temple to shoulders)
    gray = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY).astype(np.float32)
    dx_hf = np.abs(gray[:, 1:] - gray[:, :-1])
    low_m = hair_mask[:, :-1] & (oval_mask[:, :-1] == 0) & (np.arange(512)[:, None] >= 120)
    dither_noise = float(dx_hf[low_m].mean()) if np.any(low_m) else 0.0

    # Sample hair RGB & specular sheen estimate from crown band
    crown_px = warped[hair_mask & (np.arange(512)[:, None] < eye_y + 30)]
    if len(crown_px) < 40:
        crown_px = warped[hair_mask]
    if len(crown_px) >= 16:
        luma = crown_px @ np.array([0.299, 0.587, 0.114], np.float32)
        mid_px = crown_px[(luma >= np.percentile(luma, 25)) & (luma <= np.percentile(luma, 72))]
        if len(mid_px) < 8:
            mid_px = crown_px
        hair_rgb = np.median(mid_px, axis=0).astype(np.float32)
        gloss_est = float(np.clip((np.percentile(luma, 92) - np.percentile(luma, 45)) / 240.0, 0.16, 0.34))
    else:
        hair_rgb = np.array([28.0, 24.0, 22.0], np.float32)
        gloss_est = 0.24

    hair_luma = float(hair_rgb @ np.array([0.299, 0.587, 0.114], np.float32))
    scale_hc = 0.36 if hair_luma < 65.0 else 0.62
    hair_c01 = [round(float(np.clip(x / 255.0 * scale_hc, 0.015, 0.88)), 4) for x in hair_rgb] + [1.0]

    sil32 = (cv2.resize(hair_mask.astype(np.uint8) * 255, (32, 32), interpolation=cv2.INTER_AREA) > 64).astype(np.uint8)
    ex0 = max(0, int(pts_w[33, 0] - 4))
    ex1 = min(512, int(pts_w[263, 0] + 5))
    ey0 = max(0, int(eye_y - 24))
    ey1 = min(512, int(eye_y + 12))
    eye_occ = round(float(hair_mask[ey0:ey1, ex0:ex1].mean()), 4)
    return dict(
        warped_rgb=warped,
        hair_mask=hair_mask,
        silhouette_32=sil32,
        eye_occ=eye_occ,
        cranium_ratio=round(float(cranium_ratio), 4),
        head_face_width_ratio=round(float(head_face_width_ratio), 4),
        crown_top_y=crown_top_y,
        forehead_occ=forehead_occ,
        forehead_density=fh_density,
        brow_vis=brow_vis,
        cheek_wrap=cheek_wrap,
        lower_occ=lower_occ,
        dither_noise=round(dither_noise, 2),
        hair_rgb=[round(float(x), 1) for x in hair_rgb],
        hair_color_01=hair_c01,
        hair_smoothness_init=round(gloss_est, 3),
        crown_cropped=bool(vp['crown_cropped']),
        visible_upper_third=float(vp['visible_upper_third']),
        fh_widths=[float(vp['fh_w_055']), float(vp['fh_w_070']), float(vp['fh_w_085'])],
        fh_asym=float(vp['fh_asym']),
        brow_tail_vis=float(vp['brow_tail_vis']),
        cheek_hair_occ=float(vp.get('cheek_hair_occ', 0.0)),
        visual_profile=vp,
    )


def rank_hair_parts(profile, db_path, top_back=10, top_front=12, top_side=5):
    """Rank clean HairDB back/front/side items using density-aware, neck-adjacent & brow-visibility-aware scoring."""
    db = json.loads(Path(db_path).read_text(encoding='utf8'))
    t_sil = profile['silhouette_32'].astype(bool)
    t_fd = np.array(profile.get('forehead_density', profile['forehead_occ']), dtype=np.float32)
    t_bvis = np.array(profile.get('brow_vis', [0.75, 0.75]), dtype=np.float32)
    t_cw = np.array(profile['cheek_wrap'], dtype=np.float32)
    t_low = np.array(profile.get('lower_occ', [0.22, 0.14]), dtype=np.float32)
    t_crown = float(profile['crown_top_y'])

    def _iou(a, b):
        inter = float(np.logical_and(a, b).sum())
        uni = float(np.logical_or(a, b).sum())
        return inter / max(uni, 1.0)

    def _neck_side(s):
        return float(0.5 * (s[20:26, 9:13].mean() + s[20:26, 19:23].mean()))

    t_ns = _neck_side(t_sil)

    ranked = {}
    for slot, top_k in (('front', top_front), ('back', top_back), ('side', top_side)):
        scored = []
        for ent in db['parts'].get(slot, []):
            sil = np.array(ent['silhouette_32'], dtype=bool)
            if slot == 'front':
                iou_bangs = _iou(t_sil[6:15, 8:24], sil[6:15, 8:24])
                ent_fd = np.array(ent['forehead_occ'], np.float32) * 0.85
                fd_dist = float(np.mean(np.abs(ent_fd - t_fd)))
                est_bvis = np.array([
                    1.0 - float(sil[12:15, 10:15].mean()) * 0.90,
                    1.0 - float(sil[12:15, 17:22].mean()) * 0.90,
                ], dtype=np.float32)
                brow_dist = float(np.mean(np.abs(est_bvis - t_bvis)))
                center_dist = abs(float(ent_fd[1]) - float(t_fd[1]))
                score = (
                    0.34 * (1.0 - min(fd_dist * 1.8, 1.0))
                    + 0.34 * (1.0 - min(brow_dist * 1.6, 1.0))
                    + 0.20 * iou_bangs
                    + 0.12 * (1.0 - min(center_dist * 2.0, 1.0))
                )
            elif slot == 'side':
                iou_side = _iou(t_sil[12:26, :], sil[12:26, :])
                cw_dist = float(np.mean(np.abs(np.array(ent['cheek_wrap'], np.float32) - t_cw)))
                score = 0.60 * iou_side + 0.40 * (1.0 - min(cw_dist * 2.2, 1.0))
            else:
                iou_upper = _iou(t_sil[2:20, :], sil[2:20, :])
                iou_cheek = _iou(t_sil[14:24, :], sil[14:24, :])
                cw_dist = float(np.mean(np.abs(np.array(ent['cheek_wrap'], np.float32) - t_cw)))
                ns = _neck_side(sil)
                ns_dist = abs(ns - t_ns)
                if t_ns >= 0.30 and ns < 0.22:
                    ns_dist += 0.35
                jaw_proxy = float(sil[15:23, :].mean())
                low_proxy = float(sil[23:31, :].mean())
                len_dist = abs(jaw_proxy - t_low[0]) + 0.8 * abs(low_proxy - t_low[1])
                cr_pen = abs(float(ent['crown_top_y']) - t_crown) / 80.0
                score = (
                    0.28 * iou_upper
                    + 0.22 * iou_cheek
                    + 0.20 * (1.0 - min(ns_dist * 1.6, 1.0))
                    + 0.14 * (1.0 - min(cw_dist * 2.0, 1.0))
                    + 0.10 * (1.0 - min(len_dist * 1.5, 1.0))
                    + 0.06 * (1.0 - min(cr_pen, 1.0))
                )
            scored.append((float(score), ent['id'], ent['name']))
        scored.sort(reverse=True)
        ranked[slot] = scored[:top_k]
    return ranked


def _hair_combo_score(target_prof, cand_rgb, emb_t):
    """Score hair + head proportion match combining identity, eye clarity, density & brow/neck-side visibility."""
    emb_c = identity.dual_embedding(cand_rgb)
    ds = identity.dual_similarity(emb_c, emb_t)
    reg = identity.regional_scores(target_prof['warped_rgb'], cand_rgb)
    if ds is None:
        return -10.0, dict(ensemble=0.0, arcface=0.0, sface=0.0), 0.0, 0.0
    eye_reg = float(reg.get('eyes', 0.0)) if reg else 0.0
    try:
        cp = extract_head_hair_profile(cand_rgb)
        t_s = target_prof['silhouette_32'].astype(bool)
        c_s = cp['silhouette_32'].astype(bool)
        iou = float(np.logical_and(t_s, c_s).sum() / max(np.logical_or(t_s, c_s).sum(), 1))
        fd_err = float(np.mean(np.abs(np.array(cp['forehead_density']) - np.array(target_prof['forehead_density']))))
        cw_err = float(np.mean(np.abs(np.array(cp['cheek_wrap']) - np.array(target_prof['cheek_wrap']))))
        fh_match = 1.0 - min(1.0, 0.60 * fd_err + 0.40 * cw_err)
        brow_err = float(np.mean(np.abs(np.array(cp['brow_vis']) - np.array(target_prof['brow_vis']))))
        brow_match = 1.0 - min(1.0, brow_err * 1.4)
        dither_pen = max(0.0, float(cp['dither_noise']) - float(target_prof.get('dither_noise', 8.0)) - 1.0) / 10.0
        k_close = np.ones((11, 11), np.uint8)
        t_hm = cv2.morphologyEx(target_prof['hair_mask'].astype(np.uint8), cv2.MORPH_CLOSE, k_close)[75:445] > 0
        c_hm = cv2.morphologyEx(cp['hair_mask'].astype(np.uint8), cv2.MORPH_CLOSE, k_close)[75:445] > 0
        side_x = (np.arange(512) < 185) | (np.arange(512) > 327)
        t_thr = max(168.0, float(np.mean(target_prof['hair_rgb'])) + 115.0)
        c_thr = max(168.0, float(np.mean(cp['hair_rgb'])) + 115.0)
        t_dots = int((t_hm & side_x[None, :] & (target_prof['warped_rgb'][75:445].min(axis=2) > t_thr)).sum())
        c_dots = int((c_hm & side_x[None, :] & (cp['warped_rgb'][75:445].min(axis=2) > c_thr)).sum())
        tie_dot_pen = (0.08 if c_dots >= 15 else 0.06) if (t_dots < 2 and c_dots >= 2) else 0.0
        low_pen = float(np.mean(np.abs(np.array(cp['lower_occ']) - np.array(target_prof['lower_occ']))))
        t_ns = float(0.5 * (t_s[20:26, 9:13].mean() + t_s[20:26, 19:23].mean()))
        c_ns = float(0.5 * (c_s[20:26, 9:13].mean() + c_s[20:26, 19:23].mean()))
        neck_gap_pen = abs(c_ns - t_ns) + (0.28 if (t_ns >= 0.30 and c_ns < 0.22) else 0.0)
        col_diff = float(np.linalg.norm(np.array(cp['hair_rgb'], np.float32) - np.array(target_prof['hair_rgb'], np.float32)))
        hair_col_match = 1.0 - min(1.0, col_diff / 85.0)
        eye_occ_pen = max(0.0, float(cp.get('eye_occ', 0.0)) - float(target_prof.get('eye_occ', 0.0)) - 0.025)
        t_fo = target_prof.get('forehead_occ', [0.5, 0.5, 0.5])
        c_fo = cp.get('forehead_occ', [0.5, 0.5, 0.5])
        t_fo_mid = float(t_fo[1])
        c_fo_mid = float(c_fo[1])
        center_occ_pen = 0.42 * max(0.0, abs(c_fo_mid - t_fo_mid) - 0.18)
        cheek_clip_pen = 0.60 * max(0.0, float(cp.get('cheek_hair_occ', 0.0)) - float(target_prof.get('cheek_hair_occ', 0.0)) - 0.03)
        t_cw = target_prof.get('cheek_wrap', [0.4, 0.4])
        c_cw = cp.get('cheek_wrap', [0.4, 0.4])
        t_fa = float(target_prof.get('fh_asym', 0.0))
        c_fa = float(cp.get('fh_asym', 0.0))
        asym_pen = (
            0.30 * max(0.0, abs(c_fa - t_fa) - 0.09)
            + 0.28 * max(0.0, abs((float(c_fo[0]) - float(c_fo[2])) - (float(t_fo[0]) - float(t_fo[2]))) - 0.14)
            + 0.14 * max(0.0, abs((float(c_cw[0]) - float(c_cw[1])) - (float(t_cw[0]) - float(t_cw[1]))) - 0.14)
        )
        t_upper = float(target_prof.get('visible_upper_third', 0.80))
        c_upper = float(cp.get('visible_upper_third', 0.80))
        hairline_h_match = 1.0 - min(1.0, abs(c_upper - t_upper) / 0.35)
        t_fhw = np.array(target_prof.get('fh_widths', [1.0, 0.9, 0.7]), dtype=np.float32)
        c_fhw = np.array(cp.get('fh_widths', [1.0, 0.9, 0.7]), dtype=np.float32)
        fh_width_match = 1.0 - min(1.0, float(np.mean(np.abs(c_fhw - t_fhw))) / 0.55)
        t_bt = float(target_prof.get('brow_tail_vis', 0.75))
        c_bt = float(cp.get('brow_tail_vis', 0.75))
        btail_match = 1.0 - min(1.0, abs(c_bt - t_bt) / 0.45)
    except ValueError:
        iou, fh_match, brow_match, hair_col_match, dither_pen, tie_dot_pen, low_pen, neck_gap_pen, eye_occ_pen, center_occ_pen, cheek_clip_pen, asym_pen = 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.2, 0.2, 0.05, 0.0, 0.0, 0.0
        hairline_h_match, fh_width_match, btail_match = 0.0, 0.0, 0.0
    obj = (
        0.22 * float(ds['ensemble'])
        + 0.08 * eye_reg
        + 0.12 * iou
        + 0.08 * fh_match
        + 0.06 * brow_match
        + 0.06 * hair_col_match
        + 0.16 * hairline_h_match
        + 0.16 * fh_width_match
        + 0.06 * btail_match
        - 0.14 * neck_gap_pen
        - 0.18 * dither_pen
        - tie_dot_pen
        - 0.06 * low_pen
        - 0.24 * eye_occ_pen
        - center_occ_pen
        - cheek_clip_pen
        - asym_pen
    )
    return obj, ds, iou, fh_match


def optimize_head_hair_live(
    target_rgb,
    init_sliders,
    init_abmx,
    init_ap,
    eye_under_path,
    db_path,
    render_fn,
    apply_abmx_fn,
    request_fn,
    out_dir,
):
    """Search top DB hair parts, optimize headscale, bangs/side framing, & hair shader live."""
    import shutil

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prof = extract_head_hair_profile(target_rgb)
    emb_t = identity.dual_embedding(target_rgb)
    ranked = rank_hair_parts(prof, db_path, top_back=10, top_front=12, top_side=5)

    best_s = init_sliders.copy()
    best_ab = {k: v.copy() for k, v in init_abmx.items()}
    best_ap = dict(init_ap)
    best_headscale = [1.0, 1.0, 1.0]

    # Seed photo hair tone & smoothness without overwriting if init_ap was better later
    history = []
    eval_idx = [0]
    hair_id_keys = ('hairBackId', 'hairFrontId', 'hairSideId')
    last_hair_ids = [tuple(best_ap.get(k) for k in hair_id_keys)]

    def eval_hair(tag, ap_val, headscale_val, s_val=None):
        eval_idx[0] += 1
        sv = best_s if s_val is None else s_val
        cur_ids = tuple(ap_val.get(k) for k in hair_id_keys)
        hair_changed = cur_ids != last_hair_ids[0]
        appearance.set_appear(ap_val)
        if hair_changed:
            time.sleep(0.50)
            apply_abmx_fn(best_ab)
            if eye_under_path is not None:
                face_overlay.set_overlay(eye_under_path, mode='eyeunder')
            last_hair_ids[0] = cur_ids
        request_fn('headscale', f'{headscale_val[0]:.4f},{headscale_val[1]:.4f},{headscale_val[2]:.4f}')
        p = render_fn(f'v3h_{eval_idx[0]}_{tag}', sv, 0.22 if hair_changed else 0.16)
        rr = image(p)
        obj, ds, iou, fh = _hair_combo_score(prof, rr, emb_t)
        history.append(dict(
            tag=tag, path=str(p), obj=float(obj), ens=float(ds['ensemble']),
            arc=float(ds['arcface']), hair_iou=float(iou), fh_match=float(fh),
            hairBackId=ap_val.get('hairBackId'), hairFrontId=ap_val.get('hairFrontId'),
            hairSideId=ap_val.get('hairSideId'),
            ap=dict(ap_val), headscale=list(headscale_val),
        ))
        return obj, ds, iou, fh

    # Baseline (Stage A hair)
    request_fn('headscale', 'reset')
    init_obj, init_ds, init_iou, init_fh = eval_hair('init_stageA', best_ap, best_headscale)
    best_obj, best_ds = init_obj, dict(init_ds)
    ens_floor = max(0.08, float(init_ds['ensemble']) - 0.065)
    changes = []

    def _sync_best_from_history():
        nonlocal best_obj, best_ds, best_ap
        valid = [it for it in history if float(it['ens']) >= ens_floor]
        if not valid:
            valid = history
        if not valid:
            return
        win = max(valid, key=lambda x: float(x['obj']))
        if float(win['obj']) > best_obj + 1e-6:
            best_obj = float(win['obj'])
            best_ds = dict(ensemble=float(win['ens']), arcface=float(win['arc']))
            best_ap = dict(win['ap'])

    # 1. Seed initial photo color + controlled natural smoothness before scanning hair parts
    seed_ap = dict(best_ap)
    seed_ap['hairColor'] = prof['hair_color_01']
    seed_ap['hairSmoothness'] = prof['hair_smoothness_init']
    seed_ap['hairMetallic'] = 0.02
    seed_ap['hairSpecular'] = [0.10, 0.09, 0.09, 1.0]
    hcol_dist = float(np.linalg.norm(
        np.array(best_ap.get('hairColor', [0.3, 0.3, 0.3])[:3], np.float32)
        - np.array(prof['hair_color_01'][:3], np.float32)
    ))
    o, ds, _, _ = eval_hair('photo_col', seed_ap, best_headscale)
    if (hcol_dist > 0.12 and ds['ensemble'] >= best_ds['ensemble'] - 0.045) or (
        o >= best_obj - 0.002 and ds['ensemble'] >= best_ds['ensemble'] - 0.015
    ):
        best_obj, best_ds, best_ap = o, ds, seed_ap
        changes.append('hairColor_init')

    # Coordinate search Top Back -> Top Front -> Joint Top-3xTop-3 -> Top Side (including side=0)
    evaluated_combos = set()
    back_scores = []
    back_cands = [hid for _, hid, _ in ranked['back']]
    if best_ap['hairBackId'] not in back_cands:
        back_cands.insert(0, best_ap['hairBackId'])
    for hid in back_cands:
        cand = dict(best_ap, hairBackId=int(hid))
        combo = (int(cand['hairBackId']), int(cand['hairFrontId']), int(cand['hairSideId']))
        evaluated_combos.add(combo)
        if hid == best_ap['hairBackId']:
            back_scores.append((best_obj, int(hid)))
            continue
        o, ds, _, _ = eval_hair(f'back_{hid}', cand, best_headscale)
        back_scores.append((o, int(hid)))
        if o > best_obj + 0.0012 and ds['ensemble'] >= ens_floor:
            best_obj, best_ds, best_ap = o, ds, cand
            changes.append(f'back={hid}')

    front_scores = []
    front_cands = [hid for _, hid, _ in ranked['front']]
    if best_ap['hairFrontId'] not in front_cands:
        front_cands.insert(0, best_ap['hairFrontId'])
    for hid in front_cands:
        cand = {k: v for k, v in best_ap.items() if k not in ('hairFrontPos', 'hairFrontRot', 'hairFrontSpread')}
        cand['hairFrontId'] = int(hid)
        combo = (int(cand['hairBackId']), int(cand['hairFrontId']), int(cand['hairSideId']))
        evaluated_combos.add(combo)
        if hid == best_ap['hairFrontId']:
            front_scores.append((best_obj, int(hid)))
            continue
        o, ds, _, _ = eval_hair(f'front_{hid}', cand, best_headscale)
        front_scores.append((o, int(hid)))
        if o > best_obj + 0.0012 and ds['ensemble'] >= ens_floor:
            best_obj, best_ds, best_ap = o, ds, cand
            changes.append(f'front={hid}')

    # Joint Top-3 Back x Top-3 Front pair evaluation (catches complementary lob + parted bangs pairs)
    top3_back = [hid for _, hid in sorted(back_scores, reverse=True)[:3]]
    top3_front = [hid for _, hid in sorted(front_scores, reverse=True)[:3]]
    for bid in top3_back:
        for fid in top3_front:
            combo = (int(bid), int(fid), int(best_ap['hairSideId']))
            if combo in evaluated_combos:
                continue
            evaluated_combos.add(combo)
            cand = {k: v for k, v in best_ap.items() if k not in ('hairFrontPos', 'hairFrontRot', 'hairFrontSpread')}
            cand.update(dict(hairBackId=int(bid), hairFrontId=int(fid)))
            o, ds, _, _ = eval_hair(f'pair_{bid}_{fid}', cand, best_headscale)
            if o > best_obj + 0.0012 and ds['ensemble'] >= ens_floor:
                best_obj, best_ds, best_ap = o, ds, cand
                changes.append(f'pair={bid}+{fid}')

    # Test Top-5 back hairs cleanly with F=0 (built-in hairline back hairs like B=63/11/5/27/64)
    top5_back = [hid for _, hid in sorted(back_scores, reverse=True)[:5]]
    for bid in top5_back:
        combo = (int(bid), 0, int(best_ap['hairSideId']))
        if combo in evaluated_combos:
            continue
        evaluated_combos.add(combo)
        cand = {k: v for k, v in best_ap.items() if k not in ('hairFrontPos', 'hairFrontRot', 'hairFrontSpread')}
        cand.update(dict(hairBackId=int(bid), hairFrontId=0))
        o, ds, _, _ = eval_hair(f'pair_{bid}_0', cand, best_headscale)
        if o > best_obj + 0.0012 and ds['ensemble'] >= ens_floor:
            best_obj, best_ds, best_ap = o, ds, cand
            changes.append(f'pair={bid}+0')

    _sync_best_from_history()

    side_cands = [0] + [hid for _, hid, _ in ranked['side'] if hid != 0]
    if best_ap['hairSideId'] not in side_cands:
        side_cands.insert(1, best_ap['hairSideId'])
    for hid in side_cands:
        if hid == best_ap['hairSideId']:
            continue
        cand = {k: v for k, v in best_ap.items() if k not in ('hairSidePos', 'hairSideRot')}
        cand['hairSideId'] = int(hid)
        o, ds, _, _ = eval_hair(f'side_{hid}', cand, best_headscale)
        if o > best_obj + 0.0010 and ds['ensemble'] >= ens_floor:
            best_obj, best_ds, best_ap = o, ds, cand
            changes.append(f'side={hid}')

    _sync_best_from_history()

    # Save Top-9 distinct hair combos for UI Hair 9-Grid
    grid_dir = out_dir / 'hair_grid'
    grid_dir.mkdir(parents=True, exist_ok=True)
    seen_combos = set()
    top9 = []
    for item in sorted(history, key=lambda x: x['obj'], reverse=True):
        combo = (item['hairBackId'], item['hairFrontId'], item['hairSideId'])
        if combo in seen_combos:
            continue
        seen_combos.add(combo)
        g_idx = len(top9)
        dst = grid_dir / f'{g_idx}.png'
        shutil.copyfile(item['path'], dst)
        rec = dict(item)
        rec['path'] = str(dst)
        rec['rank'] = g_idx
        top9.append(rec)
        if len(top9) >= 9:
            break
    (grid_dir / 'grid.json').write_text(json.dumps(top9, ensure_ascii=False, indent=2), encoding='utf8')

    # 2. Target-driven headscale gate (freeze sy=1.0 when crown cropped & guard 3-thirds/5-eyes)
    from . import visual_audit

    def _hs_prop_err(cand_rgb):
        try:
            cp_h = extract_head_hair_profile(cand_rgb)
        except ValueError:
            return 9.9, None
        if prof.get('crown_cropped', False):
            pe_val = abs(float(cp_h['head_face_width_ratio']) - float(prof['head_face_width_ratio'])) / 0.15
        else:
            pe_val = (
                abs(float(cp_h['cranium_ratio']) - float(prof['cranium_ratio'])) / 0.12
                + abs(float(cp_h['head_face_width_ratio']) - float(prof['head_face_width_ratio'])) / 0.15
                + abs(float(cp_h['visible_upper_third']) - float(prof['visible_upper_third'])) / 0.25
            )
        return pe_val, cp_h.get('visual_profile')

    best_hs_it = next(
        (it for it in reversed(history)
         if (it['hairBackId'], it['hairFrontId'], it['hairSideId']) == (best_ap['hairBackId'], best_ap['hairFrontId'], best_ap['hairSideId'])),
        history[-1] if history else None,
    )
    base_hs_rgb = image(best_hs_it['path']) if best_hs_it else target_rgb
    best_hs_prop_err, base_hs_vp = _hs_prop_err(base_hs_rgb)
    t_vp_ref = prof.get('visual_profile')
    base_guard = (
        visual_audit.compare_visual_profiles(t_vp_ref, base_hs_vp)['scores']['proportion_guard_score']
        if (t_vp_ref and base_hs_vp) else 0.9
    )
    sy_cands = (1.00,) if prof.get('crown_cropped', False) else (0.98, 1.00, 1.02)
    for sy in sy_cands:
        for sx in (0.98, 1.00, 1.02):
            hs = [sx, sy, 1.0]
            if hs == best_headscale:
                continue
            o, ds, _, _ = eval_hair(f'hs_{int(sx*100)}_{int(sy*100)}', best_ap, hs)
            pe, c_hs_vp = _hs_prop_err(image(history[-1]['path']))
            if t_vp_ref and c_hs_vp:
                c_cmp = visual_audit.compare_visual_profiles(t_vp_ref, c_hs_vp)
                if (not c_cmp['proportion_guard_ok']) or (c_cmp['scores']['proportion_guard_score'] < base_guard - 0.015):
                    continue
            thr_pe = 0.005 if prof.get('crown_cropped', False) else 0.020
            if pe < best_hs_prop_err - thr_pe and o > best_obj + 0.0005 and ds['ensemble'] >= best_ds['ensemble'] - 0.004:
                best_obj, best_ds, best_headscale, best_hs_prop_err = o, ds, hs, pe
                changes.append(f'headscale={sx:.2f},{sy:.2f}')

    # 3. Normalized [0..1] multi-bundle uniform hairFrontPos refinement (without hairFrontRot cheek twist)
    cur_read = appearance.set_appear({k: v for k, v in best_ap.items() if k not in ('hairFrontPos', 'hairFrontRot', 'hairFrontSpread')})
    if best_ap.get('hairFrontId', 0) != 0 and int(round(cur_read.get('hairFrontBundles', 0))) >= 1:
        def_fp = list(cur_read.get('hairFrontPos', [0.5, 0.5, 0.5]))
        for dy in (-0.08, 0.0, 0.08):
            for dz in (-0.06, 0.0, 0.06):
                fp = [def_fp[0], float(np.clip(def_fp[1] + dy, 0.0, 1.0)), float(np.clip(def_fp[2] + dz, 0.0, 1.0))]
                cand = dict(best_ap, hairFrontPos=fp)
                o, ds, _, _ = eval_hair(f'fpos_{int((fp[1])*100)}_{int((fp[2])*100)}', cand, best_headscale)
                if o > best_obj + 0.0008 and ds['ensemble'] >= best_ds['ensemble'] - 0.003:
                    best_obj, best_ds, best_ap = o, ds, cand
                    changes.append(f'frontPos={fp[1]:.2f},{fp[2]:.2f}')
        cur_fp = list(best_ap.get('hairFrontPos', def_fp))
        for dx in (-0.10, 0.0, 0.10):
            fp = [float(np.clip(def_fp[0] + dx, 0.0, 1.0)), cur_fp[1], cur_fp[2]]
            cand = dict(best_ap, hairFrontPos=fp)
            o, ds, _, _ = eval_hair(f'fpx_{int(fp[0]*100)}', cand, best_headscale)
            if o > best_obj + 0.0008 and ds['ensemble'] >= best_ds['ensemble'] - 0.003:
                best_obj, best_ds, best_ap = o, ds, cand
                changes.append(f'frontPosX={fp[0]:.2f}')

    if best_ap.get('hairSideId', 0) != 0 and 'hairSidePos' in cur_read:
        def_sp = list(cur_read.get('hairSidePos', [0.5, 0.5, 0.5]))
        for dx_s in (-0.25, 0.0, 0.25):
            for dz_s in (-0.15, 0.0, 0.15):
                sp_v = [float(np.clip(def_sp[0] + dx_s, 0.0, 1.0)), def_sp[1], float(np.clip(def_sp[2] + dz_s, 0.0, 1.0))]
                cand = dict(best_ap, hairSidePos=sp_v)
                o, ds, _, _ = eval_hair(f'spos_{int(sp_v[0]*100)}_{int(sp_v[2]*100)}', cand, best_headscale)
                if o > best_obj + 0.0008 and ds['ensemble'] >= best_ds['ensemble'] - 0.003:
                    best_obj, best_ds, best_ap = o, ds, cand
                    changes.append(f'sidePos={sp_v[0]:.2f},{sp_v[2]:.2f}')

    for sm in (0.16, 0.24, 0.32, 0.40):
        for mt in (0.01, 0.05):
            cand = dict(best_ap, hairSmoothness=sm, hairMetallic=mt)
            o, ds, _, _ = eval_hair(f'mat_{int(sm*100)}_{int(mt*100)}', cand, best_headscale)
            if o > best_obj + 0.0006 and ds['ensemble'] >= best_ds['ensemble'] - 0.001:
                best_obj, best_ds, best_ap = o, ds, cand
                changes.append(f'smooth={sm:.2f},met={mt:.2f}')

    base_hc = np.array(best_ap['hairColor'][:3], dtype=np.float32)
    for mult in (0.40, 0.65, 0.85, 1.0, 1.25):
        nhc = [round(float(np.clip(x * mult, 0.015, 0.92)), 4) for x in base_hc] + [1.0]
        cand = dict(best_ap, hairColor=nhc)
        o, ds, _, _ = eval_hair(f'hcol_{int(mult*100)}', cand, best_headscale)
        if o > best_obj + 0.0006 and ds['ensemble'] >= best_ds['ensemble'] - 0.006:
            best_obj, best_ds, best_ap = o, ds, cand
            changes.append(f'hairCol*{mult:.2f}')

    return best_s, best_ab, best_ap, best_headscale, dict(
        profile={k: v for k, v in prof.items() if k not in ('warped_rgb', 'hair_mask', 'silhouette_32')},
        init_obj=float(init_obj),
        best_obj=float(best_obj),
        init_ds=init_ds,
        best_ds=best_ds,
        init_iou=float(init_iou),
        evals=eval_idx[0],
        changes=changes,
        ranked={k: [(round(s, 3), i, n) for s, i, n in v] for k, v in ranked.items()},
        grid_count=len(top9),
    )
