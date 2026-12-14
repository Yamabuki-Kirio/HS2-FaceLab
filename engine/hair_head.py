"""V3 Stage B2: Head Proportion (headscale), Hair Segmentation, Local DB Ranking & Live Hair Framing."""
from collections import OrderedDict
import copy
import json
import re
import time
import uuid
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from tools.client import WORK, request
from . import identity, appearance, face_overlay
from .vision import detectors, image

_HP_CACHE = OrderedDict()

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
    """Sample clean inner-face skin LAB free of bangs or cheek hair shadows."""
    h, w = lab.shape[:2]
    skin_pts = np.array([
        pts_w[6], pts_w[197], pts_w[195],
        pts_w[50], pts_w[280], pts_w[205], pts_w[425], pts_w[101], pts_w[330],
    ], dtype=np.int32)
    skin_vals = []
    for sx, sy in skin_pts:
        if 4 <= sx < w - 4 and 4 <= sy < h - 4 and valid_mask[sy, sx]:
            skin_vals.append(lab[sy - 3:sy + 4, sx - 3:sx + 4].reshape(-1, 3))
    if not skin_vals:
        return np.array([205.0, 134.0, 142.0], np.float32)
    arr = np.vstack(skin_vals)
    hi = arr[arr[:, 0] >= np.percentile(arr[:, 0], 55)]
    return np.median(hi if len(hi) else arr, axis=0).astype(np.float32)


def _extract_raw_hair_length(rgb, hair_lab_med):
    """Measure uncropped lower-hair presence below chin at +0.6/+1.0/+1.4/+1.8 IPD."""
    res = detectors()[1].process(rgb).multi_face_landmarks or []
    if not res:
        return [None, None, None, None], [0.0, 0.0, 0.0, 0.0]
    h, w = rgb.shape[:2]
    pts = np.array([(lm.x * w, lm.y * h) for lm in res[0].landmark], dtype=np.float32)
    ipd = max(12.0, float(np.linalg.norm(pts[473] - pts[468])))
    chin_y = float(pts[152, 1])
    mid_x = 0.5 * (float(pts[468, 0]) + float(pts[473, 0]))
    rlab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg_y0 = max(0, int(round(chin_y - 2.6 * ipd)))
    bg_y1 = max(bg_y0 + 8, int(round(chin_y - 2.0 * ipd)))
    bg = rlab[bg_y0:bg_y1, max(0, min(w - 30, 8)):min(w, 42)].reshape(-1, 3)
    bg_med = np.median(bg, axis=0) if len(bg) else np.array([128.0, 128.0, 128.0], np.float32)

    xl0, xl1 = max(0, int(round(mid_x - 2.40 * ipd))), max(0, int(round(mid_x - 0.32 * ipd)))
    xr0, xr1 = min(w, int(round(mid_x + 0.32 * ipd))), min(w, int(round(mid_x + 2.40 * ipd)))
    raw_vals, norm_vals = [], []
    scales = (0.28, 0.24, 0.22, 0.20)
    for k, d_ipd in enumerate((0.6, 1.0, 1.4, 1.8)):
        yy = int(round(chin_y + d_ipd * ipd))
        if yy >= h - 4 or (xl1 <= xl0 and xr1 <= xr0):
            raw_vals.append(None)
            norm_vals.append(0.0)
            continue
        band = np.concatenate([
            rlab[max(0, yy - 3):min(h, yy + 4), xl0:xl1].reshape(-1, 3),
            rlab[max(0, yy - 3):min(h, yy + 4), xr0:xr1].reshape(-1, 3),
        ], axis=0)
        if not len(band):
            raw_vals.append(None)
            norm_vals.append(0.0)
            continue
        is_h = (
            (np.abs(band[:, 0] - float(hair_lab_med[0])) < 45.0)
            & (np.hypot(band[:, 1] - float(hair_lab_med[1]), band[:, 2] - float(hair_lab_med[2])) < 24.0)
            & (np.linalg.norm(band - bg_med[None, :], axis=1) > 22.0)
        )
        frac = float(is_h.mean())
        raw_vals.append(round(frac, 4))
        norm_vals.append(round(min(1.0, frac / scales[k]), 4))
    return raw_vals, norm_vals


def _measure_ear_vis(lab, pts_w, skin_lab, hair_lab_med):
    """Measure exposed ear skin visibility just outside cheekbone landmarks 234 & 454."""
    eye_y = 0.5 * (float(pts_w[468, 1]) + float(pts_w[473, 1]))
    nose_y = float(pts_w[2, 1])
    ey0, ey1 = max(0, int(round(eye_y - 5))), min(512, int(round(nose_y + 18)))
    lx = int(round(pts_w[234, 0]))
    rx = int(round(pts_w[454, 0]))
    vals = []
    for x0, x1 in ((max(0, lx - 32), max(1, lx - 2)), (min(511, rx + 2), min(512, rx + 32))):
        patch = lab[ey0:ey1, x0:x1]
        if patch.size:
            is_sk = (
                (np.abs(patch[..., 0] - float(skin_lab[0])) < 55.0)
                & (np.hypot(patch[..., 1] - float(skin_lab[1]), patch[..., 2] - float(skin_lab[2])) < 26.0)
                & (patch[..., 0] > float(hair_lab_med[0]) + 42.0)
            )
            vals.append(float(is_sk.mean()))
    return round(float(np.mean(vals)) if vals else 0.0, 4)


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


def _copy_hair_prof(hp):
    out = {}
    for k, v in hp.items():
        if isinstance(v, np.ndarray):
            out[k] = v.copy()
        elif isinstance(v, (list, dict)):
            out[k] = copy.deepcopy(v)
        else:
            out[k] = v
    return out


def extract_head_hair_profile(target_rgb):
    """Extract target hair contour, cranium ratio, true hairline, 3-band forehead widths, color & gloss."""
    from . import visual_audit

    hp_key = identity.image_key(target_rgb)
    hit, cached = identity.cache_get(_HP_CACHE, hp_key)
    if hit:
        return _copy_hair_prof(cached)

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
    hair_lab_med = np.median(lab[hair_mask], axis=0) if np.any(hair_mask) else np.array([35.0, 128.0, 128.0], np.float32)
    raw_len, len_norm = _extract_raw_hair_length(target_rgb, hair_lab_med)
    ear_vis = _measure_ear_vis(lab, pts_w, skin_lab, hair_lab_med)

    sil32 = (cv2.resize(hair_mask.astype(np.uint8) * 255, (32, 32), interpolation=cv2.INTER_AREA) > 64).astype(np.uint8)
    ex0 = max(0, int(pts_w[33, 0] - 4))
    ex1 = min(512, int(pts_w[263, 0] + 5))
    ey0 = max(0, int(eye_y - 24))
    ey1 = min(512, int(eye_y + 12))
    eye_occ = round(float(hair_mask[ey0:ey1, ex0:ex1].mean()), 4)
    hp_out = dict(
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
        len_raw=raw_len,
        len_profile=len_norm,
        ear_vis=ear_vis,
        dither_noise=round(dither_noise, 2),
        hair_rgb=[round(float(x), 1) for x in hair_rgb],
        hair_color_01=hair_c01,
        hair_smoothness_init=round(gloss_est, 3),
        crown_cropped=bool(vp['crown_cropped']),
        visible_upper_third=float(vp['visible_upper_third']),
        fh_area=float(vp.get('fh_area', 0.30)),
        fh_taper=float(vp.get('fh_taper', 0.75)),
        fh_widths=[float(vp['fh_w_055']), float(vp['fh_w_070']), float(vp['fh_w_085'])],
        fh_asym=float(vp['fh_asym']),
        brow_tail_vis=float(vp['brow_tail_vis']),
        cheek_hair_occ=float(vp.get('cheek_hair_occ', 0.0)),
        visual_profile=vp,
    )
    identity.cache_put(_HP_CACHE, hp_key, _copy_hair_prof(hp_out))
    return hp_out


def _db_len_norm(ent):
    tr = ent.get('true_len_profile') or ent.get('len_profile') or [0.0, 0.0, 0.0, 0.0]
    fr = ent.get('len_profile') or [0.0, 0.0, 0.0, 0.0]
    t_norm = [min(1.0, float(v) / 0.55) for v in tr]
    f_norm = [min(1.0, float(v) / 0.12) for v in fr]
    return [0.65 * a + 0.35 * b for a, b in zip(t_norm, f_norm)]


def _hair_length_match(target_prof, db_ent):
    t_raw = target_prof.get('len_raw')
    t_norm = target_prof.get('len_profile')
    if not t_raw or not t_norm or db_ent is None:
        return 0.5
    c_norm = _db_len_norm(db_ent)
    errs = [abs(c_norm[i] - float(t_norm[i])) for i in range(4) if t_raw[i] is not None]
    if not errs:
        return 0.5
    return 1.0 - min(1.0, float(np.mean(errs)))


def rank_hair_parts(profile, db_path, top_back=10, top_front=12, top_side=5):
    """Rank realistic HairDB parts using chest-up length, ear exposure, forehead shape & anti-dither."""
    db = json.loads(Path(db_path).read_text(encoding='utf8'))
    t_sil = profile['silhouette_32'].astype(bool)
    t_fd = np.array(profile.get('forehead_density', profile['forehead_occ']), dtype=np.float32)
    t_bvis = np.array(profile.get('brow_vis', [0.75, 0.75]), dtype=np.float32)
    t_cw = np.array(profile['cheek_wrap'], dtype=np.float32)
    t_crown = float(profile['crown_top_y'])
    t_upper = float(profile.get('visible_upper_third', 0.65))
    t_area = float(profile.get('fh_area', 0.30))
    t_taper = float(profile.get('fh_taper', 0.75))
    t_ear = float(profile.get('ear_vis', 0.04))

    def _iou(a, b):
        inter = float(np.logical_and(a, b).sum())
        uni = float(np.logical_or(a, b).sum())
        return inter / max(uni, 1.0)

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
                up_match = 1.0 - min(1.0, abs(float(ent.get('visible_upper_third', 0.65)) - t_upper) / 0.50)
                ar_match = 1.0 - min(1.0, abs(float(ent.get('fh_area', 0.30)) - t_area) / 0.32)
                tp_match = 1.0 - min(1.0, abs(float(ent.get('fh_taper', 0.75)) - t_taper) / 0.50)
                dit_pen = max(0.0, float(ent.get('dither_noise', 3.0)) - 3.0) / 6.0
                score = (
                    0.24 * (1.0 - min(fd_dist * 1.8, 1.0))
                    + 0.22 * (1.0 - min(brow_dist * 1.6, 1.0))
                    + 0.16 * up_match
                    + 0.14 * ar_match
                    + 0.10 * tp_match
                    + 0.14 * iou_bangs
                    - 0.10 * dit_pen
                )
            elif slot == 'side':
                if ent.get('side_style') == 'curl_or_braid':
                    continue
                iou_side = _iou(t_sil[12:26, :], sil[12:26, :])
                cw_dist = float(np.mean(np.abs(np.array(ent['cheek_wrap'], np.float32) - t_cw)))
                score = 0.60 * iou_side + 0.40 * (1.0 - min(cw_dist * 2.2, 1.0))
            else:
                if ent.get('portrait_style', 'portrait') != 'portrait':
                    continue
                iou_upper = _iou(t_sil[2:20, :], sil[2:20, :])
                iou_cheek = _iou(t_sil[14:24, :], sil[14:24, :])
                len_m = _hair_length_match(profile, ent)
                ear_m = 1.0 - min(1.0, abs(float(ent.get('ear_vis', 0.02)) - t_ear) / 0.12)
                dit_pen = max(0.0, float(ent.get('dither_noise', 3.2)) - 3.2) / 6.0
                cr_pen = abs(float(ent['crown_top_y']) - t_crown) / 80.0
                score = (
                    0.36 * len_m
                    + 0.22 * iou_upper
                    + 0.16 * iou_cheek
                    + 0.12 * ear_m
                    + 0.08 * (1.0 - min(cr_pen, 1.0))
                    - 0.14 * dit_pen
                )
            scored.append((float(score), ent['id'], ent['name']))
        scored.sort(reverse=True)
        ranked[slot] = scored[:top_k]
    return ranked


def _hair_combo_score(target_prof, cand_rgb, emb_t, db_back_ent=None):
    """Score hair + head proportion match combining identity, length, ears, forehead geometry & anti-dither."""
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
        fh_area_match = 1.0 - min(1.0, abs(float(cp.get('fh_area', 0.30)) - float(target_prof.get('fh_area', 0.30))) / 0.28)
        fh_taper_match = 1.0 - min(1.0, abs(float(cp.get('fh_taper', 0.75)) - float(target_prof.get('fh_taper', 0.75))) / 0.45)
        t_bt = float(target_prof.get('brow_tail_vis', 0.75))
        c_bt = float(cp.get('brow_tail_vis', 0.75))
        btail_match = 1.0 - min(1.0, abs(c_bt - t_bt) / 0.45)
        hair_len_match = _hair_length_match(target_prof, db_back_ent) if db_back_ent is not None else 0.5
        ear_vis_match = 1.0 - min(1.0, abs(float(cp.get('ear_vis', 0.02)) - float(target_prof.get('ear_vis', 0.02))) / 0.10)
        t_vp_h = target_prof.get('visual_profile') or {}
        c_vp_h = cp.get('visual_profile') or {}
        head_helmet_pen = (
            0.03 * min(1.0, abs(float(c_vp_h.get('head_area_ipd2', 12.0)) - float(t_vp_h.get('head_area_ipd2', 12.0))) / 4.5)
            + 0.02 * min(1.0, abs(float(c_vp_h.get('head_w_eye', 3.5)) - float(t_vp_h.get('head_w_eye', 3.5))) / 1.4)
        ) if (t_vp_h and c_vp_h) else 0.0
        ue_hair_pen = (
            0.04 * max(0.0, float(c_vp_h.get('undereye_luma_gap', 0.0)) - float(t_vp_h.get('undereye_luma_gap', 0.0)) - 6.0)
        ) if (t_vp_h and c_vp_h) else 0.0
    except ValueError:
        iou, fh_match, brow_match, hair_col_match, dither_pen, tie_dot_pen, low_pen, neck_gap_pen, eye_occ_pen, center_occ_pen, cheek_clip_pen, asym_pen = 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.2, 0.2, 0.05, 0.0, 0.0, 0.0
        hairline_h_match, fh_width_match, fh_area_match, fh_taper_match, btail_match, hair_len_match, ear_vis_match = 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5
        head_helmet_pen, ue_hair_pen = 0.0, 0.0
    obj = (
        0.18 * float(ds['ensemble'])
        + 0.06 * eye_reg
        + 0.10 * iou
        + 0.18 * hair_len_match
        + 0.08 * ear_vis_match
        + 0.06 * fh_match
        + 0.05 * brow_match
        + 0.05 * hair_col_match
        + 0.12 * hairline_h_match
        + 0.08 * fh_width_match
        + 0.08 * fh_area_match
        + 0.06 * fh_taper_match
        + 0.05 * btail_match
        - 0.12 * neck_gap_pen
        - 0.28 * dither_pen
        - tie_dot_pen
        - 0.05 * low_pen
        - 0.24 * eye_occ_pen
        - center_occ_pen
        - cheek_clip_pen
        - asym_pen
        - head_helmet_pen
        - ue_hair_pen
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
    db_json = json.loads(Path(db_path).read_text(encoding='utf8'))
    db_back_by_id = {int(e['id']): e for e in db_json['parts'].get('back', [])}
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
        db_b = db_back_by_id.get(int(ap_val.get('hairBackId', 0)))
        obj, ds, iou, fh = _hair_combo_score(prof, rr, emb_t, db_back_ent=db_b)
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

    # Evaluate S=0 clean baseline on winning Back+Front pair; switch to non-zero side hair only on strong improvement
    if int(best_ap.get('hairSideId', 0)) != 0:
        cand0 = {k: v for k, v in best_ap.items() if k not in ('hairSidePos', 'hairSideRot')}
        cand0['hairSideId'] = 0
        o0, ds0, _, _ = eval_hair('side_0', cand0, best_headscale)
        if ds0['ensemble'] >= ens_floor and o0 >= best_obj - 0.008:
            best_obj, best_ds, best_ap = o0, ds0, cand0
            changes.append('side=0')

    side_cands = [0] + [hid for _, hid, _ in ranked['side'] if hid != 0]
    if best_ap['hairSideId'] not in side_cands:
        side_cands.insert(1, best_ap['hairSideId'])
    for hid in side_cands:
        if hid == best_ap['hairSideId']:
            continue
        cand = {k: v for k, v in best_ap.items() if k not in ('hairSidePos', 'hairSideRot')}
        cand['hairSideId'] = int(hid)
        o, ds, _, _ = eval_hair(f'side_{hid}', cand, best_headscale)
        if o > best_obj + 0.008 and ds['ensemble'] >= ens_floor:
            best_obj, best_ds, best_ap = o, ds, cand
            changes.append(f'side={hid}')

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
    base_hs_cmp = (
        visual_audit.compare_visual_profiles(t_vp_ref, base_hs_vp)
        if (t_vp_ref and base_hs_vp) else None
    )
    base_guard = float(base_hs_cmp['scores']['proportion_guard_score']) if base_hs_cmp else 0.9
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
                if base_hs_cmp is not None and (
                    abs(c_cmp['deltas'].get('jaw_width_ipd', 0.0)) > abs(base_hs_cmp['deltas'].get('jaw_width_ipd', 0.0)) + 0.015
                    or abs(c_cmp['deltas'].get('mid_cheek_w', 0.0)) > abs(base_hs_cmp['deltas'].get('mid_cheek_w', 0.0)) + 0.018
                    or abs(c_cmp['deltas'].get('head_area_ipd2', 0.0)) > abs(base_hs_cmp['deltas'].get('head_area_ipd2', 0.0)) + 0.55
                ):
                    continue
            thr_pe = 0.005 if prof.get('crown_cropped', False) else 0.020
            if pe < best_hs_prop_err - thr_pe and o > best_obj + 0.0005 and ds['ensemble'] >= best_ds['ensemble'] - 0.004:
                best_obj, best_ds, best_headscale, best_hs_prop_err = o, ds, hs, pe
                changes.append(f'headscale={sx:.2f},{sy:.2f}')

    # 3. Normalized [0..1] multi-bundle uniform hairFrontPos refinement (without hairFrontRot cheek twist)
    cur_read = appearance.set_appear({k: v for k, v in best_ap.items() if k not in ('hairFrontPos', 'hairFrontRot', 'hairFrontSpread')})
    if best_ap.get('hairFrontId', 0) != 0 and int(round(cur_read.get('hairFrontBundles', 0))) >= 1:
        def_fp = list(cur_read.get('hairFrontPos', [0.5, 0.5, 0.5]))
        for dy in (-0.18, -0.10, 0.0, 0.08):
            for dz in (-0.06, 0.0, 0.06):
                fp = [def_fp[0], float(np.clip(def_fp[1] + dy, 0.0, 1.0)), float(np.clip(def_fp[2] + dz, 0.0, 1.0))]
                cand = dict(best_ap, hairFrontPos=fp)
                o, ds, _, _ = eval_hair(f'fpos_{int((fp[1])*100)}_{int((fp[2])*100)}', cand, best_headscale)
                if o > best_obj + 0.0008 and ds['ensemble'] >= best_ds['ensemble'] - 0.003:
                    best_obj, best_ds, best_ap = o, ds, cand
                    changes.append(f'frontPos={fp[1]:.2f},{fp[2]:.2f}')
        cur_fp = list(best_ap.get('hairFrontPos', def_fp))
        for dx in (-0.08, 0.0, 0.08):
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

    # 4. Adaptive bidirectional ABMX hairline refinement (height + lateral parting + crown seam guard)
    from . import maker
    appearance.set_appear(best_ap)
    time.sleep(0.45)
    apply_abmx_fn(best_ab)
    if eye_under_path is not None:
        face_overlay.set_overlay(eye_under_path, mode='eyeunder')
    request_fn('headscale', f'{best_headscale[0]:.4f},{best_headscale[1]:.4f},{best_headscale[2]:.4f}')
    maker.apply(best_s)
    time.sleep(0.18)

    def _render_abmx_ang(tag, yaw=0.0, pitch=0.0):
        return maker.capture_angle(f'v3hl_{uuid.uuid4().hex[:8]}_{tag}', yaw=yaw, pitch=pitch)

    best_hair_abmx, hl_abmx_diag = refine_hairline_abmx_live(
        target_rgb,
        best_s,
        best_ap,
        _render_abmx_ang,
        request_fn=request_fn,
        out_dir=out_dir,
    )
    if best_hair_abmx:
        changes.append(f'hairAbmx={len(best_hair_abmx)}')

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
        hair_abmx=best_hair_abmx,
        hairline_abmx_diag=hl_abmx_diag,
    )


DEFAULT_HAIR_ABMX_BONES = (
    'c_J_hairF_top',
    'c_J_hair_FL_s_01',
    'c_J_hair_FR_s_01',
    'c_J_hairB_top',
)

_HAIR_PART_RE = re.compile(r'(?:^|_)([FR]?)(L|R)(?=_|$|[a-z0-9])')


def _norm_hair_lr_key(name):
    for pat_l, pat_r, rep in (
        ('_FL', '_FR', '_F?'),
        ('_FR', '_FL', '_F?'),
        ('hairFCL', 'hairFCR', 'hairFC?'),
        ('hairFL', 'hairFR', 'hairF?'),
        ('_L_', '_R_', '_?_'),
    ):
        if pat_l in name:
            return name.replace(pat_l, rep), 'L'
        if pat_r in name:
            return name.replace(pat_r, rep), 'R'
    if name.endswith('_L'):
        return name[:-2] + '_?', 'L'
    if name.endswith('_R'):
        return name[:-2] + '_?', 'R'
    return name, None


def parse_hairtree_text(text):
    """Parse hairtree.txt into front_root, back_root, and symmetric L/R parting bundle bones."""
    section = None
    roots = {'back': None, 'front': None, 'side': None}
    abmx_bones = {'back': set(), 'front': set(), 'side': set()}
    bones = {'back': {}, 'front': {}, 'side': {}}
    tree_stack = []

    for raw in (text or '').splitlines():
        line = raw.strip()
        if line.startswith('=== objHair[0]'):
            section = 'back'
            tree_stack = []
            continue
        if line.startswith('=== objHair[1]'):
            section = 'front'
            tree_stack = []
            continue
        if line.startswith('=== objHair[2]'):
            section = 'side'
            tree_stack = []
            continue
        if section is None:
            continue

        if line.startswith('- ') and '| abmx=' in line:
            indent = len(raw) - len(raw.lstrip(' '))
            bname = line[2:].split('|', 1)[0].strip()
            while tree_stack and tree_stack[-1][0] >= indent:
                tree_stack.pop()
            parent_name = tree_stack[-1][1] if tree_stack else 'root'
            tree_stack.append((indent, bname))
            if '| abmx=Y' in line:
                abmx_bones[section].add(bname)
                if bname not in bones[section]:
                    bones[section][bname] = dict(name=bname, parent=parent_name, verts=0)
            continue

        m_smr = re.search(r'rootBone=([^\s]+)', line)
        if m_smr:
            rb = m_smr.group(1)
            if rb != 'null' and roots[section] is None:
                roots[section] = rb
            continue

        m_bone = re.match(r'^bone\[\d+\]:\s*([^\s]+)\s*\(parent=([^\)]+)\)(?:.*?verts=(\d+))?', line)
        if m_bone:
            bname, bpar, vtxt = m_bone.group(1), m_bone.group(2), m_bone.group(3)
            verts = int(vtxt) if vtxt else 0
            cur = bones[section].get(bname)
            if cur is None:
                bones[section][bname] = dict(name=bname, parent=bpar, verts=verts)
            else:
                cur['verts'] = max(cur['verts'], verts)
                if cur.get('parent', 'root') in ('root', 'null'):
                    cur['parent'] = bpar

    front_root = roots['front']
    back_root = roots['back']
    fb = bones['front']

    # Accumulate descendant vertex counts so bundle root bones (e.g. c_J_hair_FL_s_01) inherit subtree verts
    sub_verts = {k: int(v['verts']) for k, v in fb.items()}
    for _ in range(8):
        changed = False
        for k, v in fb.items():
            par = v['parent']
            if par in sub_verts and par != k:
                nv = max(sub_verts[par], sub_verts[k])
                if nv > sub_verts[par]:
                    sub_verts[par] = nv
                    changed = True
        if not changed:
            break

    def _pick_pair(cand_names, require_joint=True):
        grouped = {}
        for bname in cand_names:
            if require_joint and not bname.startswith('c_J_'):
                continue
            key, side = _norm_hair_lr_key(bname)
            if side in ('L', 'R') and key != bname:
                grouped.setdefault(key, {})[side] = bname
        best_pair = (None, None)
        best_score = -1
        for _, pair in grouped.items():
            if 'L' in pair and 'R' in pair:
                lb, rb = pair['L'], pair['R']
                sv = sub_verts.get(lb, 0) + sub_verts.get(rb, 0)
                if sv <= 0 and '_s_' not in lb:
                    continue
                sc = sv
                if lb in abmx_bones['front'] and rb in abmx_bones['front']:
                    sc += 5000
                if '_s_' in lb or '_s_' in rb:
                    sc += 4000
                if sc > best_score:
                    best_score = sc
                    best_pair = (lb, rb)
        return best_pair

    left_part, right_part = (None, None)
    if front_root is not None:
        all_front = list(set(fb.keys()) | abmx_bones['front'])
        s_cands = [k for k in all_front if '_s_' in k]
        # Prefer c_J_*_s_* primary parting bundle roots (moves whole strand cleanly without tip kinks)
        left_part, right_part = _pick_pair(s_cands, require_joint=True)
        if left_part is None:
            direct_children = [k for k, v in fb.items() if v['parent'] == front_root]
            left_part, right_part = _pick_pair(direct_children, require_joint=True)
        if left_part is None:
            left_part, right_part = _pick_pair(all_front, require_joint=True)
        if left_part is None:
            left_part, right_part = _pick_pair(all_front, require_joint=False)

    return dict(
        front_root=front_root,
        back_root=back_root,
        left_part_bone=left_part,
        right_part_bone=right_part,
        front_abmx_bones=sorted(abmx_bones['front']),
        back_abmx_bones=sorted(abmx_bones['back']),
    )


def inspect_hair_bones(request_fn=request):
    request_fn('hairtree')
    txt_p = WORK / 'hairtree.txt'
    if not txt_p.exists():
        return dict(front_root=None, back_root=None, left_part_bone=None, right_part_bone=None, front_abmx_bones=[], back_abmx_bones=[])
    return parse_hairtree_text(txt_p.read_text(encoding='utf8'))


def reset_hair_abmx(bones=None, request_fn=request):
    targets = list(DEFAULT_HAIR_ABMX_BONES)
    if bones:
        for b in bones:
            if b and b not in targets:
                targets.append(b)
    for b in targets:
        request_fn('bonemod', 'reset', b)


def apply_hair_abmx(hair_abmx, request_fn=request, reset_bones=None):
    extra = list(reset_bones or ()) + list((hair_abmx or {}).keys())
    reset_hair_abmx(extra, request_fn=request_fn)
    if not hair_abmx:
        return {}
    for bname, cfg in hair_abmx.items():
        pos = cfg.get('pos', (0.0, 0.0, 0.0))
        scl = cfg.get('scl', (1.0, 1.0, 1.0))
        rot = cfg.get('rot', (0.0, 0.0, 0.0))
        ln = float(cfg.get('len', 1.0))
        request_fn(
            'bonemod', 'set', bname,
            f'{float(pos[0]):.4f},{float(pos[1]):.4f},{float(pos[2]):.4f}',
            f'{float(scl[0]):.4f},{float(scl[1]):.4f},{float(scl[2]):.4f}',
            f'{float(rot[0]):.2f},{float(rot[1]):.2f},{float(rot[2]):.2f}',
            f'{ln:.4f}',
        )
    return hair_abmx


def read_hair_abmx(bones, request_fn=request):
    out = {}
    for bname in bones or ():
        txt = request_fn('bonemod', 'get', bname).strip()
        if txt == 'none':
            out[bname] = dict(pos=[0.0, 0.0, 0.0], scl=[1.0, 1.0, 1.0], rot=[0.0, 0.0, 0.0], len=1.0)
            continue
        m_p = re.search(r'pos=\(([^)]+)\)', txt)
        m_s = re.search(r'scl=\(([^)]+)\)', txt)
        m_r = re.search(r'rot=\(([^)]+)\)', txt)
        m_l = re.search(r'len=([^\s|]+)', txt)
        out[bname] = dict(
            pos=[float(v) for v in m_p.group(1).split(',')] if m_p else [0.0, 0.0, 0.0],
            scl=[float(v) for v in m_s.group(1).split(',')] if m_s else [1.0, 1.0, 1.0],
            rot=[float(v) for v in m_r.group(1).split(',')] if m_r else [0.0, 0.0, 0.0],
            len=float(m_l.group(1)) if m_l else 1.0,
        )
    return out


def measure_crown_artifacts(rgb_front, rgb_top):
    """Detect scalp gap bleed-through plus horizontal shelf seam at the front/back top-down crown junction."""
    p0 = rgb_front[35:82, 232:280].astype(np.float32)
    pt = rgb_top[105:175, 224:288].astype(np.float32)
    g0 = float(((p0[..., 0] > 140) & ((p0[..., 0] - p0[..., 2]) > 8)).mean())
    gt = float(((pt[..., 0] > 140) & ((pt[..., 0] - pt[..., 2]) > 8)).mean())
    crown_gap = round(max(g0, gt), 4)

    top_f = rgb_top.astype(np.float32)
    bg = np.median(top_f[:20, :20], axis=(0, 1))
    fg = np.linalg.norm(top_f - bg[None, None, :], axis=2) > 15.0
    luma = cv2.cvtColor(rgb_top, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sob_y = np.abs(cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)) / 4.0

    y0, y1, x0, x1 = 85, 205, 165, 347
    row_seams = []
    row_meds = []
    for yy in range(y0, y1 + 1):
        rm = fg[yy, x0:x1]
        if int(rm.sum()) >= 25:
            row_seams.append(float(sob_y[yy, x0:x1][rm].mean()))
            row_meds.append(float(np.median(luma[yy, x0:x1][rm])))
    crown_seam = round(float(max(row_seams)), 3) if row_seams else 0.0
    row_jump = round(float(np.max(np.abs(np.diff(row_meds)))), 3) if len(row_meds) >= 2 else 0.0
    return dict(crown_gap=crown_gap, crown_seam=crown_seam, row_jump=row_jump)


def _hair_eye_occ(rgb):
    try:
        warped, pts_w, valid_mask = align_to_hs2_frame(rgb, size=512)
        lab = cv2.cvtColor(warped, cv2.COLOR_RGB2LAB).astype(np.float32)
        skin_lab = _sample_cheek_lab(lab, pts_w, valid_mask)
        oval_mask, brow_exclude, neck_box = _face_anatomy_masks(pts_w, h=512, w=512)
        hm = _segment_hair_mask(warped, pts_w, valid_mask, lab=lab, skin_lab=skin_lab, oval_mask=oval_mask, brow_exclude=brow_exclude, neck_box=neck_box)
        occ_vals = []
        for lo_idx, hi_idx, iris_idx in ((33, 133, 468), (362, 263, 473)):
            ey = float(pts_w[iris_idx, 1])
            x0 = max(0, int(pts_w[lo_idx, 0] + (4 if lo_idx == 33 else 2)))
            x1 = min(512, int(pts_w[hi_idx, 0] - (2 if lo_idx == 33 else 4)) + 1)
            y0 = max(0, int(ey - 8))
            y1 = min(512, int(ey + 9))
            if x1 > x0 and y1 > y0:
                occ_vals.append(float(hm[y0:y1, x0:x1].mean()))
        return max(occ_vals) if occ_vals else 0.0
    except ValueError:
        return 0.0


def refine_hairline_abmx_live(target_rgb, cur_sliders, cur_ap, render_angle_fn, request_fn=request, out_dir=None):
    """Bidirectionally fit front-hair ABMX root height/parting with crown-seam and guard rollback."""
    from . import visual_audit

    if int(cur_ap.get('hairFrontId', 0)) == 0:
        reset_hair_abmx(request_fn=request_fn)
        return {}, dict(skipped=True, reason='no_front_hair')

    tree = inspect_hair_bones(request_fn=request_fn)
    front_root = tree.get('front_root')
    back_root = tree.get('back_root')
    left_part = tree.get('left_part_bone')
    right_part = tree.get('right_part_bone')
    if not front_root:
        reset_hair_abmx(request_fn=request_fn)
        return {}, dict(skipped=True, reason='no_front_root', tree=tree)

    owned_bones = [b for b in (front_root, back_root, left_part, right_part) if b]
    reset_hair_abmx(owned_bones, request_fn=request_fn)
    time.sleep(0.28)

    t_vp = visual_audit.extract_visual_profile(target_rgb)
    emb_t = identity.dual_embedding(target_rgb)

    def _fh_shape_sc(c_vp):
        d = (
            abs(float(c_vp.get('fh_w_055', 1.0)) - float(t_vp.get('fh_w_055', 1.0))) / 0.50
            + abs(float(c_vp.get('fh_w_070', 1.0)) - float(t_vp.get('fh_w_070', 1.0))) / 0.50
            + abs(float(c_vp.get('brow_tail_vis', 0.8)) - float(t_vp.get('brow_tail_vis', 0.8))) / 0.35
        ) / 3.0
        return max(0.0, 1.0 - min(1.0, float(d)))

    def _eval_cfg(tag, cfg_dict):
        apply_hair_abmx(cfg_dict, request_fn=request_fn, reset_bones=owned_bones)
        time.sleep(0.28)
        r0 = image(render_angle_fn(f'{tag}_r0', 0.0, 0.0))
        rtop = image(render_angle_fn(f'{tag}_top', 0.0, -35.0))
        c_vp = visual_audit.extract_visual_profile(r0)
        cmp_c = visual_audit.compare_visual_profiles(t_vp, c_vp)
        ens_c = float((identity.dual_similarity(identity.dual_embedding(r0), emb_t) or {'ensemble': 0.0})['ensemble'])
        art_c = measure_crown_artifacts(r0, rtop)
        eocc_c = _hair_eye_occ(r0)
        hl_sc = float(cmp_c['scores']['hairline_score'])
        fhs_sc = _fh_shape_sc(c_vp)
        return dict(
            tag=tag, cfg=cfg_dict, r0=r0, rtop=rtop, vp=c_vp, cmp=cmp_c,
            ens=ens_c, art=art_c, eye_occ=eocc_c, hl=hl_sc, fh_shape=fhs_sc,
        )

    base = _eval_cfg('hl_base', {})
    base_art = base['art']
    base_hl = base['hl']
    base_fhs = base['fh_shape']

    du = float(base['vp']['visible_upper_third']) - float(t_vp['visible_upper_third'])
    dw055 = float(t_vp['fh_w_055']) - float(base['vp']['fh_w_055'])
    dw070 = float(t_vp['fh_w_070']) - float(base['vp']['fh_w_070'])
    dbt = float(t_vp['brow_tail_vis']) - float(base['vp']['brow_tail_vis'])

    if abs(du) < 0.05 and abs(dw055) < 0.10 and abs(dw070) < 0.10 and dbt < 0.10:
        reset_hair_abmx(owned_bones, request_fn=request_fn)
        return {}, dict(skipped=True, reason='already_aligned', du=round(du, 4), base_hl=base_hl)

    def _valid(res):
        if res['art']['crown_gap'] > base_art['crown_gap'] + 0.005:
            return False, 'crown_gap'
        if res['art']['crown_seam'] > base_art['crown_seam'] + 12.0:
            return False, 'crown_seam'
        if res['art']['row_jump'] > base_art['row_jump'] + 8.0:
            return False, 'row_jump'
        if base['cmp']['proportion_guard_ok'] and (not res['cmp']['proportion_guard_ok']):
            return False, 'proportion_guard'
        if res['ens'] < base['ens'] - 0.012:
            return False, 'ens_drop'
        if res['eye_occ'] > base['eye_occ'] + 0.045:
            return False, 'eye_occ'
        return True, 'ok'

    def _obj(res):
        seam_pen = 0.012 * max(0.0, float(res['art']['crown_seam']) - float(base_art['crown_seam']))
        gap_pen = 2.0 * max(0.0, float(res['art']['crown_gap']) - float(base_art['crown_gap']))
        return 0.68 * res['hl'] + 0.08 * res['fh_shape'] + 0.24 * res['ens'] - seam_pen - gap_pen

    best = base
    best_obj = _obj(base)
    best_vert = base
    best_vert_sc = base_hl + 0.20 * base['ens']
    traces = [dict(tag='base', obj=round(best_obj, 4), hl=round(base_hl, 4), fh_shape=round(base_fhs, 4),
                   vis_up=round(float(base['vp']['visible_upper_third']), 4), ens=round(base['ens'], 4), **base_art)]

    # Phase A: Proportional bidirectional vertical hairline height + crown-seam blend
    vert_specs = []
    if du > 0.18:
        vert_specs = [
            (-0.08, 0.030, 0.99, 1.01, 0.0),
            (-0.11, 0.040, 0.98, 1.02, 0.0),
            (-0.13, 0.045, 0.97, 1.02, 0.0),
        ]
        if back_root and back_root != front_root:
            vert_specs.extend([
                (-0.11, 0.040, 0.98, 1.01, 0.30),
                (-0.13, 0.045, 0.97, 1.02, 0.35),
            ])
    elif du > 0.05:
        vert_specs = [
            (-0.035, 0.015, 1.00, 1.00, 0.0),
            (-0.060, 0.025, 0.99, 1.01, 0.0),
            (-0.090, 0.035, 0.98, 1.02, 0.0),
        ]
    elif du < -0.05:
        vert_specs = [
            (0.05, -0.010, 1.01, 1.00, 0.0),
            (0.09, -0.020, 1.02, 1.00, 0.0),
            (0.13, -0.020, 1.03, 1.00, 0.0),
        ]

    for idx_v, (dy, dz, sy, sz, b_blend) in enumerate(vert_specs):
        cfg = {
            front_root: dict(pos=[0.0, round(dy, 4), round(dz, 4)], scl=[1.0, round(sy, 4), round(sz, 4)], rot=[0.0, 0.0, 0.0], len=1.0),
        }
        if b_blend > 0.0 and back_root and back_root != front_root:
            cfg[back_root] = dict(
                pos=[0.0, round(b_blend * dy, 4), round(b_blend * dz, 4)],
                scl=[1.0, 1.0, 1.0], rot=[0.0, 0.0, 0.0], len=1.0,
            )
        res = _eval_cfg(f'hl_v{idx_v}', cfg)
        ok, why = _valid(res)
        sc = _obj(res)
        traces.append(dict(tag=res['tag'], ok=ok, why=why, obj=round(sc, 4), hl=round(res['hl'], 4), fh_shape=round(res['fh_shape'], 4),
                           vis_up=round(float(res['vp']['visible_upper_third']), 4), ens=round(res['ens'], 4), **res['art']))
        if ok:
            v_sc = res['hl'] + 0.20 * res['ens']
            if v_sc > best_vert_sc + 0.004:
                best_vert = res
                best_vert_sc = v_sc
            if sc > best_obj + 0.004:
                best = res
                best_obj = sc

    # Phase B: Lateral parting shape & brow-tail exposure from best_vert (plus base if base needed widening too)
    anchors = [best_vert]
    if best_vert is not base and (abs(dw055) > 0.12 or abs(dw070) > 0.12):
        anchors.append(base)

    for anc_idx, anc in enumerate(anchors):
        dw055_a = float(t_vp['fh_w_055']) - float(anc['vp']['fh_w_055'])
        dw070_a = float(t_vp['fh_w_070']) - float(anc['vp']['fh_w_070'])
        dbt_a = float(t_vp['brow_tail_vis']) - float(anc['vp']['brow_tail_vis'])
        need_part = (dw055_a > 0.08) or (dw070_a > 0.08) or (dbt_a > 0.08) or (dw055_a < -0.10)
        if not need_part:
            continue

        lat_candidates = []
        base_cfg = {k: {ak: list(av) if isinstance(av, list) else av for ak, av in v.items()} for k, v in anc['cfg'].items()}
        fr_cur = base_cfg.get(front_root, dict(pos=[0.0, 0.0, 0.0], scl=[1.0, 1.0, 1.0], rot=[0.0, 0.0, 0.0], len=1.0))

        # 1. Root lateral width scaling (works even without L/R child bundle bones)
        sx_list = (1.03, 1.06) if (dw055_a > 0.08 or dw070_a > 0.08) else (0.95, 0.97)
        for sx in sx_list:
            c_sx = {k: {ak: list(av) if isinstance(av, list) else av for ak, av in v.items()} for k, v in base_cfg.items()}
            c_sx[front_root] = {**fr_cur, 'scl': [round(sx, 4), fr_cur['scl'][1], fr_cur['scl'][2]]}
            lat_candidates.append((f'hl_a{anc_idx}_sx_{int(sx*100)}', c_sx))

        # 2. Dual-sign pos / rotZ parting strand spreads
        if left_part and right_part:
            dy_lift = 0.008 if dbt_a > 0.08 else 0.0
            dx_vals = (0.015, 0.030) if anc_idx == 0 else (0.020,)
            rz_vals = (4.0, 8.0) if anc_idx == 0 else (5.0,)
            for sgn in (1.0, -1.0):
                s_lbl = 'p' if sgn > 0 else 'n'
                for dx in dx_vals:
                    c_pos = {k: {ak: list(av) if isinstance(av, list) else av for ak, av in v.items()} for k, v in base_cfg.items()}
                    c_pos[left_part] = dict(pos=[round(sgn * dx, 4), dy_lift, 0.0], scl=[1.0, 1.0, 1.0], rot=[0.0, 0.0, 0.0], len=1.0)
                    c_pos[right_part] = dict(pos=[round(-sgn * dx, 4), dy_lift, 0.0], scl=[1.0, 1.0, 1.0], rot=[0.0, 0.0, 0.0], len=1.0)
                    lat_candidates.append((f'hl_a{anc_idx}_part_{s_lbl}_{int(dx*1000)}', c_pos))
                for rz in rz_vals:
                    c_rot = {k: {ak: list(av) if isinstance(av, list) else av for ak, av in v.items()} for k, v in base_cfg.items()}
                    c_rot[left_part] = dict(pos=[0.0, dy_lift, 0.0], scl=[1.0, 1.0, 1.0], rot=[0.0, 0.0, round(sgn * rz, 2)], len=1.0)
                    c_rot[right_part] = dict(pos=[0.0, dy_lift, 0.0], scl=[1.0, 1.0, 1.0], rot=[0.0, 0.0, round(-sgn * rz, 2)], len=1.0)
                    lat_candidates.append((f'hl_a{anc_idx}_prot_{s_lbl}_{int(rz*10)}', c_rot))

        for l_tag, cfg_l in lat_candidates:
            res = _eval_cfg(l_tag, cfg_l)
            ok, why = _valid(res)
            sc = _obj(res)
            traces.append(dict(tag=res['tag'], ok=ok, why=why, obj=round(sc, 4), hl=round(res['hl'], 4), fh_shape=round(res['fh_shape'], 4),
                               vis_up=round(float(res['vp']['visible_upper_third']), 4), ens=round(res['ens'], 4), **res['art']))
            if ok and sc > best_obj + 0.005:
                best = res
                best_obj = sc

    # Final acceptance check + auto-rollback
    accepted = bool(
        best['cfg']
        and (
            (best['hl'] >= base_hl + 0.015)
            or (best['fh_shape'] >= base_fhs + 0.030 and best['hl'] >= base_hl - 0.005)
        )
    )
    if accepted:
        apply_hair_abmx(best['cfg'], request_fn=request_fn, reset_bones=owned_bones)
        time.sleep(0.25)
        return best['cfg'], dict(
            accepted=True,
            du=round(du, 4),
            base_hl=round(base_hl, 4),
            best_hl=round(best['hl'], 4),
            base_fh_shape=round(base_fhs, 4),
            best_fh_shape=round(best['fh_shape'], 4),
            base_vis_up=round(float(base['vp']['visible_upper_third']), 4),
            best_vis_up=round(float(best['vp']['visible_upper_third']), 4),
            base_art=base_art,
            best_art=best['art'],
            traces=traces,
        )

    reset_hair_abmx(owned_bones, request_fn=request_fn)
    time.sleep(0.22)
    return {}, dict(
        accepted=False,
        rolled_back=True,
        du=round(du, 4),
        base_hl=round(base_hl, 4),
        best_hl=round(best['hl'], 4),
        base_fh_shape=round(base_fhs, 4),
        best_fh_shape=round(best['fh_shape'], 4),
        traces=traces,
    )
