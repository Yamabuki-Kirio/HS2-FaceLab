"""V3 Stage A: Photo-Driven Photorealistic Iris, Catchlight, & Ocular Geometry Studio."""
from collections import OrderedDict
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from . import identity, appearance, face_v2, face_overlay
from .vision import detectors, image

_AEG_CACHE = OrderedDict()

# Standard MediaPipe 468 periocular contour indices
_LEFT_EYE = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
_RIGHT_EYE = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]


def _robust_rgb_median(px, lo_p=15, hi_p=85, fallback=np.array([45.0, 28.0, 22.0], np.float32)):
    if px is None or len(px) == 0:
        return fallback.copy()
    luma = px @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    lo, hi = np.percentile(luma, lo_p), np.percentile(luma, hi_p)
    sel = px[(luma >= lo) & (luma <= hi)]
    if len(sel) < 3:
        sel = px
    return np.median(sel, axis=0).astype(np.float32)


def extract_eye_profile(target_rgb):
    """Extract iris palette (limbal/mid/inner), pupil ratio, size/coverage, catchlight, & sclera luma."""
    res = detectors()[1].process(target_rgb).multi_face_landmarks or []
    if len(res) != 1:
        raise ValueError('无法定位目标眼部关键点')
    h, w = target_rgb.shape[:2]
    pts = np.array([(lm.x * w, lm.y * h) for lm in res[0].landmark], dtype=np.float32)

    limbal_px, mid_px, inner_px, core_px, sclera_px = [], [], [], [], []
    width_ratios, height_ratios, v_offsets, covs, lash_strs, eye_areas, dark_irises = [], [], [], [], [], [], []
    hl_offsets, hl_lumas = [], []

    ipd = max(20.0, float(np.linalg.norm(pts[473] - pts[468])))
    gray_full = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2GRAY)
    L_cie = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) / 2.55
    ck_vals = []
    for idx in (205, 50, 425, 280):
        cx_k, cy_k = int(round(pts[idx, 0])), int(round(pts[idx, 1]))
        if 4 <= cx_k < w - 4 and 4 <= cy_k < h - 4:
            ck_vals.append(L_cie[cy_k - 3:cy_k + 4, cx_k - 3:cx_k + 4].reshape(-1))
    cheek_L_med = float(np.median(np.concatenate(ck_vals))) if ck_vals else 70.0

    specs = [
        (468, 469, 471, 33, 133, 159, 145, _LEFT_EYE, [246, 161, 160, 159, 158, 157, 173]),
        (473, 474, 476, 362, 263, 386, 374, _RIGHT_EYE, [398, 384, 385, 386, 387, 388, 466]),
    ]
    for c_idx, e1, e2, c_in, c_out, u_lid, l_lid, poly_idx, lash_idx in specs:
        cx, cy = float(pts[c_idx, 0]), float(pts[c_idx, 1])
        rad = max(4.0, 0.5 * float(np.linalg.norm(pts[e1] - pts[e2])))
        eye_w = max(8.0, float(np.linalg.norm(pts[c_in] - pts[c_out])))
        eye_h = max(3.0, abs(float(pts[l_lid, 1] - pts[u_lid, 1])))
        mid_lid_y = 0.5 * (float(pts[u_lid, 1]) + float(pts[l_lid, 1]))

        width_ratios.append((2.0 * rad) / eye_w)
        height_ratios.append((2.0 * rad) / eye_h)
        v_offsets.append((cy - mid_lid_y) / eye_h)
        covs.append(float(np.clip((float(pts[u_lid, 1]) - (cy - rad)) / (2.0 * rad), 0.0, 0.8)))

        lm = np.zeros((h, w), dtype=np.uint8)
        cv2.polylines(lm, [np.round(pts[lash_idx]).astype(np.int32)], False, 1, thickness=3)
        if np.any(lm > 0):
            lash_strs.append(max(0.0, cheek_L_med - float(np.percentile(L_cie[lm > 0], 25))) / max(cheek_L_med, 20.0))

        x0, x1 = max(0, int(cx - rad * 1.4)), min(w, int(cx + rad * 1.4) + 1)
        y0, y1 = max(0, int(cy - rad * 1.4)), min(h, int(cy + rad * 1.4) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.hypot(xx - cx, yy - cy) / rad
        patch = target_rgb[y0:y1, x0:x1].astype(np.float32)
        pluma = patch[..., 0] * 0.299 + patch[..., 1] * 0.587 + patch[..., 2] * 0.114

        eye_mask = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        tmp_u8 = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillPoly(tmp_u8, [np.round(pts[poly_idx] - np.array([x0, y0])).astype(np.int32)], 1)
        eye_mask = tmp_u8 > 0
        eye_areas.append(float(eye_mask.sum()) / (ipd * ipd))
        dark_irises.append(float((eye_mask & (gray_full[y0:y1, x0:x1] < 85)).sum()) / (ipd * ipd))

        # Sample illuminated lower-mid iris pixels (avoid deep upper-lid shadow & specular glints)
        illu = (pluma <= 185.0) & ((yy - cy) >= -0.25 * rad)
        limbal_px.append(patch[eye_mask & (rr >= 0.72) & (rr <= 0.95) & (pluma <= 185.0)])
        mid_sel = patch[eye_mask & (rr >= 0.40) & (rr <= 0.76) & illu]
        if len(mid_sel) < 6:
            mid_sel = patch[eye_mask & (rr >= 0.40) & (rr <= 0.76)]
        mid_px.append(mid_sel)
        in_sel = patch[eye_mask & (rr >= 0.26) & (rr <= 0.45) & illu]
        if len(in_sel) < 4:
            in_sel = patch[eye_mask & (rr >= 0.26) & (rr <= 0.45)]
        inner_px.append(in_sel)
        core_px.append(patch[eye_mask & (rr <= 0.26)])
        sclera_px.append(patch[eye_mask & (rr >= 1.05)])

        # Catchlight peak inside inner-upper iris disk (avoid sclera/eyelid edge)
        iris_win = eye_mask & (rr <= 0.72) & ((yy - cy) <= 0.10 * rad)
        if np.any(iris_win):
            masked_l = np.where(iris_win, pluma, -1.0)
            py_m, px_m = np.unravel_index(int(np.argmax(masked_l)), masked_l.shape)
            max_l = float(masked_l[py_m, px_m])
            if max_l > 95.0:
                hl_offsets.append(((x0 + px_m - cx) / rad, (y0 + py_m - cy) / rad))
                hl_lumas.append(max_l)

    limbal_rgb = _robust_rgb_median(np.vstack([p for p in limbal_px if len(p)]), lo_p=8, hi_p=45, fallback=np.array([22, 14, 12], np.float32))
    mid_rgb = _robust_rgb_median(np.vstack([p for p in mid_px if len(p)]), lo_p=40, hi_p=85, fallback=np.array([58, 34, 24], np.float32))
    inner_rgb = _robust_rgb_median(np.vstack([p for p in inner_px if len(p)]), lo_p=40, hi_p=85, fallback=np.array([72, 42, 28], np.float32))

    # Preserve rich natural dark/warm-brown iris chromaticity; lift dark-brown above crushed black
    mid_l = float(mid_rgb @ np.array([0.299, 0.587, 0.114]))
    chroma = float(mid_rgb.max() - mid_rgb.min())
    l_floor = 42.0 if chroma >= 5.0 else 32.0
    if mid_l < l_floor:
        mid_rgb = np.clip(mid_rgb * (l_floor / max(mid_l, 10.0)), 0, 255)
        mid_l = l_floor
    inner_l = float(inner_rgb @ np.array([0.299, 0.587, 0.114]))
    if inner_l < mid_l * 1.08:
        inner_rgb = np.clip(mid_rgb * np.array([1.18, 1.14, 1.06], np.float32), 0, 255)
    limbal_rgb = np.clip(np.minimum(limbal_rgb, mid_rgb * 0.52), 10.0, 72.0)

    sc_all = np.vstack([p for p in sclera_px if len(p)]) if any(len(p) for p in sclera_px) else np.empty((0, 3), np.float32)
    sc_luma = float(np.percentile(sc_all @ np.array([0.299, 0.587, 0.114]), 75)) if len(sc_all) >= 6 else 185.0
    sc_rgb = _robust_rgb_median(sc_all, lo_p=45, hi_p=88, fallback=np.array([218, 212, 210], np.float32)) if len(sc_all) >= 6 else np.array([218.0, 212.0, 210.0], np.float32)

    # Estimate pupil size fraction from core vs mid luma contrast
    core_all = np.vstack([p for p in core_px if len(p)]) if any(len(p) for p in core_px) else np.empty((0, 3), np.float32)
    pupil_ratio = 0.40
    if len(core_all) >= 4:
        core_l = float(np.percentile(core_all @ np.array([0.299, 0.587, 0.114]), 25))
        if core_l < mid_l * 0.75:
            pupil_ratio = 0.39

    iris_warmth = float(np.clip((mid_rgb[0] - mid_rgb[2]) / max(mid_l, 20.0), -0.3, 1.2))
    limbal_darkness = float(np.clip(1.0 - float(limbal_rgb @ np.array([0.299, 0.587, 0.114])) / max(mid_l, 20.0), 0.25, 0.88))

    hl_xy = tuple(np.mean(hl_offsets, axis=0).tolist()) if hl_offsets else (-0.24, -0.26)
    hl_peak = float(np.mean(hl_lumas)) if hl_lumas else 220.0

    return dict(
        limbal_rgb=limbal_rgb.round(1).tolist(),
        iris_outer_rgb=limbal_rgb.round(1).tolist(),
        iris_mid_rgb=mid_rgb.round(1).tolist(),
        iris_inner_rgb=inner_rgb.round(1).tolist(),
        iris_warmth=round(iris_warmth, 3),
        limbal_darkness=round(limbal_darkness, 3),
        pupil_ratio=float(pupil_ratio),
        iris_width_ratio=float(np.mean(width_ratios)),
        iris_height_ratio=float(np.mean(height_ratios)),
        iris_vert_offset=float(np.mean(v_offsets)),
        upper_lid_iris_cov=float(np.mean(covs)) if covs else 0.18,
        lash_edge_strength=float(np.mean(lash_strs)) if lash_strs else 0.45,
        eye_area=float(np.mean(eye_areas)) if eye_areas else 0.054,
        dark_iris_area=float(np.mean(dark_irises)) if dark_irises else 0.030,
        catchlight=dict(x=float(hl_xy[0]), y=float(hl_xy[1]), peak_luma=hl_peak),
        sclera_luma=sc_luma,
        sclera_rgb=sc_rgb.round(1).tolist(),
        aegyosal=extract_aegyosal_profile(target_rgb),
    )


def extract_aegyosal_profile(rgb):
    """Measure under-eye aegyo-sal (卧蚕) vertical cushion relief & lower crease depth in 512x512 IPD frame."""
    key = identity.image_key(rgb)
    hit, cached = identity.cache_get(_AEG_CACHE, key)
    if hit:
        return dict(cached)
    fallback = dict(fold_depth=6.0, roll_relief=2.0, peak_dy=4, trough_dy=10, strength=0.0)
    aligned = identity._align_512(rgb)
    if aligned is None:
        identity.cache_put(_AEG_CACHE, key, dict(fallback))
        return fallback
    res = detectors()[1].process(aligned).multi_face_landmarks or []
    if not res:
        identity.cache_put(_AEG_CACHE, key, dict(fallback))
        return fallback
    pts = np.array([(lm.x * 512.0, lm.y * 512.0) for lm in res[0].landmark], dtype=np.float32)
    lab_l = cv2.cvtColor(aligned, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)

    strip = []
    for dy in range(0, 27):
        vals = []
        for idx in (145, 374):
            cx = int(round(np.clip(pts[idx, 0], 10, 501)))
            cy = int(round(np.clip(pts[idx, 1] + dy, 2, 509)))
            vals.append(float(lab_l[cy - 1:cy + 2, cx - 9:cx + 10].mean()))
        strip.append(float(np.mean(vals)))

    cheek_l = float(np.mean(strip[22:27]))
    peak_rel = int(np.argmax(strip[2:9]))
    peak_dy = 2 + peak_rel
    crest_l = float(strip[peak_dy])
    trough_start = max(peak_dy + 2, 7)
    trough_rel = int(np.argmin(strip[trough_start:19]))
    trough_dy = trough_start + trough_rel
    trough_l = float(strip[trough_dy])

    fold_depth = max(0.0, cheek_l - trough_l)
    roll_relief = max(0.0, crest_l - trough_l)
    strength = float(np.clip((fold_depth - 6.0) / 22.0, 0.0, 1.0))
    out_aeg = dict(
        fold_depth=round(fold_depth, 2),
        roll_relief=round(roll_relief, 2),
        peak_dy=int(peak_dy),
        trough_dy=int(trough_dy),
        strength=round(strength, 3),
    )
    identity.cache_put(_AEG_CACHE, key, dict(out_aeg))
    return out_aeg


def _calibrate_uv_circle(tpl_eye_path=None, size=512):
    """Return iris UV (cx, cy, radius) calibrated from live/template eye texture."""
    # Measured from v3_tpl_pupil_live.png: B>128 spans [115..394] -> cx=254.5, cy=254.5, R=139.5px
    cx, cy, radius = (size - 1) * 0.498, (size - 1) * 0.498, 140.0 * (size / 512.0)
    if tpl_eye_path and Path(tpl_eye_path).exists():
        im = cv2.imread(str(tpl_eye_path), cv2.IMREAD_UNCHANGED)
        if im is not None and im.shape[0] == im.shape[1]:
            scale = size / float(im.shape[0])
            b = im[..., 0]
            # For pupil_live channel-packed UV: B>128 isolates core iris disk cleanly
            ys, xs = np.where(b > 128)
            if len(xs) > 50 and (xs.max() - xs.min()) < im.shape[1] * 0.90:
                cx = 0.5 * (xs.min() + xs.max()) * scale
                cy = 0.5 * (ys.min() + ys.max()) * scale
                radius = 0.25 * ((xs.max() - xs.min()) + (ys.max() - ys.min())) * scale
    return float(cx), float(cy), float(radius)


def synthesize_eye_under(eye_profile, out_under_png, tpl_live_path=None, size=512, g_max=0.18):
    """Synthesize HS2 channel-packed EyeUnder (R=iris mask/stroma/limbal, G=lower glow, B=alpha)."""
    cx, cy, radius = _calibrate_uv_circle(tpl_live_path, size=size)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    rn = np.hypot(dx, dy) / max(radius, 1.0)
    theta = np.arctan2(dy, dx)

    b_mask = np.clip((1.015 - rn) / 0.055, 0.0, 1.0)
    pr_r = float(eye_profile.get('pupil_ratio', 0.39))

    rng = np.random.default_rng(42)
    fibers = np.zeros_like(theta, dtype=np.float32)
    for freq, amp in ((18, 0.34), (37, 0.28), (71, 0.22), (113, 0.16)):
        phase = float(rng.uniform(0, 2 * np.pi))
        fibers += amp * np.sin(freq * theta + phase + 1.8 * rn)

    stroma_zone = np.clip((rn - pr_r * 1.04) / 0.14, 0.0, 1.0) * np.clip((0.90 - rn) / 0.12, 0.0, 1.0)
    limbal_atten = 1.0 - 0.48 * np.clip((rn - 0.78) / 0.18, 0.0, 1.0)
    pupil_core = np.clip((pr_r + 0.04 - rn) / 0.075, 0.0, 1.0)
    lid_ao = np.clip((-dy / max(radius, 1.0) - 0.18) / 0.70, 0.0, 1.0)

    r_mask = (0.92 + 0.08 * fibers * stroma_zone) * limbal_atten
    r_mask = r_mask * (1.0 - pupil_core) + 0.04 * pupil_core
    r_mask *= (1.0 - 0.11 * lid_ao)
    r_mask = np.clip(r_mask, 0.0, 1.0) * b_mask

    lower_arc = np.clip((dy / max(radius, 1.0) - 0.05) / 0.55, 0.0, 1.0) * np.clip((rn - 0.36) / 0.22, 0.0, 1.0) * np.clip((0.90 - rn) / 0.16, 0.0, 1.0)
    g_shine = g_max * lower_arc * (0.65 + 0.35 * np.clip(0.5 + 0.5 * fibers, 0.0, 1.0))

    under_rgba = np.zeros((size, size, 4), dtype=np.uint8)
    under_rgba[..., 0] = np.round(r_mask * 255.0).astype(np.uint8)
    under_rgba[..., 1] = np.round(g_shine * 255.0).astype(np.uint8)
    under_rgba[..., 2] = np.round(b_mask * 255.0).astype(np.uint8)
    under_rgba[..., 3] = 255
    Image.fromarray(under_rgba, 'RGBA').save(out_under_png)
    return out_under_png


def synthesize_eye_textures(
    eye_profile,
    out_under_png,
    out_over_png=None,
    tpl_live_path=None,
    size=512,
    over_alpha=210,
    bake_catchlight=False,
    iris_gain=1.08,
):
    """Synthesize photoreal EyeUnder + multi-ring radial-stroma RGBA EyeOver (calibrated to live PupilTex UV)."""
    synthesize_eye_under(eye_profile, out_under_png, tpl_live_path=tpl_live_path, size=size, g_max=0.20)
    if out_over_png is None:
        return out_under_png, None

    cx, cy, radius = _calibrate_uv_circle(tpl_live_path, size=size)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    rn = np.hypot(dx, dy) / max(radius, 1.0)
    theta = np.arctan2(dy, dx)

    rng = np.random.default_rng(42)
    limbal = np.array(eye_profile.get('iris_outer_rgb', eye_profile['limbal_rgb']), dtype=np.float32) * float(iris_gain)
    mid = np.array(eye_profile['iris_mid_rgb'], dtype=np.float32) * float(iris_gain)
    inner = np.array(eye_profile['iris_inner_rgb'], dtype=np.float32) * float(iris_gain)
    pr_r = float(eye_profile.get('pupil_ratio', 0.39))
    warmth = float(eye_profile.get('iris_warmth', 0.25))
    limbal_dk = float(eye_profile.get('limbal_darkness', 0.55))

    # Multi-frequency radial stroma fibers & organic iris crypts
    fibers = np.zeros_like(theta, dtype=np.float32)
    for freq, amp in ((19, 0.30), (41, 0.28), (79, 0.24), (127, 0.18)):
        phase = float(rng.uniform(0, 2 * np.pi))
        wobble = 2.4 * rn + 0.35 * np.sin(7.0 * theta + phase)
        fibers += amp * np.sin(freq * theta + phase + wobble)
    crypts = 0.5 + 0.5 * np.sin(13.0 * theta + 4.5 * rn) * np.cos(17.0 * theta - 3.2 * rn)
    stroma_zone = np.clip((rn - pr_r * 1.03) / 0.12, 0.0, 1.0) * np.clip((0.92 - rn) / 0.14, 0.0, 1.0)
    fiber_mod = 1.0 + (0.20 * fibers + 0.08 * (crypts - 0.5)) * stroma_zone

    # Subtle inner collarette halo + smooth 3-zone limbal/mid/inner transition
    collarette = np.exp(-((rn - (pr_r + 0.15)) / 0.09) ** 2)
    w_limbal = np.clip((rn - 0.72) / 0.20, 0.0, 1.0) * limbal_dk
    w_inner = np.clip((0.56 - rn) / 0.20, 0.0, 1.0)
    base_rgb = inner[None, None, :] * w_inner[..., None] + mid[None, None, :] * (1.0 - w_inner[..., None])
    iris_rgb = base_rgb * (1.0 - w_limbal[..., None]) + (limbal * 0.78)[None, None, :] * w_limbal[..., None]
    iris_rgb = iris_rgb * fiber_mod[..., None] + collarette[..., None] * np.array([10.0, 6.0, 2.0], np.float32) * max(0.15, warmth + 0.2)

    # Bidirectional translucent lower-arc scatter light bounce
    lower_arc = np.clip((dy / max(radius, 1.0) - 0.06) / 0.50, 0.0, 1.0) * np.clip((rn - 0.35) / 0.20, 0.0, 1.0) * np.clip((0.88 - rn) / 0.16, 0.0, 1.0)
    bounce_col = np.clip(mid * 0.36 + np.array([8.0, 5.0, 2.0], np.float32) * max(0.15, warmth + 0.2), 2.0, 36.0)
    iris_rgb += lower_arc[..., None] * bounce_col[None, None, :] * (0.70 + 0.30 * np.clip(0.5 + 0.5 * fibers, 0.0, 1.0))[..., None]

    # Deep dark pupil core + soft upper-lid cast AO (let HS2 live corneal specular provide catchlight!)
    pupil_core = np.clip((pr_r + 0.04 - rn) / 0.075, 0.0, 1.0)
    iris_rgb = iris_rgb * (1.0 - pupil_core[..., None]) + np.array([8.0, 7.0, 8.0], dtype=np.float32)[None, None, :] * pupil_core[..., None]
    lid_ao = np.clip((-dy / max(radius, 1.0) - 0.14) / 0.70, 0.0, 1.0)
    iris_rgb *= (1.0 - 0.24 * lid_ao[..., None])

    if bake_catchlight:
        cl = eye_profile.get('catchlight', {})
        clx = float(np.clip(cl.get('x', -0.26), -0.38, 0.38))
        cly = float(np.clip(cl.get('y', -0.24), -0.36, -0.08))
        if abs(clx) < 0.08:
            clx = -0.26
        hlx, hly = cx + clx * radius, cy + cly * radius
        d_hl = np.hypot(xx - hlx, yy - hly) / max(0.065 * radius, 1.0)
        hl_dot = np.exp(-2.1 * (d_hl ** 2))
        hl_sub = np.exp(-3.0 * ((np.hypot(xx - (cx - 0.65 * (hlx - cx)), yy - (cy + 0.28 * radius)) / max(0.036 * radius, 1.0)) ** 2))
        spec = np.clip(0.90 * hl_dot + 0.28 * hl_sub, 0.0, 0.92)[..., None]
        iris_rgb = iris_rgb * (1.0 - spec) + np.array([252.0, 250.0, 248.0], np.float32) * spec

    # Strictly feather inside PupilTex iris bounds (zero sclera spill!)
    alp = np.clip((0.97 - rn) / 0.07, 0.0, 1.0) * float(over_alpha)
    over_rgba = np.zeros((size, size, 4), dtype=np.uint8)
    over_rgba[..., :3] = np.round(np.clip(iris_rgb, 0.0, 255.0)).astype(np.uint8)
    over_rgba[..., 3] = np.round(np.clip(alp, 0.0, 255.0)).astype(np.uint8)
    Image.fromarray(over_rgba, 'RGBA').save(out_over_png)
    return out_under_png, out_over_png


def _crop_eyes_rgb(rgb):
    aligned = identity._align_512(rgb)
    if aligned is None:
        return None
    return aligned[192:268, 138:374]


def _eye_contour_error(target_rgb, cand_rgb):
    """Measure normalized 16-point upper/lower eyelid contour & aspect ratio error in aligned 512x512 frame."""
    al_t = identity._align_512(target_rgb)
    al_c = identity._align_512(cand_rgb)
    if al_t is None or al_c is None:
        return 0.0
    det = detectors()[1]
    rt = det.process(al_t).multi_face_landmarks or []
    rc = det.process(al_c).multi_face_landmarks or []
    if not rt or not rc:
        return 0.0
    pt = np.array([(lm.x * 512.0, lm.y * 512.0) for lm in rt[0].landmark], dtype=np.float32)
    pc = np.array([(lm.x * 512.0, lm.y * 512.0) for lm in rc[0].landmark], dtype=np.float32)

    l_idx = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
    r_idx = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]

    def _norm_ring(pts, idx, c0, c1):
        w = max(float(np.linalg.norm(pts[c1] - pts[c0])), 12.0)
        ctr = 0.5 * (pts[c0] + pts[c1])
        return (pts[idx] - ctr) / w, w

    lt, lw_t = _norm_ring(pt, l_idx, 33, 133)
    lc, lw_c = _norm_ring(pc, l_idx, 33, 133)
    rt_ring, rw_t = _norm_ring(pt, r_idx, 362, 263)
    rc_ring, rw_c = _norm_ring(pc, r_idx, 362, 263)

    l2 = 0.5 * (
        float(np.mean(np.linalg.norm(lc - lt, axis=1)))
        + float(np.mean(np.linalg.norm(rc_ring - rt_ring, axis=1)))
    )
    t_ar_l = float(abs(pt[145, 1] - pt[159, 1])) / lw_t
    c_ar_l = float(abs(pc[145, 1] - pc[159, 1])) / lw_c
    t_ar_r = float(abs(pt[374, 1] - pt[386, 1])) / rw_t
    c_ar_r = float(abs(pc[374, 1] - pc[386, 1])) / rw_c
    ar_err = 0.6 * (abs(c_ar_l - t_ar_l) + abs(c_ar_r - t_ar_r))
    return float(l2 + ar_err)


def eye_focus_score(target_rgb, cand_rgb, target_prof, emb_t, include_aegyosal=False):
    """Measure eye likeness using aligned ocular gradient/patch + Dual-Identity + iris proportion."""
    emb_c = identity.dual_embedding(cand_rgb)
    ds = identity.dual_similarity(emb_c, emb_t)
    reg = identity.regional_scores(target_rgb, cand_rgb)
    if ds is None or reg is None:
        return -10.0, dict(sface=0.0, arcface=0.0, ensemble=0.0), 0.0

    # Periocular patch structural cosine & iris coverage penalty
    ec = _crop_eyes_rgb(cand_rgb)
    et = _crop_eyes_rgb(target_rgb)
    luma_corr = 0.0
    if ec is not None and et is not None:
        eg_t = cv2.cvtColor(et, cv2.COLOR_RGB2GRAY).astype(np.float32)
        eg_c = cv2.cvtColor(ec, cv2.COLOR_RGB2GRAY).astype(np.float32)
        eg_t = (eg_t - eg_t.mean()) / max(float(eg_t.std()), 1.0)
        eg_c = (eg_c - eg_c.mean()) / max(float(eg_c.std()), 1.0)
        luma_corr = float(np.mean(eg_t * eg_c))

    size_pen = 0.0
    iris_col_pen = 0.0
    hl_bonus = 0.0
    aeg_pen = 0.0
    try:
        cp = extract_eye_profile(cand_rgb)
        size_pen = (
            abs(cp['iris_width_ratio'] - target_prof['iris_width_ratio']) * 1.4
            + abs(cp['iris_vert_offset'] - target_prof['iris_vert_offset']) * 2.2
            + abs(cp['iris_height_ratio'] - target_prof['iris_height_ratio']) * 0.6
            + abs(cp.get('upper_lid_iris_cov', 0.18) - target_prof.get('upper_lid_iris_cov', 0.18)) * 1.2
            + abs(cp.get('lash_edge_strength', 0.45) - target_prof.get('lash_edge_strength', 0.45)) * 0.55
            + abs(cp.get('eye_area', 0.054) - target_prof.get('eye_area', 0.054)) * 8.0
            + abs(cp.get('dark_iris_area', 0.030) - target_prof.get('dark_iris_area', 0.030)) * 10.0
        )
        t_mid = np.array(target_prof['iris_mid_rgb'], dtype=np.float32) / max(float(target_prof['sclera_luma']), 80.0)
        c_mid = np.array(cp['iris_mid_rgb'], dtype=np.float32) / max(float(cp['sclera_luma']), 80.0)
        iris_col_pen = float(np.linalg.norm(c_mid - t_mid))
        t_cl = target_prof.get('catchlight', {})
        c_cl = cp.get('catchlight', {})
        t_peak = float(t_cl.get('peak_luma', 0.0))
        c_peak = float(c_cl.get('peak_luma', 0.0))
        if t_peak > 130.0:
            lum_sim = 1.0 - min(1.0, abs(c_peak - t_peak) / 90.0)
            pos_err = float(np.hypot(float(c_cl.get('x', 0.0)) - float(t_cl.get('x', 0.0)),
                                     float(c_cl.get('y', 0.0)) - float(t_cl.get('y', 0.0))))
            pos_sim = 1.0 - min(1.0, pos_err / 0.45)
            hl_bonus = 0.032 * (0.55 * lum_sim + 0.45 * pos_sim) - 0.012
        t_aeg = target_prof.get('aegyosal', {}) if include_aegyosal else None
        c_aeg = cp.get('aegyosal', {}) if include_aegyosal else None
        if t_aeg and c_aeg:
            aeg_pen = (
                abs(float(c_aeg.get('fold_depth', 6.0)) - float(t_aeg.get('fold_depth', 6.0))) / 30.0
                + 0.5 * abs(float(c_aeg.get('roll_relief', 2.0)) - float(t_aeg.get('roll_relief', 2.0))) / 18.0
            )
    except ValueError:
        size_pen = 0.25
        iris_col_pen = 0.15

    contour_err = _eye_contour_error(target_rgb, cand_rgb)
    eye_reg = float(reg['eyes'])
    obj = (
        0.68 * float(ds['ensemble'])
        + 0.18 * eye_reg
        + 0.10 * luma_corr
        + hl_bonus
        - 0.10 * size_pen
        - 0.08 * iris_col_pen
        - 0.18 * contour_err
        - (0.10 * aeg_pen if include_aegyosal else 0.0)
    )
    return obj, ds, eye_reg


def _gaze_catchlight_score(target_prof, cand_rgb, ds, eye_reg):
    """Score post-eyelid vertical gaze & catchlight match without letting full-face drift drop iris position."""
    try:
        cp = extract_eye_profile(cand_rgb)
    except ValueError:
        return -1.0
    v_err = abs(float(cp['iris_vert_offset']) - float(target_prof['iris_vert_offset']))
    t_cl = target_prof.get('catchlight', {})
    c_cl = cp.get('catchlight', {})
    t_peak = float(t_cl.get('peak_luma', 0.0))
    c_peak = float(c_cl.get('peak_luma', 0.0))
    if t_peak > 130.0:
        lum_sim = 1.0 - min(1.0, abs(c_peak - t_peak) / 90.0)
        pos_err = float(np.hypot(float(c_cl.get('x', 0.0)) - float(t_cl.get('x', 0.0)),
                                 float(c_cl.get('y', 0.0)) - float(t_cl.get('y', 0.0))))
        pos_sim = 1.0 - min(1.0, pos_err / 0.45)
        cl_sim = 0.55 * lum_sim + 0.45 * pos_sim
    else:
        cl_sim = 0.5
    return float(0.32 * float(ds['ensemble']) + 0.25 * float(eye_reg) - 1.40 * v_err + 0.14 * cl_sim)


def optimize_eyes_live(
    target_rgb,
    init_sliders,
    init_abmx,
    init_ap,
    s0,
    render_fn,
    apply_abmx_fn,
    out_dir,
    eval_hair_ap=None,
    freeze_bones=True,
    refine_eyelids=True,
):
    """Photo-driven Eye & Gaze optimization evaluated with target hair framing & locked bones."""
    import json
    import shutil
    import time

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prof = extract_eye_profile(target_rgb)
    emb_t = identity.dual_embedding(target_rgb)

    hair_keys = {'hairBackId', 'hairFrontId', 'hairSideId', 'hairColor', 'hairSmoothness', 'hairMetallic', 'hairSpecular',
                 'hairFrontPos', 'hairFrontRot', 'hairFrontSpread', 'hairSidePos', 'hairSideRot'}
    def _nohair(ap):
        return {k: v for k, v in ap.items() if k not in hair_keys}

    tpl_live = out_dir.parent / 'v3_tpl_pupil_live.png'
    if not tpl_live.exists():
        from tools.client import WORK
        tpl_live = WORK / 'v3_tpl_pupil_live.png'

    under_rich = out_dir / 'v3_eye_under_rich.png'
    under_crisp = out_dir / 'v3_eye_under_crisp.png'
    over_a140 = out_dir / 'v4_eye_over_a140.png'
    over_a200 = out_dir / 'v4_eye_over_a200.png'
    over_a232 = out_dir / 'v4_eye_over_a232.png'
    synthesize_eye_textures(prof, under_rich, over_a140, tpl_live_path=tpl_live, size=512, over_alpha=140, bake_catchlight=False, iris_gain=1.40)
    synthesize_eye_textures(prof, under_rich, over_a200, tpl_live_path=tpl_live, size=512, over_alpha=200, bake_catchlight=False, iris_gain=1.55)
    synthesize_eye_textures(prof, under_rich, over_a232, tpl_live_path=tpl_live, size=512, over_alpha=232, bake_catchlight=False, iris_gain=1.65)
    synthesize_eye_under(prof, under_crisp, tpl_live_path=tpl_live, size=512, g_max=0.09)

    best_s = init_sliders.copy()
    best_ab = {k: v.copy() for k, v in init_abmx.items()}
    best_ap = dict(init_ap)
    if eval_hair_ap:
        full_seed = dict(best_ap)
        for hk in hair_keys:
            if hk in eval_hair_ap:
                full_seed[hk] = eval_hair_ap[hk]
        appearance.set_appear(full_seed)
        time.sleep(0.55)
        apply_abmx_fn(best_ab)

    pw_init = float(np.clip(best_ap.get('pupilW', 0.62), 0.56, 0.72))
    py_init = float(np.clip(0.53 - prof['iris_vert_offset'] * 0.65, 0.48, 0.60))
    cl = prof['catchlight']
    hl_photo = [
        float(np.clip(0.50 + cl['x'] * 0.25, 0.36, 0.64)),
        float(np.clip(0.50 - cl['y'] * 0.25, 0.36, 0.64)),
        0.50,
        0.50,
    ]
    sclera_tint = float(np.clip(0.96 + (prof['sclera_luma'] - 180.0) / 1000.0, 0.96, 1.00))

    eval_idx = [0]
    cur_u = ['UNSET']
    cur_o = ['UNSET']
    history = []

    def evaluate_state(tag, s_val, ab_val, ap_val, u_png, o_png=None, include_aegyosal=False):
        eval_idx[0] += 1
        u_str = str(u_png) if u_png is not None else None
        o_str = str(o_png) if o_png is not None else None
        if cur_u[0] != u_str:
            face_overlay.set_overlay(u_png, mode='eyeunder')
            cur_u[0] = u_str
        if cur_o[0] != o_str:
            face_overlay.set_overlay(o_png, mode='eyeover')
            cur_o[0] = o_str
        appearance.set_appear(_nohair(ap_val))
        if not freeze_bones:
            apply_abmx_fn(ab_val)
        p = render_fn(f'v3e_{eval_idx[0]}_{tag}', s_val, 0.16)
        rr = image(p)
        obj, ds, eye_reg = eye_focus_score(target_rgb, rr, prof, emb_t, include_aegyosal=include_aegyosal)
        history.append(dict(
            tag=tag, path=str(p), obj=float(obj), ens=float(ds['ensemble']),
            arc=float(ds['arcface']), eye_reg=float(eye_reg),
            u_png=u_str, o_png=o_str, ap=dict(_nohair(ap_val)), sliders=s_val.tolist(),
        ))
        return obj, ds, eye_reg

    def _accept(o, ds, cur_best_obj, cur_best_ds, margin=0.0005, ens_tol=0.0004):
        if float(ds['ensemble']) < float(cur_best_ds['ensemble']) - ens_tol:
            return False
        return o > cur_best_obj + margin

    init_obj, init_ds, init_ereg = evaluate_state('init_v2', best_s, best_ab, best_ap, None, None)
    best_obj = init_obj
    best_ds = dict(init_ds)
    best_ereg = init_ereg
    best_u = None
    best_o = None
    chosen_mode = 'init_v2'

    # 1. Compare EyeUnder-only vs EyeUnder + RGBA EyeOver across calibrated strength/emission
    base_mid = np.array(prof['iris_mid_rgb'], dtype=np.float32) / 255.0
    for mtag, up in (('u_rich', under_rich), ('u_crisp', under_crisp)):
        for g in (1.30, 1.65, 2.05):
            pc = np.clip(base_mid * g, 0.18, 0.94)
            pc = [round(float(x), 4) for x in pc] + [1.0]
            cand_ap = dict(best_ap)
            cand_ap.update(dict(
                pupilId=2, pupilColor=pc, pupilW=pw_init, pupilH=round(pw_init * 0.96, 4),
                pupilY=py_init, pupilEmission=0.0, blackId=0, blackColor=[0.04, 0.03, 0.03, 1.0],
                blackW=0.50, blackH=0.50, whiteColor=[sclera_tint, sclera_tint, sclera_tint, 1.0],
            ))
            o, ds, er = evaluate_state(f'{mtag}_g{int(g*100)}', best_s, best_ab, cand_ap, up, None)
            if _accept(o, ds, best_obj, best_ds, margin=0.0004):
                best_obj, best_ds, best_ereg = o, ds, er
                best_ap = cand_ap
                best_u, best_o = up, None
                chosen_mode = f'{mtag}_g{int(g*100)}'

    for otag, op, pe in (('eo_a140', over_a140, 0.0), ('eo_a200', over_a200, 0.02), ('eo_a232', over_a232, 0.04)):
        pc_hi = [round(float(np.clip(x * 1.85, 0.25, 0.92)), 4) for x in base_mid] + [1.0]
        cand_ap = dict(best_ap)
        cand_ap.update(dict(
            pupilId=2, pupilColor=pc_hi, pupilW=pw_init, pupilH=round(pw_init * 0.96, 4),
            pupilY=py_init, pupilEmission=pe, blackId=0, blackColor=[0.04, 0.03, 0.03, 1.0],
            blackW=0.50, blackH=0.50, whiteColor=[sclera_tint, sclera_tint, sclera_tint, 1.0],
        ))
        o, ds, er = evaluate_state(otag, best_s, best_ab, cand_ap, under_rich, op)
        if _accept(o, ds, best_obj, best_ds, margin=0.0004):
            best_obj, best_ds, best_ereg = o, ds, er
            best_ap = cand_ap
            best_u, best_o = under_rich, op
            chosen_mode = otag

    changes = [f'mode={chosen_mode}']

    # 2. Coordinate sweeps for natural eye parameters
    ap_sweeps = [
        ('blackW', [(f'{bw:.2f}', dict(blackW=bw, blackH=bw)) for bw in [0.42, 0.48, 0.54]]),
        ('pupilW', [(f'{pw:.2f}', dict(pupilW=pw, pupilH=round(pw * 0.96, 4))) for pw in [0.56, 0.60, 0.64, 0.68, 0.72]]),
        ('hlLayout', [('photo', dict(hlLayout=hl_photo)), ('center', dict(hlLayout=[0.5, 0.5, 0.5, 0.5]))]),
        ('whiteShadow', [(f'{ws:.2f}', dict(whiteShadowScale=ws)) for ws in [0.06, 0.12, 0.18, 0.24]]),
        ('eyelashes', [(str(el), dict(eyelashesId=el)) for el in [0, 3, 5, 6, 7]]),
        ('crease', [(f'{sid}_{a:.2f}', dict(eyeshadowId=sid, eyeshadowColor=[0.32, 0.22, 0.20, a])) for sid, a in [(0, 0.0), (1, 0.08), (24, 0.08)]]),
    ]
    for gname, cands in ap_sweeps:
        picked = None
        for tag, upd in cands:
            cand = dict(best_ap)
            cand.update(upd)
            if all(cand.get(k) == best_ap.get(k) for k in upd):
                continue
            o, ds, er = evaluate_state(f'{gname}_{tag}'.replace('.', ''), best_s, best_ab, cand, best_u, best_o)
            if _accept(o, ds, best_obj, best_ds, margin=0.0008, ens_tol=0.0008):
                best_obj, best_ds, best_ereg = o, ds, er
                best_ap = cand
                picked = f'{gname}={tag}'
        if picked:
            changes.append(picked)

    # 3. Eyelid-contour-only slider refinement (leaves jaw/cheek/nose/mouth/brow & ABMX untouched)
    if (not freeze_bones) or refine_eyelids:
        for idx in [21, 22, 23, 24, 26, 27, 28, 29, 30]:
            lo = max(0.04, float(init_sliders[idx]) - 0.08, float(s0[idx]) - 0.32)
            hi = min(0.96, float(init_sliders[idx]) + 0.08, float(s0[idx]) + 0.32)
            for sgn in (+1.0, -1.0):
                nv = float(np.clip(best_s[idx] + sgn * 0.04, lo, hi))
                if abs(nv - float(best_s[idx])) < 1e-4:
                    continue
                cs = best_s.copy()
                cs[idx] = nv
                o, ds, er = evaluate_state(f's{idx}', cs, best_ab, best_ap, best_u, best_o)
                if _accept(o, ds, best_obj, best_ds, margin=0.0006, ens_tol=0.0012):
                    best_obj, best_ds, best_ereg, best_s = o, ds, er, cs
                    changes.append(f's{idx}{"+" if sgn > 0 else "-"}')
                    break

    # 3.5 Post-eyelid vertical gaze & catchlight lock (after eyelid arches settle)
    o_gb, ds_gb, er_gb = evaluate_state('gaze_base', best_s, best_ab, best_ap, best_u, best_o)
    best_gaze = _gaze_catchlight_score(prof, image(history[-1]['path']), ds_gb, er_gb)
    for gname, cands in (
        ('pupilY', [(f'{py:.2f}', dict(pupilY=py)) for py in [0.50, 0.52, 0.54, 0.56, 0.58]]),
        ('hlId', [(str(hid), dict(hlId=hid)) for hid in [7, 6, 13, 20, 44]]),
    ):
        picked = None
        for tag, upd in cands:
            cand = dict(best_ap, **upd)
            if all(cand.get(k) == best_ap.get(k) for k in upd):
                continue
            o, ds, er = evaluate_state(f'{gname}_{tag}'.replace('.', ''), best_s, best_ab, cand, best_u, best_o)
            g = _gaze_catchlight_score(prof, image(history[-1]['path']), ds, er)
            if g > best_gaze + 0.002 and float(ds['ensemble']) >= float(best_ds['ensemble']) - 0.015:
                best_gaze, best_obj, best_ds, best_ereg = g, o, ds, er
                best_ap = cand
                picked = f'{gname}={tag}'
        if picked:
            changes.append(picked)

    # 4. Gentle 3D lower-lid normal-map sweep isolated to aeg_pen so core eye & iris remain untouched
    aeg_str = float(prof.get('aegyosal', {}).get('strength', 0.0))
    if aeg_str >= 0.25:
        best_aeg_obj, _, _ = evaluate_state('aeg_base', best_s, best_ab, best_ap, best_u, best_o, include_aegyosal=True)
        picked_aeg = None
        for did, pw in [(0, 0.0), (14, 0.20), (15, 0.18), (15, 0.26), (15, 0.34), (16, 0.22)]:
            cand = dict(best_ap, detailId=did, detailPower=pw)
            if cand.get('detailId') == best_ap.get('detailId') and abs(float(cand.get('detailPower', 0.0)) - float(best_ap.get('detailPower', 0.0))) < 1e-4:
                continue
            tag = f'{did}_{int(pw * 100)}'
            o, ds, er = evaluate_state(f'aegyosal_detail_{tag}', best_s, best_ab, cand, best_u, best_o, include_aegyosal=True)
            if o > best_aeg_obj + 0.0005 and float(ds['ensemble']) >= float(best_ds['ensemble']) - 0.0020:
                best_aeg_obj, best_ds, best_ereg = o, ds, er
                best_ap = cand
                picked_aeg = f'aegyosal_detail={tag}'
        if picked_aeg:
            changes.append(picked_aeg)
    else:
        best_ap['detailId'] = 0
        best_ap['detailPower'] = 0.0

    # Save Top-9 distinct eye candidates for UI Eye 9-Grid
    grid_dir = out_dir / 'eye_grid'
    grid_dir.mkdir(parents=True, exist_ok=True)
    seen_tags = set()
    top9 = []
    for item in sorted(history, key=lambda x: x['obj'], reverse=True):
        if item['tag'] in seen_tags:
            continue
        seen_tags.add(item['tag'])
        idx_g = len(top9)
        dst = grid_dir / f'{idx_g}.png'
        shutil.copyfile(item['path'], dst)
        rec = dict(item)
        rec['path'] = str(dst)
        rec['rank'] = idx_g
        top9.append(rec)
        if len(top9) >= 9:
            break
    (grid_dir / 'grid.json').write_text(json.dumps(top9, ensure_ascii=False, indent=2), encoding='utf8')

    return best_s, best_ab, best_ap, best_u, best_o, dict(
        profile=prof,
        init_obj=float(init_obj),
        best_obj=float(best_obj),
        init_ds=init_ds,
        best_ds=best_ds,
        init_eye_reg=float(init_ereg),
        best_eye_reg=float(best_ereg),
        evals=eval_idx[0],
        changes=changes,
        grid_count=len(top9),
    )
