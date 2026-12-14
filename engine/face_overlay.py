"""Stage 2: Seamless CPU Face Overlay preserving 3D photo micro-shading via global cheek LAB transfer & hair inpaint."""
import struct
import cv2
import numpy as np
from PIL import Image
from scipy.spatial import Delaunay
from tools.client import WORK, request
from .vision import detectors


def read_fuv(path):
    raw = path.read_bytes()
    if raw[:4] != b'FUV1':
        raise ValueError('无效的 FUV 网格文件')
    nv, nt = struct.unpack_from('<ii', raw, 4)
    verts = np.frombuffer(raw, dtype='<f4', count=nv * 5, offset=12).reshape(nv, 5).copy()
    tris = np.frombuffer(raw, dtype='<i4', count=nt * 3, offset=12 + nv * 20).reshape(nt, 3).copy()
    return verts, tris


def _landmarks(rgb):
    res = detectors()[1].process(rgb).multi_face_landmarks or []
    if len(res) != 1:
        raise ValueError('无法定位 468 关键点')
    return np.array([(q.x * rgb.shape[1], q.y * rgb.shape[0]) for q in res[0].landmark], dtype=np.float32)


def warp_photo_to_render(target_rgb, hs2_rgb):
    """Piecewise-affine Delaunay warp of target_rgb onto hs2_rgb 468-landmark frame."""
    pt = _landmarks(target_rgb)
    pr = _landmarks(hs2_rgb)
    h, w = hs2_rgb.shape[:2]

    th, tw = target_rgb.shape[:2]
    corners_r = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1],
                          [w * 0.5, 0], [w - 1, h * 0.5], [w * 0.5, h - 1], [0, h * 0.5]], dtype=np.float32)
    idx5 = [468, 473, 1, 61, 291]
    M, _ = cv2.estimateAffinePartial2D(pr[idx5], pt[idx5])
    corners_t = (np.hstack([corners_r, np.ones((len(corners_r), 1), dtype=np.float32)]) @ M.T).astype(np.float32)
    corners_t[:, 0] = np.clip(corners_t[:, 0], 0, tw - 1)
    corners_t[:, 1] = np.clip(corners_t[:, 1], 0, th - 1)

    pts_r = np.vstack([pr, corners_r])
    pts_t = np.vstack([pt, corners_t])
    tri = Delaunay(pts_r)

    warped = np.zeros((h, w, 3), dtype=np.uint8)
    for simp in tri.simplices:
        sr = pts_r[simp]
        st = pts_t[simp]
        x0, y0 = max(0, int(np.floor(sr[:, 0].min()))), max(0, int(np.floor(sr[:, 1].min())))
        x1, y1 = min(w, int(np.ceil(sr[:, 0].max())) + 1), min(h, int(np.ceil(sr[:, 1].max())) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        tx0, ty0 = max(0, int(np.floor(st[:, 0].min()))), max(0, int(np.floor(st[:, 1].min())))
        tx1, ty1 = min(tw, int(np.ceil(st[:, 0].max())) + 1), min(th, int(np.ceil(st[:, 1].max())) + 1)
        if tx1 <= tx0 or ty1 <= ty0:
            continue
        src_patch = target_rgb[ty0:ty1, tx0:tx1]
        st_loc = (st - np.array([tx0, ty0], dtype=np.float32)).astype(np.float32)
        sr_loc = (sr - np.array([x0, y0], dtype=np.float32)).astype(np.float32)
        A = cv2.getAffineTransform(st_loc, sr_loc)
        patch = cv2.warpAffine(src_patch, A, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        tri_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillConvexPoly(tri_mask, np.round(sr_loc).astype(np.int32), 1)
        dst = warped[y0:y1, x0:x1]
        dst[tri_mask > 0] = patch[tri_mask > 0]

    # Low-resolution smart detail sharpening around eyes/nose/mouth when source face is < 260px wide
    face_px_w = float(np.linalg.norm(pt[454] - pt[234]))
    if face_px_w < 260.0:
        detail_m = np.zeros((h, w), dtype=np.float32)
        for d_idx in ([33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
                      [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382],
                      [98, 97, 2, 326, 327, 278, 344, 440, 4, 220, 115, 48],
                      [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]):
            cv2.fillPoly(detail_m, [np.round(pr[d_idx]).astype(np.int32)], 1.0)
        detail_m = cv2.GaussianBlur(cv2.dilate(detail_m, np.ones((7, 7), np.uint8)), (11, 11), 3.0)[..., None]
        blur_w = cv2.GaussianBlur(warped.astype(np.float32), (0, 0), 1.1)
        sharp = np.clip(warped.astype(np.float32) + 0.32 * (warped.astype(np.float32) - blur_w), 0.0, 255.0)
        warped = np.round(warped.astype(np.float32) * (1.0 - detail_m) + sharp * detail_m).astype(np.uint8)
    return warped, pr


def _preprocess_target(target_rgb):
    """Upscale low-res faces (<260px wide) 2x with Lanczos + gentle bilateral smoothing."""
    try:
        pt = _landmarks(target_rgb)
    except ValueError:
        return target_rgb
    face_px_w = float(np.linalg.norm(pt[454] - pt[234]))
    if face_px_w >= 260.0:
        return target_rgb
    up = cv2.resize(target_rgb, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LANCZOS4)
    up = cv2.bilateralFilter(up, d=5, sigmaColor=14, sigmaSpace=14)
    try:
        _landmarks(up)
        return up
    except ValueError:
        return target_rgb


def _eyeball_cut_mask(h, w, pr):
    scale = max(0.5, float(w) / 512.0)
    k = max(3, int(round(3 * scale)) | 1)
    cut = np.ones((h, w), dtype=np.float32)
    for e_idx in ([33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
                  [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]):
        pts = pr[e_idx]
        c = pts.mean(axis=0)
        poly = np.round(c + 0.92 * (pts - c)).astype(np.int32)
        cv2.fillPoly(cut, [poly], 0.0)
    return cv2.GaussianBlur(cut, (k, k), 0.75 * scale)


def inpaint_hair_strands(warped_rgb, pr, include_brows=True):
    """Detect and cleanly inpaint forehead bangs, glabella, & temple hair using pure skin fill (zero black bleed)."""
    h, w = warped_rgb.shape[:2]
    scale = max(0.5, float(w) / 512.0)
    luma = warped_rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)

    cheek_m = np.zeros((h, w), dtype=np.uint8)
    for c_idx in ([117, 118, 101, 205, 187, 123], [346, 347, 330, 425, 411, 352]):
        cv2.fillPoly(cheek_m, [np.round(pr[c_idx]).astype(np.int32)], 1)
    skin_px = warped_rgb[(cheek_m > 0) & (luma > 75.0)]
    if len(skin_px) < 15:
        skin_px = warped_rgb[cheek_m > 0]
    skin_vals = luma[cheek_m > 0]
    skin_luma = float(np.median(skin_vals)) if len(skin_vals) else 170.0
    skin_rgb = np.median(skin_px, axis=0) if len(skin_px) else np.array([210.0, 185.0, 165.0], np.float32)

    # Protected anatomical features (eyes, nostrils, mouth)
    prot_eyes = np.zeros((h, w), dtype=np.uint8)
    for e_idx in ([33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
                  [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382],
                  [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146],
                  [98, 97, 2, 326, 327, 278, 344, 440, 4, 220, 115, 48]):
        cv2.fillPoly(prot_eyes, [np.round(pr[e_idx]).astype(np.int32)], 1)
    k_prot = max(3, int(round(7 * scale)) | 1)
    prot = cv2.dilate(prot_eyes, np.ones((k_prot, k_prot), np.uint8))

    if include_brows:
        # Protect full tapered brow arch including outer tail [46]/[276] (avoid chopped brow ends)
        prot_brows = np.zeros((h, w), dtype=np.uint8)
        for b_idx in ([55, 65, 52, 53, 46, 63, 105, 66, 107],
                      [285, 295, 282, 283, 276, 293, 334, 296, 336]):
            cv2.fillPoly(prot_brows, [np.round(pr[b_idx]).astype(np.int32)], 1)
        k_bp = max(3, int(round(3 * scale)) | 1)
        prot |= cv2.dilate(prot_brows, np.ones((k_bp, k_bp), np.uint8))

    # Build strict clean face interior polygon so outside hair corners NEVER leak
    inner_face = np.zeros((h, w), dtype=np.uint8)
    face_rim = pr[[10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
                   152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]]
    cv2.fillPoly(inner_face, [np.round(face_rim).astype(np.int32)], 1)

    brow_top_y = float(np.min(pr[[70, 63, 105, 66, 107, 336, 296, 334, 293, 300], 1])) - 1.5 * scale
    eye_bot_y = float(max(pr[145, 1], pr[374, 1]))
    glab_x0 = float(min(pr[107, 0], pr[55, 0]))
    glab_x1 = float(max(pr[336, 0], pr[285, 0]))

    # Morph black-hat detects thin wispy dark bangs anywhere on forehead/temples
    k_bh = max(7, int(round(11 * scale)) | 1)
    bhat = cv2.morphologyEx(luma, cv2.MORPH_BLACKHAT, np.ones((k_bh, k_bh), np.uint8))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    above_fold = yy < (brow_top_y if include_brows else eye_bot_y - 4.0 * scale)
    hair_interior = (
        (inner_face > 0)
        & (prot == 0)
        & (
            (luma < 0.65 * skin_luma)
            | (above_fold & ((luma < 0.87 * skin_luma) | (bhat > 13.0)))
            | ((xx >= glab_x0) & (xx <= glab_x1) & (yy < pr[8, 1]) & (luma < 0.85 * skin_luma))
        )
    )
    k_hd = max(3, int(round(5 * scale)) | 1)
    hair_mask = cv2.dilate(hair_interior.astype(np.uint8) * 255, np.ones((k_hd, k_hd), np.uint8))

    # Paint exterior (outside face rim) cleanly to skin_rgb FIRST
    out_work = warped_rgb.copy()
    k_ext = max(7, int(round(13 * scale)) | 1)
    ext_soft = cv2.GaussianBlur((inner_face == 0).astype(np.float32), (k_ext, k_ext), 4.0 * scale)[..., None]
    out_work = np.clip(out_work.astype(np.float32) * (1.0 - ext_soft) + skin_rgb[None, None, :] * ext_soft, 0, 255).astype(np.uint8)

    if np.count_nonzero(hair_mask) < int(10 * scale * scale):
        return out_work

    # Pure clean-skin normalized convolution with wide support (zero horizontal step lines!)
    w_clean = ((inner_face > 0) & (prot == 0) & (~hair_interior)).astype(np.float32)
    k_nc = max(15, int(round(35 * scale)) | 1)
    num = cv2.GaussianBlur(out_work.astype(np.float32) * w_clean[..., None], (k_nc, k_nc), 11.0 * scale)
    den = cv2.GaussianBlur(w_clean, (k_nc, k_nc), 11.0 * scale)[..., None]
    mix = np.clip(den / 0.08, 0.0, 1.0)
    skin_local = np.where(den > 1e-4, num / np.maximum(den, 1e-4), skin_rgb[None, None, :])
    skin_fill = np.clip(skin_local * mix + skin_rgb[None, None, :] * (1.0 - mix), 0.0, 255.0)

    k_sf = max(9, int(round(15 * scale)) | 1)
    soft = cv2.GaussianBlur((hair_mask > 0).astype(np.float32), (k_sf, k_sf), 4.5 * scale)
    soft = soft * (prot == 0).astype(np.float32)
    soft = soft[..., None]
    out = out_work.astype(np.float32) * (1.0 - soft) + skin_fill * soft
    return np.clip(out, 0, 255).astype(np.uint8)


def compute_lip_target_lab(target_lab, hs2_lab, cheek_mask, lip_mask):
    """Decouple lip chroma from cheek gain compression by preserving relative lip-to-cheek LAB contrast."""
    t_ck = np.median(target_lab[cheek_mask > 0], axis=0) if np.count_nonzero(cheek_mask) >= 10 else np.array([185.0, 134.0, 140.0], np.float32)
    h_ck = np.median(hs2_lab[cheek_mask > 0], axis=0) if np.count_nonzero(cheek_mask) >= 10 else np.array([185.0, 134.0, 140.0], np.float32)
    t_ck_std = np.maximum(np.std(target_lab[cheek_mask > 0], axis=0), 2.5) if np.count_nonzero(cheek_mask) >= 10 else np.array([10.0, 3.0, 4.0], np.float32)
    h_ck_std = np.maximum(np.std(hs2_lab[cheek_mask > 0], axis=0), 2.5) if np.count_nonzero(cheek_mask) >= 10 else np.array([10.0, 3.0, 4.0], np.float32)

    l_gain = float(np.clip(h_ck_std[0] / t_ck_std[0], 0.88, 1.08))
    # Preserve true lip-to-cheek chroma delta gently capped to avoid neon oversaturation
    lip_lab = np.empty_like(target_lab, dtype=np.float32)
    lip_lab[..., 0] = np.clip(h_ck[0] + (target_lab[..., 0] - t_ck[0]) * l_gain, 10.0, 245.0)
    lip_lab[..., 1] = np.clip(h_ck[1] + np.clip(target_lab[..., 1] - t_ck[1], -18.0, 42.0) * 0.96, 95.0, 182.0)
    lip_lab[..., 2] = np.clip(h_ck[2] + np.clip(target_lab[..., 2] - t_ck[2], -18.0, 30.0) * 0.92, 95.0, 180.0)

    w_l = np.clip(lip_mask, 0.0, 1.0)[..., None]
    return np.clip(target_lab * (1.0 - w_l) + lip_lab * w_l, 0.0, 255.0)


def match_skin_lab_global(warped_rgb, hs2_rgb, pr, mode='over', skin_color=None, lip_decouple=False):
    """Global cheek-skin LAB transfer + optional lip chroma decoupling preserving real lip hue contrast."""
    h, w = warped_rgb.shape[:2]
    scale = max(0.5, float(w) / 512.0)
    w_lab = cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(hs2_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    cheek_m = np.zeros((h, w), dtype=np.uint8)
    for c_idx in ([101, 50, 205, 187, 123, 116], [330, 280, 425, 411, 352, 345]):
        cv2.fillPoly(cheek_m, [np.round(pr[c_idx]).astype(np.int32)], 1)
    luma_w = warped_rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    valid = (cheek_m > 0) & (luma_w > 75.0)
    if np.count_nonzero(valid) < int(25 * scale * scale):
        valid = cheek_m > 0

    wp = w_lab[valid]
    rp = r_lab[cheek_m > 0]
    w_med = np.median(wp, axis=0)
    r_med = np.median(rp, axis=0)
    w_std = np.maximum(np.std(wp, axis=0), 2.0)
    r_std = np.maximum(np.std(rp, axis=0), 2.0)

    gain_L = float(np.clip(r_std[0] / w_std[0], 0.82, 1.05))
    gain_a = float(np.clip(r_std[1] / w_std[1], 0.72, 0.92))
    gain_b = float(np.clip(r_std[2] / w_std[2], 0.78, 1.04))

    out_lab = np.empty_like(w_lab)
    out_lab[..., 0] = (w_lab[..., 0] - w_med[0]) * gain_L + r_med[0] + 4.0
    # Matte specular compression matching skinGloss=0.16
    hi = np.maximum(0.0, out_lab[..., 0] - (r_med[0] + 10.0))
    out_lab[..., 0] = np.clip(out_lab[..., 0] - 0.60 * hi, 0.0, 255.0)
    out_lab[..., 1] = np.clip((w_lab[..., 1] - w_med[1]) * gain_a + r_med[1], 0.0, 255.0)
    out_lab[..., 2] = np.clip((w_lab[..., 2] - w_med[2]) * gain_b + r_med[2], 0.0, 255.0)

    if lip_decouple:
        lip_m = np.zeros((h, w), dtype=np.float32)
        lip_pts = pr[[61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]]
        cv2.fillPoly(lip_m, [np.round(lip_pts).astype(np.int32)], 1.0)
        k_lip = max(5, int(round(9 * scale)) | 1)
        lip_m = cv2.GaussianBlur(lip_m, (k_lip, k_lip), 2.5 * scale)
        lip_target = compute_lip_target_lab(w_lab, r_lab, cheek_m, lip_m)
        w_l = np.clip(lip_m, 0.0, 1.0)[..., None]
        out_lab = np.clip(out_lab * (1.0 - w_l) + lip_target * w_l, 0.0, 255.0)

    # Softly temper only excessive crimson under-eye redness while keeping warm aegyo-sal volume intact
    undereye = np.zeros((h, w), dtype=np.float32)
    for lo_idx in ([33, 7, 163, 144, 145, 153, 154, 155, 133],
                   [263, 249, 390, 373, 374, 380, 381, 382, 362]):
        pts_u = np.round(pr[lo_idx] + np.array([0.0, 8.0 * scale], dtype=np.float32)).astype(np.int32)
        cv2.polylines(undereye, [pts_u], False, 1.0, thickness=max(3, int(round(8 * scale))))
    k_ue = max(7, int(round(15 * scale)) | 1)
    undereye = cv2.GaussianBlur(undereye, (k_ue, k_ue), 4.5 * scale)
    red_ex = np.maximum(0.0, out_lab[..., 1] - r_med[1] - 1.0)
    out_lab[..., 1] = np.clip(out_lab[..., 1] - 0.46 * undereye * red_ex, 0.0, 255.0)

    out_rgb = cv2.cvtColor(np.round(out_lab).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

    if mode == 'under' and skin_color is not None:
        sc = np.asarray(skin_color[:3], dtype=np.float32)
        ratio = np.maximum(sc / max(float(sc.mean()), 0.2), 0.65)
        # Gently pre-attenuate chroma so FaceTex * skinColor stays warm without turning gray or neon yellow
        out_rgb = np.clip(out_rgb / (ratio[None, None, :] ** 0.45) * 0.98, 0.0, 255.0)
    return np.round(out_rgb).astype(np.uint8)


def build_core_mask(warped_rgb, pr, mask_style='core', include_brows=True, keep_closed_lip_seam=True):
    """Build smooth full-face UV alpha mask excluding temple hair corners, eyeballs, and open mouth cavity only."""
    h, w = warped_rgb.shape[:2]
    scale = max(0.5, float(w) / 512.0)
    mask = np.zeros((h, w), dtype=np.float32)

    if include_brows:
        # Lift top_poly well above upper brow hairs so 0.97 shrink + Gaussian blur keeps full brow alpha >= 0.90
        brow_arc = pr[[113, 70, 63, 105, 66, 107, 9, 336, 296, 334, 293, 300, 342]].copy()
        brow_arc[1:-1, 1] -= 9.5 * scale
        brow_arc[0, 1] -= 4.0 * scale
        brow_arc[-1, 1] -= 4.0 * scale
        top_poly = brow_arc
    else:
        # Strictly follow upper-eyelid crease below eyebrow hair so brow shadow never bleeds into FaceOver
        top_poly = pr[[226, 247, 223, 222, 221, 189, 8, 413, 441, 442, 443, 467, 446]]

    jaw_arc = pr[[356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127]]
    poly = np.vstack([top_poly, jaw_arc])
    nose_c = pr[1]
    poly_full = np.round(nose_c + 0.97 * (poly - nose_c)).astype(np.int32)
    cv2.fillPoly(mask, [poly_full], 1.0)

    if mask_style == 'eye_nose':
        y_cut = float(pr[2, 1] + 0.20 * abs(pr[17, 1] - pr[2, 1]))
        yy = np.arange(h, dtype=np.float32)[:, None]
        mask *= np.clip((y_cut - yy) / (22.0 * scale), 0.0, 1.0)

    k_m = max(11, int(round(23 * scale)) | 1)
    mask = cv2.GaussianBlur(mask, (k_m, k_m), 7.5 * scale)

    # Cut out eyeball openings strictly; only carve mouth slit when genuinely open so closed lip seam stays crisp
    cut = _eyeball_cut_mask(h, w, pr)
    mouth_slit = np.ones((h, w), dtype=np.float32)
    mouth_w = max(float(np.linalg.norm(pr[291] - pr[61])), 10.0)
    mouth_open_h = float(abs(pr[14, 1] - pr[13, 1]))
    mouth_open_ratio = mouth_open_h / mouth_w
    if (not keep_closed_lip_seam) or mouth_open_ratio > 0.04:
        if mouth_open_ratio > 0.04:
            in_poly = pr[[78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]]
            cv2.fillPoly(mouth_slit, [np.round(in_poly).astype(np.int32)], 0.0)
        else:
            slit_pts = np.round(pr[[78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]]).astype(np.int32)
            cv2.polylines(mouth_slit, [slit_pts], False, 0.0, thickness=1)
        k_sl = max(3, int(round(3 * scale)) | 1)
        mouth_slit = cv2.GaussianBlur(mouth_slit, (k_sl, k_sl), 0.7 * scale)

    mask *= cut * mouth_slit
    return np.clip(mask, 0.0, 1.0)


def build_uv_remap(fuv_path, h=512, w=512, tex_size=1024):
    """Precompute UV <- screen-space remap LUT + grazing-angle falloff from BakeMesh .fuv (scales cleanly to 1024->2048)."""
    verts, tris = read_fuv(fuv_path)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    src_xy = np.stack([gx, gy], axis=-1)
    sx_scale = float(w) / 512.0
    sy_scale = float(h) / 512.0

    map_xy = np.zeros((tex_size, tex_size, 2), dtype=np.float32)
    falloff_map = np.zeros((tex_size, tex_size), dtype=np.float32)
    valid = np.zeros((tex_size, tex_size), dtype=bool)

    for i0, i1, i2 in tris:
        v0, v1, v2 = verts[i0], verts[i1], verts[i2]
        mean_f = float(np.mean([v0[4], v1[4], v2[4]]))
        if mean_f <= 0.10:
            continue
        sx = np.array([v0[2], v1[2], v2[2]], dtype=np.float32) * sx_scale
        sy = np.array([v0[3], v1[3], v2[3]], dtype=np.float32) * sy_scale
        if sx.min() < 0 or sx.max() >= w or sy.min() < 0 or sy.max() >= h:
            continue
        ux = np.array([v0[0], v1[0], v2[0]], dtype=np.float32) * tex_size
        vy = (1.0 - np.array([v0[1], v1[1], v2[1]], dtype=np.float32)) * tex_size
        if vy.min() < tex_size * 0.22 or ux.min() < tex_size * 0.12 or ux.max() > tex_size * 0.88:
            continue

        sx0, sy0 = max(0, int(np.floor(sx.min()))), max(0, int(np.floor(sy.min())))
        sx1, sy1 = min(w, int(np.ceil(sx.max())) + 1), min(h, int(np.ceil(sy.max())) + 1)
        ux0, vy0 = max(0, int(np.floor(ux.min()))), max(0, int(np.floor(vy.min())))
        ux1, vy1 = min(tex_size, int(np.ceil(ux.max())) + 1), min(tex_size, int(np.ceil(vy.max())) + 1)
        if sx1 <= sx0 or sy1 <= sy0 or ux1 <= ux0 or vy1 <= vy0:
            continue

        src_tri = np.column_stack([sx - sx0, sy - sy0]).astype(np.float32)
        dst_tri = np.column_stack([ux - ux0, vy - vy0]).astype(np.float32)
        M = cv2.getAffineTransform(src_tri, dst_tri)
        patch_xy = cv2.warpAffine(
            src_xy[sy0:sy1, sx0:sx1], M, (ux1 - ux0, vy1 - vy0),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        tri_m = np.zeros((vy1 - vy0, ux1 - ux0), dtype=np.uint8)
        cv2.fillConvexPoly(tri_m, np.round(dst_tri).astype(np.int32), 1)
        f_tri = float(np.clip((mean_f - 0.10) / 0.42, 0.0, 1.0) ** 1.15)
        dst_f = falloff_map[vy0:vy1, ux0:ux1]
        sel = (tri_m > 0) & (f_tri > dst_f)
        map_xy[vy0:vy1, ux0:ux1][sel] = patch_xy[sel]
        dst_f[sel] = f_tri
        valid[vy0:vy1, ux0:ux1][sel] = True

    return dict(
        map_x=np.ascontiguousarray(map_xy[..., 0]),
        map_y=np.ascontiguousarray(map_xy[..., 1]),
        falloff=falloff_map,
        valid=valid,
        tex_size=tex_size,
        work_h=h,
        work_w=w,
    )


def rasterize_with_lut(rgb_512, alpha_512, lut):
    """Fast UV texture bake using precomputed LUT + border mipmap dilation."""
    tex_size = lut['tex_size']
    rgb_u8 = np.clip(rgb_512, 0, 255).astype(np.uint8)
    alp_f = np.clip(alpha_512, 0.0, 1.0).astype(np.float32)

    uv_rgb = cv2.remap(rgb_u8, lut['map_x'], lut['map_y'], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    uv_alp = cv2.remap(alp_f, lut['map_x'], lut['map_y'], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    uv_alp = np.where(lut['valid'], uv_alp * lut['falloff'], 0.0)
    alp_u8 = np.round(np.clip(uv_alp, 0.0, 1.0) * 255.0).astype(np.uint8)

    out = np.zeros((tex_size, tex_size, 4), dtype=np.uint8)
    out[..., :3] = uv_rgb
    out[..., 3] = alp_u8

    # Dilate RGB into zero-alpha borders to eliminate mipmap dark seams
    rgb = out[..., :3].copy()
    k = np.ones((3, 3), np.uint8)
    val = (alp_u8 > 4).astype(np.uint8)
    n_dil = 7 if tex_size >= 2048 else 5
    for _ in range(n_dil):
        dil = cv2.dilate(rgb, k)
        vnext = cv2.dilate(val, k)
        fill = (val == 0) & (vnext > 0)
        rgb[fill] = dil[fill]
        val = vnext
    out[..., :3] = rgb
    return out


def rasterize_to_uv(rgb_512, alpha_512, fuv_path, tex_size=1024):
    """Bake 512x512 RGB+alpha directly onto the live deformed head's UV map via BakeMesh projection."""
    h, w = rgb_512.shape[:2]
    lut = build_uv_remap(fuv_path, h=h, w=w, tex_size=tex_size)
    return rasterize_with_lut(rgb_512, alpha_512, lut)


def bake_face_overlay(target_rgb, hs2_rgb, fuv_path, out_png, opacity=0.70, mask_style='core', include_brows=True, tex_size=1024, mode='over', skin_color=None):
    """End-to-end CPU bake of hair-inpainted, globally color-matched photo detail onto HS2 face UV."""
    warped, pr = warp_photo_to_render(_preprocess_target(target_rgb), hs2_rgb)
    clean_warped = inpaint_hair_strands(warped, pr, include_brows=include_brows)
    mask = build_core_mask(clean_warped, pr, mask_style=mask_style, include_brows=include_brows)
    eq_rgb = match_skin_lab_global(clean_warped, hs2_rgb, pr, mode=mode, skin_color=skin_color)
    rgba_uv = rasterize_to_uv(eq_rgb, mask * float(opacity), fuv_path, tex_size=tex_size)
    Image.fromarray(rgba_uv, 'RGBA').save(out_png)
    return out_png, eq_rgb, mask


def bake_face_overlay_closed_loop(
    target_rgb, hs2_rgb, fuv_path, out_png, render_with_overlay_fn,
    mode='over', opacity=0.78, mask_style='core', include_brows=True,
    iters=3, tex_size=1024, skin_color=None, lut=None,
):
    """Closed-loop Albedo UV De-Lighting: neutralizes uneven photo light & nose glare for seamless 3D shading."""
    h, w = hs2_rgb.shape[:2]
    if lut is None:
        lut = build_uv_remap(fuv_path, h=h, w=w, tex_size=tex_size)

    warped, pr = warp_photo_to_render(_preprocess_target(target_rgb), hs2_rgb)
    clean_warped = inpaint_hair_strands(warped, pr, include_brows=include_brows)
    mask = build_core_mask(clean_warped, pr, mask_style=mask_style, include_brows=include_brows)
    eq_goal = match_skin_lab_global(clean_warped, hs2_rgb, pr, mode='over')

    # Protect anatomical features (eyes, brows, nose base, mouth) from low-freq flat-lighting subtraction
    feat_keep = np.zeros((h, w), dtype=np.float32)
    f_lists = [
        [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
        [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382],
        [98, 97, 2, 326, 327, 278, 344, 440, 4, 220, 115, 48],
        [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146],
    ]
    if include_brows:
        f_lists.extend([
            [55, 65, 52, 53, 46, 70, 63, 105, 66, 107],
            [285, 295, 282, 283, 276, 300, 293, 334, 296, 336],
        ])
    for f_idx in f_lists:
        cv2.fillPoly(feat_keep, [np.round(pr[f_idx]).astype(np.int32)], 1.0)
    feat_keep = cv2.GaussianBlur(cv2.dilate(feat_keep, np.ones((9, 9), np.uint8)), (17, 17), 5.0)

    # 1. Extract uniform flat-lit albedo from photo in LAB (remove left-right directional lighting tilt on skin!)
    cheek_m = np.zeros((h, w), dtype=np.uint8)
    for c_idx in ([117, 118, 101, 205, 187, 123], [346, 347, 330, 425, 411, 352]):
        cv2.fillPoly(cheek_m, [np.round(pr[c_idx]).astype(np.int32)], 1)
    goal_lab = cv2.cvtColor(eq_goal, cv2.COLOR_RGB2LAB).astype(np.float32)
    hs2_lab = cv2.cvtColor(hs2_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    g_med = np.median(goal_lab[cheek_m > 0], axis=0) if np.count_nonzero(cheek_m) >= 10 else np.array([190.0, 134.0, 142.0], np.float32)
    h_med = np.median(hs2_lab[cheek_m > 0], axis=0) if np.count_nonzero(cheek_m) >= 10 else np.array([190.0, 134.0, 142.0], np.float32)

    Lg_lo = cv2.GaussianBlur(goal_lab[..., 0], (0, 0), 22.0)
    # Harmonize directional L* tilt softly outside protected features while keeping photo richness
    albedo_lab = goal_lab.copy()
    flat_w = (1.0 - 0.72 * feat_keep)
    albedo_lab[..., 0] = np.clip(goal_lab[..., 0] - 0.55 * flat_w * (Lg_lo - g_med[0]), 0.0, 255.0)
    # Neutralize slow color tint drift across cheeks so edge fade matches bare HS2 skin seamlessly
    ag_lo = cv2.GaussianBlur(goal_lab[..., 1], (0, 0), 24.0)
    bg_lo = cv2.GaussianBlur(goal_lab[..., 2], (0, 0), 24.0)
    albedo_lab[..., 1] = np.clip(goal_lab[..., 1] - 0.65 * flat_w * (ag_lo - h_med[1]), 0.0, 255.0)
    albedo_lab[..., 2] = np.clip(goal_lab[..., 2] - 0.65 * flat_w * (bg_lo - h_med[2]), 0.0, 255.0)

    # Soft-knee highlight compression (now that SkinCreateDetailTex is genuinely matte!)
    hi_ex = np.maximum(0.0, albedo_lab[..., 0] - (h_med[0] + 4.0))
    albedo_lab[..., 0] = np.clip(albedo_lab[..., 0] - 0.48 * hi_ex, 0.0, 255.0)

    # Gentle nose-bridge anti-glare attenuation
    nose_m = np.zeros((h, w), dtype=np.float32)
    cv2.polylines(nose_m, [np.round(pr[[168, 6, 197, 195, 5, 4, 1]]).astype(np.int32)], False, 1.0, thickness=12)
    nose_m = cv2.GaussianBlur(nose_m, (19, 19), 5.5)
    hs2_nose_ex = np.maximum(0.0, cv2.GaussianBlur(hs2_lab[..., 0], (0, 0), 7.0) - h_med[0])
    albedo_lab[..., 0] = np.clip(albedo_lab[..., 0] - 0.40 * nose_m * hs2_nose_ex, 0.0, 255.0)

    # Smoothly feather outer skin boundary toward HS2 cheek albedo (zero visible boundary crescent!)
    edge_blend = np.clip((1.0 - mask) * 1.15, 0.0, 1.0) * (1.0 - feat_keep)
    albedo_lab[..., 0] = albedo_lab[..., 0] * (1.0 - edge_blend) + h_med[0] * edge_blend
    albedo_lab[..., 1] = albedo_lab[..., 1] * (1.0 - edge_blend) + h_med[1] * edge_blend
    albedo_lab[..., 2] = albedo_lab[..., 2] * (1.0 - edge_blend) + h_med[2] * edge_blend

    eff_alpha = np.clip(mask * float(opacity), 0.0, 1.0)
    goal_matte_u8 = cv2.cvtColor(np.round(np.clip(albedo_lab, 0.0, 255.0)).astype(np.uint8), cv2.COLOR_LAB2RGB)
    hs2_f = hs2_rgb.astype(np.float32)
    goal_512 = (1.0 - eff_alpha[..., None]) * hs2_f + eff_alpha[..., None] * goal_matte_u8.astype(np.float32)
    goal_lab_512 = cv2.cvtColor(np.round(np.clip(goal_512, 0, 255)).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)

    src_lab = albedo_lab.copy()
    if mode == 'under' and skin_color is not None:
        # Compensate subtle FaceUnder tint while staying warm natural East Asian skin
        sc = np.asarray(skin_color[:3], dtype=np.float32)
        ratio = np.maximum(sc / max(float(sc.mean()), 0.2), 0.72)
        tmp_rgb = cv2.cvtColor(np.round(src_lab).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
        tmp_rgb = np.clip(tmp_rgb / (ratio[None, None, :] ** 0.35), 0.0, 255.0)
        src_lab = cv2.cvtColor(np.round(tmp_rgb).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)

    roi_eval = eff_alpha > 0.35
    if np.count_nonzero(roi_eval) < 50:
        roi_eval = eff_alpha > 0.15
    skin_roi = (cheek_m > 0) & (eff_alpha > 0.45)
    if np.count_nonzero(skin_roi) < 25:
        skin_roi = roi_eval
    spatial_fb = (mask > 0.25).astype(np.float32)

    rmse_hist = []
    best_rmse = float('inf')
    best_rgba = None

    for _ in range(max(1, int(iters))):
        src_u8 = cv2.cvtColor(np.round(np.clip(src_lab, 0.0, 255.0)).astype(np.uint8), cv2.COLOR_LAB2RGB)
        rgba_uv = rasterize_with_lut(src_u8, eff_alpha, lut)
        Image.fromarray(rgba_uv, 'RGBA').save(out_png, compress_level=1)
        r_path = render_with_overlay_fn(out_png, mode)
        R_k = cv2.cvtColor(cv2.imread(str(r_path)), cv2.COLOR_BGR2RGB).astype(np.float32)
        rmse = float(np.sqrt(np.mean((goal_512 - R_k)[roi_eval] ** 2)))
        rmse_hist.append(round(rmse, 3))
        if rmse < best_rmse:
            best_rmse = rmse
            best_rgba = rgba_uv

        R_lab = cv2.cvtColor(np.round(R_k).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        err_lab = goal_lab_512 - R_lab

        # Global closed-loop cheek LAB gain + gentle smooth spatial luminance (sigma=14, clamped [-8, +8])
        d_glob = np.median(err_lab[skin_roi], axis=0)
        dL_glob = float(np.clip(0.55 * d_glob[0], -10.0, 10.0))
        da_glob = float(np.clip(0.55 * d_glob[1], -6.0, 6.0))
        db_glob = float(np.clip(0.55 * d_glob[2], -6.0, 6.0))

        dL_sp = np.clip(0.35 * cv2.GaussianBlur(err_lab[..., 0], (0, 0), 14.0), -8.0, 8.0) * spatial_fb

        src_lab[..., 0] = np.clip(src_lab[..., 0] + dL_glob * (0.4 + 0.6 * eff_alpha) + dL_sp, 8.0, 245.0)
        src_lab[..., 1] = np.clip(src_lab[..., 1] + da_glob * (0.4 + 0.6 * eff_alpha), 90.0, 175.0)
        src_lab[..., 2] = np.clip(src_lab[..., 2] + db_glob * (0.4 + 0.6 * eff_alpha), 95.0, 185.0)

    src_u8 = cv2.cvtColor(np.round(np.clip(src_lab, 0.0, 255.0)).astype(np.uint8), cv2.COLOR_LAB2RGB)
    rgba_final = rasterize_with_lut(src_u8, eff_alpha, lut)
    Image.fromarray(rgba_final, 'RGBA').save(out_png)
    r_final = render_with_overlay_fn(out_png, mode)
    R_f = cv2.cvtColor(cv2.imread(str(r_final)), cv2.COLOR_BGR2RGB).astype(np.float32)
    rmse_f = float(np.sqrt(np.mean((goal_512 - R_f)[roi_eval] ** 2)))
    rmse_hist.append(round(rmse_f, 3))
    if best_rgba is not None and best_rmse < rmse_f:
        Image.fromarray(best_rgba, 'RGBA').save(out_png)

    return out_png, rmse_hist, clean_warped, mask


def enhance_lowres_cpu(rgb, min_face_w=145):
    """CPU 2x Lanczos unsharp detail enhancement strictly for tiny thumbnails (<145px face), gated by ArcFace_R50 >= 0.90."""
    from . import identity
    res = detectors()[1].process(rgb).multi_face_landmarks or []
    if not res:
        return rgb, False, 1.0
    h, w = rgb.shape[:2]
    xs = [lm.x * w for lm in res[0].landmark]
    face_w = float(max(xs) - min(xs))
    if face_w >= float(min_face_w):
        return rgb, False, 1.0

    up = cv2.resize(rgb, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(up, (0, 0), 1.2)
    cand = np.clip(up.astype(np.float32) * 1.18 - blur.astype(np.float32) * 0.18, 0, 255).astype(np.uint8)

    emb_orig = identity.dual_embedding(rgb)
    emb_cand = identity.dual_embedding(cand)
    ds = identity.dual_similarity(emb_cand, emb_orig)
    arc = float(ds['arcface']) if ds is not None else 0.0
    if arc >= 0.90:
        return cand, True, arc
    return rgb, False, arc


def _build_regional_alpha(
    h, w, pr, base_mask, skin_opacity=0.72, eye_opacity=0.88, lip_opacity=0.76, brow_opacity=None, exclude_brows=True, return_zones=False
):
    """Compose smooth zonal alpha weights separating eyes, brows, lips, and surrounding skin."""
    scale = max(0.5, float(w) / 512.0)
    k_ez = max(7, int(round(15 * scale)) | 1)
    k_lz = max(7, int(round(15 * scale)) | 1)
    k_bd = max(3, int(round(7 * scale)) | 1)
    k_bz = max(7, int(round(13 * scale)) | 1)

    alpha = base_mask * float(skin_opacity)

    eye_zone = np.zeros((h, w), dtype=np.float32)
    for e_idx in (
        [226, 247, 30, 29, 27, 28, 56, 190, 243, 128, 121, 120, 119, 118, 117, 111],
        [446, 467, 260, 259, 257, 258, 286, 414, 463, 357, 350, 349, 348, 347, 346, 340],
    ):
        cv2.fillPoly(eye_zone, [np.round(pr[e_idx]).astype(np.int32)], 1.0)
    eye_zone = cv2.GaussianBlur(eye_zone, (k_ez, k_ez), 4.5 * scale) * base_mask

    lip_zone = np.zeros((h, w), dtype=np.float32)
    lip_pts = pr[[61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]]
    cv2.fillPoly(lip_zone, [np.round(lip_pts).astype(np.int32)], 1.0)
    lip_zone = cv2.GaussianBlur(lip_zone, (k_lz, k_lz), 3.6 * scale) * base_mask

    alpha = alpha * (1.0 - eye_zone) + (base_mask * float(eye_opacity)) * eye_zone
    alpha = alpha * (1.0 - lip_zone) + (base_mask * float(lip_opacity)) * lip_zone

    brow_op = float(brow_opacity) if brow_opacity is not None else (0.0 if exclude_brows else max(float(skin_opacity), 0.72))
    brow_zone = np.zeros((h, w), dtype=np.float32)
    for b_idx in ([70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]):
        cv2.fillPoly(brow_zone, [np.round(pr[b_idx]).astype(np.int32)], 1.0)
    brow_zone = cv2.GaussianBlur(cv2.dilate(brow_zone, np.ones((k_bd, k_bd), np.uint8)), (k_bz, k_bz), 3.5 * scale)
    if brow_op <= 0.01:
        alpha *= (1.0 - np.clip(brow_zone * 0.95, 0.0, 1.0))
    else:
        bz = np.clip(brow_zone, 0.0, 1.0) * base_mask
        alpha = alpha * (1.0 - bz) + (base_mask * brow_op) * bz

    if return_zones:
        return np.clip(alpha, 0.0, 1.0), lip_zone, np.clip(brow_zone, 0.0, 1.0) * base_mask
    return np.clip(alpha, 0.0, 1.0), lip_zone


def build_regional_face_overlay(
    target_rgb,
    hs2_rgb,
    fuv_path,
    out_png,
    render_with_overlay_fn,
    skin_opacity=0.72,
    eye_opacity=0.88,
    lip_opacity=0.76,
    shadow_lift=0.14,
    exclude_brows=True,
    brow_opacity=None,
    de_bang=True,
    iters=6,
    tex_size=2048,
    work_size=None,
    lip_chroma_decouple=True,
    preserve_micro_detail=True,
    regional_feedback=True,
    lut=None,
):
    """V4 High-Fidelity Regional Overlay: 1024->2048 UV, decoupled lips, blush & micro-detail preservation, localized feedback."""
    if lut is not None:
        tex_size = int(lut.get('tex_size', tex_size))
        h = int(lut.get('work_h', hs2_rgb.shape[0]))
        w = int(lut.get('work_w', hs2_rgb.shape[1]))
    else:
        if work_size is None:
            w = h = 1024 if int(tex_size) >= 2048 else hs2_rgb.shape[0]
        else:
            w = h = int(work_size)
        lut = build_uv_remap(fuv_path, h=h, w=w, tex_size=int(tex_size))

    scale = max(0.5, float(w) / 512.0)
    hs2_work = hs2_rgb if hs2_rgb.shape[:2] == (h, w) else cv2.resize(hs2_rgb, (w, h), interpolation=cv2.INTER_LANCZOS4)

    use_photo_brows = (brow_opacity is not None and float(brow_opacity) > 0.15) or (not exclude_brows)
    t_in, sr_used, sr_arc = enhance_lowres_cpu(target_rgb)
    from . import eye_studio, visual_audit
    try:
        aeg_prof = eye_studio.extract_aegyosal_profile(t_in)
    except Exception:
        aeg_prof = dict(fold_depth=6.0, roll_relief=2.0, strength=0.0)
    try:
        t_vp = visual_audit.extract_visual_profile(t_in)
    except Exception:
        t_vp = None
    warped, pr = warp_photo_to_render(_preprocess_target(t_in), hs2_work)
    clean_warped = inpaint_hair_strands(warped, pr, include_brows=use_photo_brows)

    # Extra forehead/glabella bang-shadow lift strictly high above the eyebrows (zero brow halo)
    if de_bang:
        cw_lab = cv2.cvtColor(clean_warped, cv2.COLOR_RGB2LAB).astype(np.float32)
        cheek_idx = ([117, 118, 101, 205, 187, 123], [346, 347, 330, 425, 411, 352])
        cm = np.zeros((h, w), dtype=np.uint8)
        for ci in cheek_idx:
            cv2.fillPoly(cm, [np.round(pr[ci]).astype(np.int32)], 1)
        sk_l = float(np.median(cw_lab[cm > 0, 0])) if np.count_nonzero(cm) else 185.0
        fh = np.zeros((h, w), dtype=np.float32)
        fh_poly = pr[[109, 10, 338, 297, 332, 336, 9, 107, 103]].copy()
        fh_poly[5:8, 1] -= 14.0 * scale
        cv2.fillPoly(fh, [np.round(fh_poly).astype(np.int32)], 1.0)
        if use_photo_brows:
            for b_idx in ([70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]):
                cv2.fillPoly(fh, [np.round(pr[b_idx]).astype(np.int32)], 0.0)
        k_fh = max(9, int(round(19 * scale)) | 1)
        fh = cv2.GaussianBlur(fh, (k_fh, k_fh), 6.0 * scale)
        bang_sh = np.maximum(0.0, sk_l - 10.0 - cw_lab[..., 0]) * fh
        cw_lab[..., 0] = np.clip(cw_lab[..., 0] + 0.35 * bang_sh, 0.0, 255.0)
        clean_warped = cv2.cvtColor(np.round(cw_lab).astype(np.uint8), cv2.COLOR_LAB2RGB)

    base_mask = build_core_mask(clean_warped, pr, mask_style='core', include_brows=use_photo_brows, keep_closed_lip_seam=True)
    eq_goal = match_skin_lab_global(clean_warped, hs2_work, pr, mode='over', lip_decouple=lip_chroma_decouple)

    eff_alpha, lip_zone, brow_zone = _build_regional_alpha(
        h, w, pr, base_mask, skin_opacity=skin_opacity, eye_opacity=eye_opacity, lip_opacity=lip_opacity,
        brow_opacity=brow_opacity, exclude_brows=exclude_brows, return_zones=True,
    )

    feat_keep = np.zeros((h, w), dtype=np.float32)
    f_lists = [
        [33, 246, 161, 160, 159, 158, 157, 173, 133, 128, 121, 120, 119, 118, 117, 111],
        [362, 398, 384, 385, 386, 387, 388, 466, 263, 340, 346, 347, 348, 349, 350, 357],
        [98, 97, 2, 326, 327, 278, 344, 440, 4, 220, 115, 48],
        [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146],
    ]
    if use_photo_brows:
        f_lists.extend([
            [55, 65, 52, 53, 46, 70, 63, 105, 66, 107],
            [285, 295, 282, 283, 276, 300, 293, 334, 296, 336],
        ])
    for f_idx in f_lists:
        cv2.fillPoly(feat_keep, [np.round(pr[f_idx]).astype(np.int32)], 1.0)
    k_fkd = max(5, int(round(9 * scale)) | 1)
    k_fkb = max(9, int(round(17 * scale)) | 1)
    feat_keep = cv2.GaussianBlur(cv2.dilate(feat_keep, np.ones((k_fkd, k_fkd), np.uint8)), (k_fkb, k_fkb), 5.0 * scale)

    cheek_m = np.zeros((h, w), dtype=np.uint8)
    for c_idx in ([101, 50, 205, 187, 123, 116], [330, 280, 425, 411, 352, 345]):
        cv2.fillPoly(cheek_m, [np.round(pr[c_idx]).astype(np.int32)], 1)
    goal_lab = cv2.cvtColor(eq_goal, cv2.COLOR_RGB2LAB).astype(np.float32)
    hs2_lab = cv2.cvtColor(hs2_work, cv2.COLOR_RGB2LAB).astype(np.float32)
    g_med = np.median(goal_lab[cheek_m > 0], axis=0) if np.count_nonzero(cheek_m) >= 10 else np.array([190.0, 134.0, 142.0], np.float32)
    h_med = np.median(hs2_lab[cheek_m > 0], axis=0) if np.count_nonzero(cheek_m) >= 10 else np.array([190.0, 134.0, 142.0], np.float32)

    albedo_lab = goal_lab.copy()
    flat_w = 1.0 - 0.72 * feat_keep
    if lip_chroma_decouple:
        flat_w *= (1.0 - np.clip(lip_zone * 1.25, 0.0, 1.0))
    if use_photo_brows:
        flat_w *= (1.0 - np.clip(brow_zone * 1.25, 0.0, 1.0))

    if preserve_micro_detail:
        # Wide directional-only de-lighting preserving subtle cheek flush, eyelid crease, 卧蚕 cushion & skin nuance
        sig_l = 42.0 * scale
        sig_ab = 36.0 * scale
        k_fl, k_fab = 0.38, 0.26
    else:
        sig_l = 22.0 * scale
        sig_ab = 24.0 * scale
        k_fl, k_fab = 0.55, 0.65

    albedo_lab[..., 0] = np.clip(goal_lab[..., 0] - k_fl * flat_w * (cv2.GaussianBlur(goal_lab[..., 0], (0, 0), sig_l) - g_med[0]), 0.0, 255.0)
    albedo_lab[..., 1] = np.clip(goal_lab[..., 1] - k_fab * flat_w * (cv2.GaussianBlur(goal_lab[..., 1], (0, 0), sig_ab) - h_med[1]), 0.0, 255.0)
    albedo_lab[..., 2] = np.clip(goal_lab[..., 2] - k_fab * flat_w * (cv2.GaussianBlur(goal_lab[..., 2], (0, 0), sig_ab) - h_med[2]), 0.0, 255.0)

    # Crisp subtle unsharp relief inside lips (and inside photo brows when active)
    if preserve_micro_detail:
        lip_lo = cv2.GaussianBlur(albedo_lab[..., 0], (0, 0), 1.6 * scale)
        albedo_lab[..., 0] = np.clip(albedo_lab[..., 0] + 0.24 * lip_zone * (albedo_lab[..., 0] - lip_lo), 0.0, 255.0)
    if use_photo_brows:
        # Remove global +4 skin lift inside brow_zone and crisp up brow hairs
        brow_lo = cv2.GaussianBlur(albedo_lab[..., 0], (0, 0), 1.5 * scale)
        albedo_lab[..., 0] = np.clip(
            albedo_lab[..., 0] - 4.0 * brow_zone + 0.30 * brow_zone * (albedo_lab[..., 0] - brow_lo),
            0.0, 255.0,
        )

    # Soft-knee highlight compression + gentle nose-bridge anti-glare (protect feature crests such as 卧蚕!)
    hi_ex = np.maximum(0.0, albedo_lab[..., 0] - (h_med[0] + 4.0))
    albedo_lab[..., 0] = np.clip(albedo_lab[..., 0] - 0.45 * (1.0 - 0.55 * feat_keep) * hi_ex, 0.0, 255.0)
    nose_m = np.zeros((h, w), dtype=np.float32)
    cv2.polylines(nose_m, [np.round(pr[[168, 6, 197, 195, 5, 4, 1]]).astype(np.int32)], False, 1.0, thickness=max(4, int(round(12 * scale))))
    k_nm = max(9, int(round(19 * scale)) | 1)
    nose_m = cv2.GaussianBlur(nose_m, (k_nm, k_nm), 5.5 * scale)
    hs2_nose_ex = np.maximum(0.0, cv2.GaussianBlur(hs2_lab[..., 0], (0, 0), 7.0 * scale) - h_med[0])
    albedo_lab[..., 0] = np.clip(albedo_lab[..., 0] - 0.40 * nose_m * hs2_nose_ex, 0.0, 255.0)

    # Tear-trough lift strictly below the 卧蚕 crease so natural photo cushion is preserved without overshoot
    aeg_str = float(aeg_prof.get('strength', 0.0))

    if shadow_lift > 0.01:
        ue_zone = np.zeros((h, w), dtype=np.float32)
        for s_pts in (
            pr[[111, 117, 118, 119, 120, 121]] + np.array([0.0, 9.0 * scale], np.float32),
            pr[[340, 346, 347, 348, 349, 350]] + np.array([0.0, 9.0 * scale], np.float32),
        ):
            cv2.polylines(ue_zone, [np.round(s_pts).astype(np.int32)], False, 1.0, thickness=max(3, int(round(6 * scale))))
        k_ue = max(7, int(round(15 * scale)) | 1)
        ue_zone = cv2.GaussianBlur(ue_zone, (k_ue, k_ue), 4.5 * scale) * (1.0 - 0.80 * aeg_str)

        naso_zone = np.zeros((h, w), dtype=np.float32)
        for s_pts in (
            pr[[48, 115, 220, 98]],
            pr[[278, 344, 440, 327]],
            pr[[61, 146, 91]],
            pr[[291, 375, 321]],
        ):
            cv2.polylines(naso_zone, [np.round(s_pts).astype(np.int32)], False, 1.0, thickness=max(3, int(round(6 * scale))))
        naso_zone = cv2.GaussianBlur(naso_zone, (k_ue, k_ue), 4.5 * scale)
        sh_zone = np.clip(ue_zone + naso_zone, 0.0, 1.0)
        deficit = np.maximum(0.0, (h_med[0] - 4.0) - albedo_lab[..., 0])
        albedo_lab[..., 0] = np.clip(albedo_lab[..., 0] + float(shadow_lift) * 0.38 * sh_zone * deficit, 0.0, 255.0)

    # Smooth lower-jaw alpha & chroma blend strictly near outer jaw rim
    chin_x, chin_y = int(round(pr[152, 0])), int(round(pr[152, 1]))
    ny0, ny1 = min(h - int(4 * scale), chin_y + int(round(20 * scale))), min(h, chin_y + int(round(42 * scale)))
    nx0, nx1 = max(0, chin_x - int(round(22 * scale))), min(w, chin_x + int(round(23 * scale)))
    neck_med = np.median(hs2_lab[ny0:ny1, nx0:nx1].reshape(-1, 3), axis=0) if (ny1 > ny0 and nx1 > nx0) else h_med
    yy_grid = np.arange(h, dtype=np.float32)[:, None]
    y_lip_bot = float(pr[17, 1]) + 8.0 * scale
    jaw_t = np.clip((yy_grid - y_lip_bot) / max(24.0 * scale, float(pr[152, 1]) - y_lip_bot), 0.0, 1.0)
    jaw_keep = 1.0 - 0.22 * (jaw_t ** 2.2) * (1.0 - feat_keep)
    eff_alpha = np.clip(eff_alpha * jaw_keep, 0.0, 1.0)

    # Feather outer boundary cleanly toward bare HS2 cheek/neck transition without washing mid-cheeks
    border_lab = 0.72 * h_med + 0.28 * neck_med
    edge_blend = np.clip(np.maximum(1.0 - base_mask, (jaw_t ** 2.4) * 0.42) * 1.15, 0.0, 1.0) * (1.0 - feat_keep)
    for ch in range(3):
        albedo_lab[..., ch] = albedo_lab[..., ch] * (1.0 - edge_blend) + border_lab[ch] * edge_blend

    goal_matte_u8 = cv2.cvtColor(np.round(np.clip(albedo_lab, 0.0, 255.0)).astype(np.uint8), cv2.COLOR_LAB2RGB)
    goal_work = (1.0 - eff_alpha[..., None]) * hs2_work.astype(np.float32) + eff_alpha[..., None] * goal_matte_u8.astype(np.float32)
    goal_lab_work = cv2.cvtColor(np.round(np.clip(goal_work, 0, 255)).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)

    roi_eval = eff_alpha > 0.28
    if np.count_nonzero(roi_eval) < int(50 * scale * scale):
        roi_eval = eff_alpha > 0.12
    skin_roi = (cheek_m > 0) & (eff_alpha > 0.35)
    if np.count_nonzero(skin_roi) < int(25 * scale * scale):
        skin_roi = roi_eval
    lip_eval = lip_zone > 0.45
    brow_eval = brow_zone > 0.35
    spatial_fb = (base_mask > 0.25).astype(np.float32)

    # Precompute target-driven inverse shading & redness neutralization masks (trough below 卧蚕 + lower-lid margin + nose alar wings)
    k_sh15 = max(7, int(round(15 * scale)) | 1)
    k_sh13 = max(7, int(round(13 * scale)) | 1)
    ue_comp_m = np.zeros((h, w), dtype=np.float32)
    for s_pts in (
        pr[[111, 117, 118, 119, 120, 121]] + np.array([0.0, 9.0 * scale], np.float32),
        pr[[340, 346, 347, 348, 349, 350]] + np.array([0.0, 9.0 * scale], np.float32),
    ):
        cv2.polylines(ue_comp_m, [np.round(s_pts).astype(np.int32)], False, 1.0, thickness=max(3, int(round(6 * scale))))
    ue_comp_m = cv2.GaussianBlur(ue_comp_m, (k_sh15, k_sh15), 4.5 * scale) * (1.0 - 0.55 * aeg_str)

    ue_margin_m = np.zeros((h, w), dtype=np.float32)
    for s_pts in (
        pr[[144, 145, 153, 154, 118, 119]] + np.array([0.0, 4.0 * scale], np.float32),
        pr[[373, 374, 380, 381, 347, 348]] + np.array([0.0, 4.0 * scale], np.float32),
    ):
        cv2.polylines(ue_margin_m, [np.round(s_pts).astype(np.int32)], False, 1.0, thickness=max(3, int(round(5 * scale))))
    ue_margin_m = cv2.GaussianBlur(ue_margin_m, (k_sh13, k_sh13), 3.8 * scale)

    nose_side_m = np.zeros((h, w), dtype=np.float32)
    ipd_pr = max(20.0 * scale, float(np.linalg.norm(pr[473] - pr[468])))
    for sgn in (-1.0, 1.0):
        ns_pts = pr[[6, 197, 195, 5]] + np.array([sgn * 0.14 * ipd_pr, 0.0], np.float32)
        cv2.polylines(nose_side_m, [np.round(ns_pts).astype(np.int32)], False, 1.0, thickness=max(3, int(round(6 * scale))))
    for nw_idx in ([48, 49, 102, 129, 209], [278, 279, 331, 358, 429]):
        cv2.polylines(nose_side_m, [np.round(pr[nw_idx]).astype(np.int32)], False, 0.85, thickness=max(3, int(round(6 * scale))))
    nose_side_m = cv2.GaussianBlur(nose_side_m, (k_sh15, k_sh15), 4.5 * scale)

    src_lab = albedo_lab.copy()
    rmse_hist = []
    best_rmse = float('inf')
    best_rgba = None
    prev_rmse = None

    for iter_idx in range(max(1, int(iters))):
        src_u8 = cv2.cvtColor(np.round(np.clip(src_lab, 0.0, 255.0)).astype(np.uint8), cv2.COLOR_LAB2RGB)
        rgba_uv = rasterize_with_lut(src_u8, eff_alpha, lut)
        Image.fromarray(rgba_uv, 'RGBA').save(out_png, compress_level=1)
        r_path = render_with_overlay_fn(out_png, 'over')
        R_raw = cv2.cvtColor(cv2.imread(str(r_path)), cv2.COLOR_BGR2RGB)
        R_k = (R_raw if R_raw.shape[:2] == (h, w) else cv2.resize(R_raw, (w, h), interpolation=cv2.INTER_LANCZOS4)).astype(np.float32)
        rmse = float(np.sqrt(np.mean((goal_work - R_k)[roi_eval] ** 2)))
        rmse_hist.append(round(rmse, 3))
        if rmse < best_rmse:
            best_rmse = rmse
            best_rgba = rgba_uv
        if rmse < 4.0 or (iter_idx >= 2 and prev_rmse is not None and (prev_rmse - rmse) < 0.25):
            break
        prev_rmse = rmse

        R_lab = cv2.cvtColor(np.round(R_k).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        err_lab = goal_lab_work - R_lab
        l_ratio = float(np.clip(
            np.median(goal_lab_work[skin_roi, 0]) / max(float(np.median(R_lab[skin_roi, 0])), 20.0),
            0.72, 1.32,
        ))
        l_mult = 0.70 * l_ratio + 0.30
        d_glob = np.median(err_lab[skin_roi], axis=0)
        da_glob = float(np.clip(0.65 * d_glob[1], -10.0, 10.0))
        db_glob = float(np.clip(0.65 * d_glob[2], -10.0, 10.0))
        dL_sp = np.clip(0.30 * cv2.GaussianBlur(err_lab[..., 0], (0, 0), 14.0 * scale), -6.0, 6.0) * spatial_fb * (1.0 - 0.75 * feat_keep)

        # Render-aware adaptive inverse shading & redness lift for excess 3D under-eye / nose-wall shadow over target
        dL_inv = 0.0
        da_inv = 0.0
        if t_vp is not None:
            try:
                R_512 = R_raw if R_raw.shape[:2] == (512, 512) else cv2.resize(R_raw, (512, 512), interpolation=cv2.INTER_AREA)
                r_vp = visual_audit.extract_visual_profile(np.round(np.clip(R_512, 0.0, 255.0)).astype(np.uint8))
                ex_ue = max(0.0, float(r_vp['undereye_luma_gap']) - float(t_vp['undereye_luma_gap']) - 0.8)
                ex_nb = max(0.0, float(r_vp['nose_bridge_contrast']) - float(t_vp['nose_bridge_contrast']) - 1.5)
                ex_ue_a = max(0.0, float(r_vp.get('undereye_a_gap', 0.0)) - float(t_vp.get('undereye_a_gap', 0.0)) - 1.0)
                dL_inv = min(10.0, ex_ue * 1.15) * ue_comp_m + min(8.5, ex_nb * 0.90) * nose_side_m
                da_inv = min(9.0, ex_ue_a * 0.85) * ue_margin_m
            except Exception:
                dL_inv = 0.0
                da_inv = 0.0

        # Localized closed-loop feedback for lips and photo brows
        dL_loc, da_loc, db_loc = 0.0, 0.0, 0.0
        if regional_feedback:
            if np.any(lip_eval):
                d_lip = np.median(err_lab[lip_eval], axis=0) - d_glob
                dL_loc = dL_loc + float(np.clip(0.45 * d_lip[0], -7.0, 7.0)) * lip_zone
                da_loc = da_loc + float(np.clip(0.55 * d_lip[1], -8.0, 8.0)) * lip_zone
                db_loc = db_loc + float(np.clip(0.45 * d_lip[2], -6.0, 6.0)) * lip_zone
            if use_photo_brows and np.any(brow_eval):
                d_brow = np.median(err_lab[brow_eval], axis=0) - d_glob
                dL_loc = dL_loc + float(np.clip(0.50 * d_brow[0], -12.0, 10.0)) * brow_zone

        src_lab[..., 0] = np.clip(src_lab[..., 0] * l_mult + dL_sp + dL_inv + dL_loc, 8.0, 245.0)
        src_lab[..., 1] = np.clip(src_lab[..., 1] + da_glob * (0.4 + 0.6 * eff_alpha) - da_inv + da_loc, 90.0, 182.0)
        src_lab[..., 2] = np.clip(src_lab[..., 2] + db_glob * (0.4 + 0.6 * eff_alpha) + db_loc, 95.0, 185.0)
    else:
        src_u8 = cv2.cvtColor(np.round(np.clip(src_lab, 0.0, 255.0)).astype(np.uint8), cv2.COLOR_LAB2RGB)
        rgba_final = rasterize_with_lut(src_u8, eff_alpha, lut)
        Image.fromarray(rgba_final, 'RGBA').save(out_png, compress_level=1)
        r_final = render_with_overlay_fn(out_png, 'over')
        Rf_raw = cv2.cvtColor(cv2.imread(str(r_final)), cv2.COLOR_BGR2RGB)
        R_f = (Rf_raw if Rf_raw.shape[:2] == (h, w) else cv2.resize(Rf_raw, (w, h), interpolation=cv2.INTER_LANCZOS4)).astype(np.float32)
        rmse_f = float(np.sqrt(np.mean((goal_work - R_f)[roi_eval] ** 2)))
        rmse_hist.append(round(rmse_f, 3))
        if best_rgba is not None and best_rmse < rmse_f:
            Image.fromarray(best_rgba, 'RGBA').save(out_png, compress_level=1)

    return out_png, dict(rmse_hist=rmse_hist, sr_used=sr_used, sr_arc=round(sr_arc, 4), tex_size=int(tex_size), work_size=int(w))


def set_overlay(png_path_or_none, mode='under'):
    if png_path_or_none is None:
        return request('faceoverlay', mode, 'clear')
    name = 'ov_' + png_path_or_none.stem[:40]
    dst = WORK / (name + '.png')
    if dst.resolve() != png_path_or_none.resolve():
        dst.write_bytes(png_path_or_none.read_bytes())
    return request('faceoverlay', mode, name)
