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


def inpaint_hair_strands(warped_rgb, pr):
    """Detect and cleanly inpaint forehead bangs & outer-brow temple hair outside facial features."""
    h, w = warped_rgb.shape[:2]
    luma = warped_rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)

    cheek_m = np.zeros((h, w), dtype=np.uint8)
    for c_idx in ([117, 118, 101, 205, 187, 123], [346, 347, 330, 425, 411, 352]):
        cv2.fillPoly(cheek_m, [np.round(pr[c_idx]).astype(np.int32)], 1)
    skin_vals = luma[cheek_m > 0]
    skin_luma = float(np.median(skin_vals)) if len(skin_vals) else 170.0

    # Protected anatomical features (eyes + 5px, brows core + 1px, nostrils, mouth)
    prot_eyes = np.zeros((h, w), dtype=np.uint8)
    for e_idx in ([33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
                  [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382],
                  [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146],
                  [98, 97, 2, 326, 327, 278, 344, 440, 4, 220, 115, 48]):
        cv2.fillPoly(prot_eyes, [np.round(pr[e_idx]).astype(np.int32)], 1)
    prot = cv2.dilate(prot_eyes, np.ones((11, 11), np.uint8))

    prot_brows = np.zeros((h, w), dtype=np.uint8)
    for b_idx in ([55, 65, 52, 53, 46, 70, 63, 105, 66, 107],
                  [285, 295, 282, 283, 276, 300, 293, 334, 296, 336]):
        cv2.fillPoly(prot_brows, [np.round(pr[b_idx]).astype(np.int32)], 1)
    prot |= cv2.dilate(prot_brows, np.ones((3, 3), np.uint8))

    # Hair strands anywhere outside protected eyes/brows, especially above upper eyelid line
    eye_top_y = float(min(pr[159, 1], pr[386, 1]) - 3.0)
    yy = np.arange(h, dtype=np.float32)[:, None]
    hair_dark = ((luma < 0.70 * skin_luma) | ((yy < eye_top_y) & (luma < 0.82 * skin_luma))) & (prot == 0)
    hair_mask = cv2.dilate(hair_dark.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))

    if np.count_nonzero(hair_mask) < 10:
        return warped_rgb
    bgr = cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2BGR)
    clean_bgr = cv2.inpaint(bgr, hair_mask, 7, cv2.INPAINT_TELEA)
    clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
    soft = cv2.GaussianBlur(hair_mask.astype(np.float32) / 255.0, (7, 7), 2.0)[..., None]
    smooth_rgb = cv2.GaussianBlur(clean_rgb, (5, 5), 1.5)
    out = warped_rgb.astype(np.float32) * (1.0 - soft) + smooth_rgb.astype(np.float32) * soft
    return np.clip(out, 0, 255).astype(np.uint8)


def match_skin_lab_global(warped_rgb, hs2_rgb, pr, mode='over', skin_color=None):
    """Global cheek-skin LAB transfer + highlight compression, with linear albedo compensation for FaceTex."""
    h, w = warped_rgb.shape[:2]
    w_lab = cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(hs2_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    cheek_m = np.zeros((h, w), dtype=np.uint8)
    for c_idx in ([117, 118, 101, 205, 187, 123], [346, 347, 330, 425, 411, 352]):
        cv2.fillPoly(cheek_m, [np.round(pr[c_idx]).astype(np.int32)], 1)
    luma_w = warped_rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    valid = (cheek_m > 0) & (luma_w > 75.0)
    if np.count_nonzero(valid) < 25:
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

    # Suppress reddish under-eye crescent so HS2 lower eyelid detail doesn't double into red puffy bags
    undereye = np.zeros((h, w), dtype=np.float32)
    for lo_idx in ([33, 7, 163, 144, 145, 153, 154, 155, 133],
                   [263, 249, 390, 373, 374, 380, 381, 382, 362]):
        pts_u = np.round(pr[lo_idx] + np.array([0.0, 8.0], dtype=np.float32)).astype(np.int32)
        cv2.polylines(undereye, [pts_u], False, 1.0, thickness=8)
    undereye = cv2.GaussianBlur(undereye, (15, 15), 4.5)
    red_ex = np.maximum(0.0, out_lab[..., 1] - r_med[1])
    out_lab[..., 1] = np.clip(out_lab[..., 1] - 0.48 * undereye * red_ex, 0.0, 255.0)

    out_rgb = cv2.cvtColor(np.round(out_lab).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

    if mode == 'under' and skin_color is not None:
        sc = np.asarray(skin_color[:3], dtype=np.float32)
        ratio = np.maximum(sc / max(float(sc.mean()), 0.2), 0.65)
        # Gently pre-attenuate chroma so FaceTex * skinColor stays warm without turning gray or neon yellow
        out_rgb = np.clip(out_rgb / (ratio[None, None, :] ** 0.45) * 0.98, 0.0, 255.0)
    return np.round(out_rgb).astype(np.uint8)


def build_core_mask(warped_rgb, pr, mask_style='core', include_brows=True):
    """Build smooth full-face UV alpha mask excluding temple hair corners, eyeballs, and 1px lip slit."""
    h, w = warped_rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)

    if include_brows:
        brow_arc = pr[[139, 70, 63, 105, 66, 107, 9, 336, 296, 334, 293, 300, 368]].copy()
        brow_arc[1:-1, 1] -= 7.0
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
        mask *= np.clip((y_cut - yy) / 22.0, 0.0, 1.0)

    mask = cv2.GaussianBlur(mask, (23, 23), 7.5)

    # Cut out eyeball openings strictly + thin 1px inner lip-parting seam only (preserving whole lips & Cupid's bow!)
    cut = np.ones((h, w), dtype=np.float32)
    for e_idx in ([33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
                  [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]):
        cv2.fillPoly(cut, [np.round(pr[e_idx]).astype(np.int32)], 0.0)
    cut = cv2.GaussianBlur(cut, (5, 5), 1.1)

    mouth_slit = np.ones((h, w), dtype=np.float32)
    slit_pts = np.round(pr[[78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]]).astype(np.int32)
    cv2.polylines(mouth_slit, [slit_pts], False, 0.0, thickness=1)
    mouth_slit = cv2.GaussianBlur(mouth_slit, (3, 3), 0.7)

    mask *= cut * mouth_slit
    return np.clip(mask, 0.0, 1.0)


def rasterize_to_uv(rgb_512, alpha_512, fuv_path, tex_size=1024):
    """Bake 512x512 RGB+alpha directly onto the live deformed head's UV map via BakeMesh projection."""
    verts, tris = read_fuv(fuv_path)
    src_rgba = np.dstack([rgb_512, np.round(np.clip(alpha_512, 0.0, 1.0) * 255.0).astype(np.uint8)])

    out = np.zeros((tex_size, tex_size, 4), dtype=np.uint8)
    h, w = rgb_512.shape[:2]

    for i0, i1, i2 in tris:
        v0, v1, v2 = verts[i0], verts[i1], verts[i2]
        mean_f = float(np.mean([v0[4], v1[4], v2[4]]))
        if mean_f < 0.01:
            continue
        sx = np.array([v0[2], v1[2], v2[2]], dtype=np.float32)
        sy = np.array([v0[3], v1[3], v2[3]], dtype=np.float32)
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
        patch = cv2.warpAffine(src_rgba[sy0:sy1, sx0:sx1], M, (ux1 - ux0, vy1 - vy0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        falloff = float(np.clip((mean_f - 0.02) / 0.38, 0.0, 1.0))
        patch[..., 3] = np.round(patch[..., 3].astype(np.float32) * falloff).astype(np.uint8)

        tri_m = np.zeros((vy1 - vy0, ux1 - ux0), dtype=np.uint8)
        cv2.fillConvexPoly(tri_m, np.round(dst_tri).astype(np.int32), 1)
        dst = out[vy0:vy1, ux0:ux1]
        sel = (tri_m > 0) & (patch[..., 3] > dst[..., 3])
        dst[sel] = patch[sel]

    # Dilate RGB into zero-alpha borders to eliminate mipmap dark seams
    rgb = out[..., :3].copy()
    alp = out[..., 3]
    k = np.ones((3, 3), np.uint8)
    valid = (alp > 4).astype(np.uint8)
    for _ in range(5):
        dil = cv2.dilate(rgb, k)
        vnext = cv2.dilate(valid, k)
        fill = (valid == 0) & (vnext > 0)
        rgb[fill] = dil[fill]
        valid = vnext
    out[..., :3] = rgb
    return out


def bake_face_overlay(target_rgb, hs2_rgb, fuv_path, out_png, opacity=0.70, mask_style='core', include_brows=True, tex_size=1024, mode='over', skin_color=None):
    """End-to-end CPU bake of hair-inpainted, globally color-matched photo detail onto HS2 face UV."""
    warped, pr = warp_photo_to_render(target_rgb, hs2_rgb)
    clean_warped = inpaint_hair_strands(warped, pr)
    mask = build_core_mask(clean_warped, pr, mask_style=mask_style, include_brows=include_brows)
    eq_rgb = match_skin_lab_global(clean_warped, hs2_rgb, pr, mode=mode, skin_color=skin_color)
    rgba_uv = rasterize_to_uv(eq_rgb, mask * float(opacity), fuv_path, tex_size=tex_size)
    Image.fromarray(rgba_uv, 'RGBA').save(out_png)
    return out_png, eq_rgb, mask


def set_overlay(png_path_or_none, mode='under'):
    if png_path_or_none is None:
        return request('faceoverlay', mode, 'clear')
    name = 'ov_' + png_path_or_none.stem[:40]
    dst = WORK / (name + '.png')
    if dst.resolve() != png_path_or_none.resolve():
        dst.write_bytes(png_path_or_none.read_bytes())
    return request('faceoverlay', mode, name)
