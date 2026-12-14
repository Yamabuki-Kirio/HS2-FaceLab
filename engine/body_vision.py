"""Lightweight CPU body-proportion analyzer using MediaPipe Pose + segmentation."""
import cv2
import numpy as np
from .vision import image, mp, detectors

BODY_FEATURES = [
    '肩骨宽', '肩外宽', '颈宽', '上胸宽', '下胸宽',
    '腰宽', '腰高比', '下腰宽', '臀外宽', '髋骨宽',
    '大腿上', '大腿下', '小腿', '脚踝',
    '上臂', '前臂', '腿身比', '头身比',
]

SIDE_FEATURES = ['胸厚', '腰厚', '臀厚', '大腿厚']

_POSE = None


def _pose():
    global _POSE
    if _POSE is None:
        _POSE = mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=2,
            enable_segmentation=True,
            min_detection_confidence=0.55,
        )
    return _POSE


def _clean_mask(seg_mask, cx, cy):
    binary = (seg_mask > 0.45).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k, iterations=1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if n <= 1:
        return binary
    ix = int(np.clip(round(cx), 0, binary.shape[1] - 1))
    iy = int(np.clip(round(cy), 0, binary.shape[0] - 1))
    lbl = labels[iy, ix]
    if lbl == 0:
        lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == lbl).astype(np.uint8)


def _rotate_pose(rgb, mask, pts):
    sh_mid = 0.5 * (pts[11] + pts[12])
    hip_mid = 0.5 * (pts[23] + pts[24])
    v = hip_mid - sh_mid
    norm = float(np.linalg.norm(v))
    if norm < 20.0:
        raise ValueError('人物躯干过小，请换用更清晰的全身或半身照片')
    # Rotate so hip_mid - sh_mid aligns with +y (0, 1).
    angle_rad = np.arctan2(v[0], v[1])
    angle_deg = float(np.degrees(angle_rad))
    h, w = rgb.shape[:2]
    pad = int(0.25 * max(h, w))
    cw, ch = w + 2 * pad, h + 2 * pad
    center = (w * 0.5, h * 0.5)
    M = cv2.getRotationMatrix2D(center, -angle_deg, 1.0)
    M[0, 2] += pad
    M[1, 2] += pad
    bg = tuple(int(x) for x in np.median(rgb[:4, :4], axis=(0, 1)))
    rgb_r = cv2.warpAffine(rgb, M, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=bg)
    mask_r = cv2.warpAffine(mask * 255, M, (cw, ch), flags=cv2.INTER_NEAREST, borderValue=0) > 127
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    pts_r = (np.hstack([pts, ones]) @ M.T).astype(np.float32)
    return rgb_r, mask_r.astype(np.uint8), pts_r


def _arm_barrier(shape, pts, vis, sh_dist):
    """Build a binary barrier along hanging arm segments outside the core torso."""
    h, w = shape
    barrier = np.zeros((h, w), dtype=np.uint8)
    radius = max(3, int(round(0.08 * sh_dist)))
    sh_mid = 0.5 * (pts[11] + pts[12])
    hip_mid = 0.5 * (pts[23] + pts[24])
    for pairs in ((11, 13, 15), (12, 14, 16)):
        for a, b in ((pairs[0], pairs[1]), (pairs[1], pairs[2])):
            if min(vis[a], vis[b]) < 0.35:
                continue
            pa = tuple(np.round(pts[a]).astype(int))
            pb = tuple(np.round(pts[b]).astype(int))
            cv2.line(barrier, pa, pb, 1, thickness=2 * radius)
    # Keep inner torso corridor free so arms close to torso never cut into chest/hips.
    ys = np.arange(h, dtype=np.float32)[:, None]
    t = np.clip((ys - sh_mid[1]) / max(hip_mid[1] - sh_mid[1], 1.0), 0.0, 1.0)
    cx = (1.0 - t) * sh_mid[0] + t * hip_mid[0]
    xs = np.arange(w, dtype=np.float32)[None, :]
    core_half = 0.42 * sh_dist
    barrier[np.abs(xs - cx) < core_half] = 0
    return barrier


def _slice_horiz(mask, barrier, y, cx, max_half):
    h, w = mask.shape
    iy = int(np.clip(round(y), 0, h - 1))
    ix = int(np.clip(round(cx), 0, w - 1))
    if mask[iy, ix] == 0:
        # Search small horizontal offset for torso core
        found = None
        for d in range(1, 12):
            if ix + d < w and mask[iy, ix + d]:
                found = ix + d
                break
            if ix - d >= 0 and mask[iy, ix - d]:
                found = ix - d
                break
        if found is None:
            return 0.0, (ix, iy), (ix, iy)
        ix = found
    xl = ix
    lim_l = max(0, ix - int(max_half))
    while xl > lim_l and mask[iy, xl - 1] and barrier[iy, xl - 1] == 0:
        xl -= 1
    xr = ix
    lim_r = min(w - 1, ix + int(max_half))
    while xr < lim_r and mask[iy, xr + 1] and barrier[iy, xr + 1] == 0:
        xr += 1
    return float(xr - xl + 1), (xl, iy), (xr, iy)


def _slice_perp(mask, pa, pb, frac, max_pos, max_neg):
    h, w = mask.shape
    vec = pb - pa
    length = float(np.linalg.norm(vec))
    if length < 6.0:
        return 0.0, None, None
    u = vec / length
    n = np.array([-u[1], u[0]], dtype=np.float32)
    c = pa + frac * vec

    def walk(direction, max_steps):
        last = c.copy()
        for step in range(1, max(2, int(max_steps)) + 1):
            p = c + direction * step
            px, py = int(round(p[0])), int(round(p[1]))
            if px < 0 or px >= w or py < 0 or py >= h or mask[py, px] == 0:
                break
            last = p
        return last

    p1 = walk(n, max_pos)
    p2 = walk(-n, max_neg)
    width = float(np.linalg.norm(p1 - p2))
    return width, tuple(np.round(p1).astype(int)), tuple(np.round(p2).astype(int))


def _head_landmarks_and_skin(rgb_r, pts_r, mask, torso_len):
    """Locate chin & cheekbone width on a scaled head crop + sample central face skin LAB median."""
    h, w = rgb_r.shape[:2]
    nose = pts_r[0]
    eye_y = float(min(pts_r[2, 1], pts_r[5, 1])) if min(pts_r[2, 1], pts_r[5, 1]) > 0 else float(nose[1] - 0.08 * torso_len)
    sh_mid = 0.5 * (pts_r[11] + pts_r[12])

    hx0 = max(0, int(round(nose[0] - 0.42 * torso_len)))
    hx1 = min(w, int(round(nose[0] + 0.42 * torso_len)))
    hy0 = max(0, int(round(eye_y - 0.52 * torso_len)))
    hy1 = min(h, int(round(eye_y + 0.58 * torso_len)))

    chin_y = None
    face_w = None
    skin_pts = None
    if hx1 - hx0 >= 24 and hy1 - hy0 >= 24:
        crop = rgb_r[hy0:hy1, hx0:hx1]
        up = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR)
        res_f = detectors()[1].process(up).multi_face_landmarks or []
        if res_f:
            lm_f = res_f[0].landmark
            sx = (hx1 - hx0) / 256.0
            sy = (hy1 - hy0) / 256.0
            pts_f = np.array([(hx0 + q.x * 256.0 * sx, hy0 + q.y * 256.0 * sy) for q in lm_f], dtype=np.float32)
            chin_cand = float(pts_f[152, 1])
            fw_cand = float(np.linalg.norm(pts_f[454] - pts_f[234]))
            if nose[1] < chin_cand < sh_mid[1] + 0.15 * torso_len and fw_cand > 8.0:
                chin_y = chin_cand
                face_w = fw_cand
                skin_pts = pts_f[[50, 280, 425, 205]]

    if chin_y is None:
        m_y = 0.5 * (float(pts_r[9, 1]) + float(pts_r[10, 1])) if min(pts_r[9, 1], pts_r[10, 1]) > 0 else float(nose[1] + 0.12 * torso_len)
        chin_y = float(min(sh_mid[1] - 0.05 * torso_len, nose[1] + max(1.9 * max(m_y - nose[1], 0.08 * torso_len), 0.18 * torso_len)))

    lab = cv2.cvtColor(rgb_r, cv2.COLOR_RGB2LAB).astype(np.float32)
    skin_mask_roi = np.zeros((h, w), dtype=np.uint8)
    if skin_pts is not None:
        cv2.fillPoly(skin_mask_roi, [np.round(skin_pts).astype(np.int32)], 1)
    else:
        rx = max(3, int(round(0.08 * torso_len)))
        cy0 = int(np.clip(round(eye_y + 0.05 * torso_len), 0, h - 1))
        cy1 = int(np.clip(round(chin_y - 0.08 * torso_len), cy0 + 1, h))
        cx0 = max(0, int(round(nose[0])) - rx)
        cx1 = min(w, int(round(nose[0])) + rx + 1)
        skin_mask_roi[cy0:cy1, cx0:cx1] = 1
    valid_px = lab[(skin_mask_roi > 0) & (mask > 0)]
    if len(valid_px) < 12:
        valid_px = lab[skin_mask_roi > 0]
    skin_lab_med = np.median(valid_px, axis=0).astype(np.float32) if len(valid_px) else np.array([185.0, 136.0, 140.0], np.float32)
    return chin_y, face_w, lab, skin_lab_med


def _estimate_head_top(mask, pts, torso_len):
    nose = pts[0]
    eye_y = min(pts[2, 1], pts[5, 1]) if min(pts[2, 1], pts[5, 1]) > 0 else nose[1]
    rx = max(6, int(round(0.14 * torso_len)))
    x0 = max(0, int(round(nose[0])) - rx)
    x1 = min(mask.shape[1], int(round(nose[0])) + rx + 1)
    y_lo = max(0, int(round(eye_y - 0.55 * torso_len)))
    y_hi = max(y_lo + 1, int(round(eye_y)))
    cols = np.any(mask[y_lo:y_hi, x0:x1] > 0, axis=1)
    idx = np.where(cols)[0]
    if len(idx):
        return float(y_lo + idx[0])
    return float(eye_y - 0.25 * torso_len)


def analyze_front(rgb):
    res = _pose().process(rgb)
    if not res.pose_landmarks or res.segmentation_mask is None:
        raise ValueError('未能检测到人体姿态，请使用光线充足、全身或半身清晰的正面照')
    h, w = rgb.shape[:2]
    lm = res.pose_landmarks.landmark
    pts = np.array([(p.x * w, p.y * h) for p in lm], dtype=np.float32)
    vis = np.array([p.visibility for p in lm], dtype=np.float32)

    if min(vis[11], vis[12], vis[23], vis[24]) < 0.45:
        raise ValueError('未能稳定定位双肩与髋部，请换用更清晰的正面照片')

    torso_center = 0.25 * (pts[11] + pts[12] + pts[23] + pts[24])
    raw_mask = _clean_mask(res.segmentation_mask, torso_center[0], torso_center[1])
    rgb_r, mask, pts_r = _rotate_pose(rgb, raw_mask, pts)

    sh_mid = 0.5 * (pts_r[11] + pts_r[12])
    hip_mid = 0.5 * (pts_r[23] + pts_r[24])
    torso_len = float(hip_mid[1] - sh_mid[1])
    sh_dist = float(abs(pts_r[12, 0] - pts_r[11, 0]))
    hip_dist = float(abs(pts_r[24, 0] - pts_r[23, 0]))
    if torso_len < 30.0 or sh_dist < 16.0:
        raise ValueError('人物姿态或大小不适合测量')

    head_top_y = _estimate_head_top(mask, pts_r, torso_len)
    ankles_ok = bool(min(vis[27], vis[28]) >= 0.45 and min(pts_r[27, 1], pts_r[28, 1]) > hip_mid[1] + 0.5 * torso_len)
    knees_ok = bool(min(vis[25], vis[26]) >= 0.45 and min(pts_r[25, 1], pts_r[26, 1]) > hip_mid[1] + 0.15 * torso_len)

    if ankles_ok:
        ankle_y = float(0.5 * (pts_r[27, 1] + pts_r[28, 1]))
        # Estimate sole/foot bottom below ankles within tight band
        fy0 = int(np.clip(round(ankle_y), 0, mask.shape[0] - 1))
        fy1 = int(np.clip(round(ankle_y + 0.13 * torso_len), fy0 + 1, mask.shape[0]))
        fx0 = max(0, int(min(pts_r[27, 0], pts_r[28, 0]) - 0.35 * sh_dist))
        fx1 = min(mask.shape[1], int(max(pts_r[27, 0], pts_r[28, 0]) + 0.35 * sh_dist))
        frows = np.where(np.any(mask[fy0:fy1, fx0:fx1] > 0, axis=1))[0]
        foot_y = float(fy0 + frows[-1]) if len(frows) else float(ankle_y + 0.06 * torso_len)
        S = max(foot_y - head_top_y, 1.8 * torso_len)
        partial_body = False
    else:
        S = torso_len / 0.315
        ankle_y = hip_mid[1] + 1.35 * torso_len
        foot_y = head_top_y + S
        partial_body = True

    barrier = _arm_barrier(mask.shape, pts_r, vis, sh_dist)
    cx_at = lambda t: float((1.0 - t) * sh_mid[0] + t * hip_mid[0])
    y_at = lambda t: float(sh_mid[1] + t * torso_len)

    chin_y, face_w, lab_r, skin_lab_med = _head_landmarks_and_skin(rgb_r, pts_r, mask, torso_len)
    dlab = lab_r.astype(np.float32) - np.asarray(skin_lab_med, dtype=np.float32)[None, None, :]
    dL = np.abs(dlab[:, :, 0])
    da = np.abs(dlab[:, :, 1])
    chroma_d = np.hypot(dlab[:, :, 1], dlab[:, :, 2])
    skin_m = (dL < 44.0) & (da < 7.5) & (chroma_d < 9.5)

    lines = []
    # Neck (skin-isolated so dark hair draped over neck does not inflate neck_w)
    neck_y = sh_mid[1] - 0.16 * torso_len
    neck_w, n1, n2 = _slice_horiz(mask, barrier, neck_y, 0.5 * (pts_r[0, 0] + sh_mid[0]), 0.45 * sh_dist)
    skin_neck_w, sn1, sn2 = _slice_horiz((mask & skin_m).astype(np.uint8), barrier, neck_y, 0.5 * (pts_r[0, 0] + sh_mid[0]), 0.42 * sh_dist)
    if 0.18 * sh_dist <= skin_neck_w <= 0.85 * neck_w:
        neck_w, n1, n2 = skin_neck_w, sn1, sn2
    lines.append((n1, n2))

    # Shoulder outer (allow up to 1.55 * sh_dist total width, no arm barrier)
    empty = np.zeros_like(barrier)
    sh_out_w, s1, s2 = _slice_horiz(mask, empty, y_at(0.03), cx_at(0.03), 0.90 * sh_dist)
    lines.append((s1, s2))

    # Upper bust & lower bust
    ub_w, u1, u2 = _slice_horiz(mask, barrier, y_at(0.22), cx_at(0.22), 0.85 * sh_dist)
    lb_w, l1, l2 = _slice_horiz(mask, barrier, y_at(0.37), cx_at(0.37), 0.80 * sh_dist)
    lines.extend([(u1, u2), (l1, l2)])

    # Waist min search across t in [0.46, 0.78]
    best_waist = (1e9, 0.62, (0, 0), (0, 0))
    for t in np.linspace(0.46, 0.78, 17):
        ww, w1, w2 = _slice_horiz(mask, barrier, y_at(t), cx_at(t), 0.75 * sh_dist)
        if ww > 6.0 and ww < best_waist[0]:
            best_waist = (ww, float(t), w1, w2)
    waist_w, waist_t, w1, w2 = best_waist if best_waist[0] < 1e8 else (0.0, 0.62, (0, 0), (0, 0))
    lines.append((w1, w2))

    # Lower waist
    lw_w, lw1, lw2 = _slice_horiz(mask, barrier, y_at(0.84), cx_at(0.84), 0.85 * sh_dist)
    lines.append((lw1, lw2))

    # Hip outer max search across t in [0.95, 1.18]
    best_hip = (0.0, (0, 0), (0, 0))
    for t in np.linspace(0.95, 1.18, 12):
        hw, h1, h2 = _slice_horiz(mask, barrier, y_at(t), cx_at(t), 0.95 * sh_dist)
        if hw > best_hip[0]:
            best_hip = (hw, h1, h2)
    hip_out_w, h1, h2 = best_hip
    lines.append((h1, h2))

    # Legs with inter-leg midline cap
    def leg_pair(aL, bL, aR, bR, frac, ok):
        if not ok:
            return 0.0
        vals = []
        for idx_a, idx_b, other_a, other_b in ((aL, bL, aR, bR), (aR, bR, aL, bL)):
            c = pts_r[idx_a] + frac * (pts_r[idx_b] - pts_r[idx_a])
            oc = pts_r[other_a] + frac * (pts_r[other_b] - pts_r[other_a])
            half_mid = max(3.0, 0.52 * abs(c[0] - oc[0]))
            cap = min(0.55 * sh_dist, half_mid)
            # Determine which normal sign points toward the midline
            u = (pts_r[idx_b] - pts_r[idx_a])
            u = u / max(float(np.linalg.norm(u)), 1.0)
            n = np.array([-u[1], u[0]])
            toward_other = np.dot(oc - c, n)
            cap_pos = cap if toward_other > 0 else 0.55 * sh_dist
            cap_neg = cap if toward_other <= 0 else 0.55 * sh_dist
            wd, p1, p2 = _slice_perp(mask, pts_r[idx_a], pts_r[idx_b], frac, cap_pos, cap_neg)
            if wd > 2.0:
                vals.append(wd)
                if p1 and p2:
                    lines.append((p1, p2))
        return float(np.mean(vals)) if vals else 0.0

    thigh_up_w = leg_pair(23, 25, 24, 26, 0.25, knees_ok)
    thigh_low_w = leg_pair(23, 25, 24, 26, 0.72, knees_ok)
    calf_w = leg_pair(25, 27, 26, 28, 0.35, ankles_ok)
    ankle_w = leg_pair(25, 27, 26, 28, 0.88, ankles_ok)

    # Arms
    def arm_pair(idx_pairs, frac):
        vals = []
        for a, b in idx_pairs:
            if min(vis[a], vis[b]) < 0.45:
                continue
            wd, p1, p2 = _slice_perp(mask, pts_r[a], pts_r[b], frac, 0.22 * sh_dist, 0.22 * sh_dist)
            if wd > 2.0:
                vals.append(wd)
                if p1 and p2:
                    lines.append((p1, p2))
        return float(np.mean(vals)) if vals else 0.0

    up_arm_w = arm_pair(((11, 13), (12, 14)), 0.58)
    forearm_w = arm_pair(((13, 15), (14, 16)), 0.45)

    def _seg_len(a, b):
        if min(vis[a], vis[b]) < 0.45:
            return 0.0
        return float(np.linalg.norm(pts_r[b] - pts_r[a]))

    tc_vals = []
    for h_i, k_i, a_i in ((23, 25, 27), (24, 26, 28)):
        lt = _seg_len(h_i, k_i)
        lc = _seg_len(k_i, a_i)
        if lt > 8.0 and lc > 8.0:
            tc_vals.append(lt / lc)
    thigh_to_calf_ratio = round(float(np.mean(tc_vals)), 4) if tc_vals else 0.0

    arm_tot_vals, up_fore_vals = [], []
    for s_i, e_i, w_i in ((11, 13, 15), (12, 14, 16)):
        lu = _seg_len(s_i, e_i)
        lf = _seg_len(e_i, w_i)
        if lu > 6.0 and lf > 6.0:
            arm_tot_vals.append((lu + lf) / S)
            up_fore_vals.append(lu / lf)
    arm_to_height_ratio = round(float(np.mean(arm_tot_vals)), 4) if arm_tot_vals else 0.0
    up_to_forearm_ratio = round(float(np.mean(up_fore_vals)), 4) if up_fore_vals else 0.0

    sh_bone_ratio = round(float(sh_dist / S), 4)
    hip_bone_ratio = round(float(hip_dist / S), 4)
    sh_to_hip_bone = round(float(sh_dist / max(hip_dist, 1.0)), 4)

    leg_torso = (ankle_y - hip_mid[1]) / S if ankles_ok else 0.0
    head_body = (sh_mid[1] - head_top_y) / S

    # True head & head-shoulder proportions (neck separated from true head height)
    true_head_h = max(12.0, float(chin_y - head_top_y))
    neck_len = max(0.0, float(sh_mid[1] - chin_y))
    eye_y_val = 0.5 * (float(pts_r[2, 1]) + float(pts_r[5, 1])) if min(pts_r[2, 1], pts_r[5, 1]) > 0 else float(pts_r[0, 1] - 0.08 * torso_len)
    hx_lim = 0.55 * sh_dist
    vh_widths = []
    for yy in range(max(0, int(round(eye_y_val - 0.15 * true_head_h))), min(mask.shape[0], int(round(eye_y_val + 0.25 * true_head_h)) + 1)):
        vw, _, _ = _slice_horiz(mask, empty, yy, pts_r[0, 0], hx_lim)
        if vw > 6.0:
            vh_widths.append(vw)
    visual_head_w = float(max(vh_widths)) if vh_widths else (face_w * 1.25 if face_w else 0.65 * sh_dist)
    if face_w is None:
        face_w = 0.74 * visual_head_w

    # Shoulder slope angle (deg, positive = sloping downward outward from neck base to outer shoulder)
    slopes = []
    for sgn in (-1.0, 1.0):
        xi = int(np.clip(round(sh_mid[0] + sgn * 0.48 * sh_dist), 0, mask.shape[1] - 1))
        xo = int(np.clip(round(sh_mid[0] + sgn * 0.85 * sh_dist), 0, mask.shape[1] - 1))
        y_top_lo = max(0, int(round(sh_mid[1] - 0.12 * torso_len)))
        y_top_hi = min(mask.shape[0], int(round(sh_mid[1] + 0.22 * torso_len)))
        col_i = np.where(mask[y_top_lo:y_top_hi, xi] > 0)[0]
        col_o = np.where(mask[y_top_lo:y_top_hi, xo] > 0)[0]
        if len(col_i) and len(col_o):
            dy = float(col_o[0]) - float(col_i[0])
            dx = max(float(abs(xo - xi)), 4.0)
            slopes.append(float(np.degrees(np.arctan2(dy, dx))))
    shoulder_slope_deg = round(float(np.mean(slopes)), 2) if slopes else 0.0

    proportions = dict(
        true_head_height_ratio=round(true_head_h / S, 4),
        neck_to_head_ratio=round(neck_len / true_head_h, 4),
        visual_head_to_shoulder=round(visual_head_w / max(sh_out_w, 1.0), 4),
        visual_head_to_sh_bone=round(visual_head_w / max(sh_dist, 1.0), 4),
        face_to_sh_bone=round(face_w / max(sh_dist, 1.0), 4),
        face_to_shoulder=round(face_w / max(sh_out_w, 1.0), 4),
        upper_lower_ratio=round(torso_len / max(ankle_y - hip_mid[1], 1.0), 4) if ankles_ok else 0.0,
        shoulder_slope_deg=shoulder_slope_deg,
        sh_bone_ratio=sh_bone_ratio,
        hip_bone_ratio=hip_bone_ratio,
        sh_to_hip_bone=sh_to_hip_bone,
        thigh_to_calf_ratio=thigh_to_calf_ratio,
        arm_to_height_ratio=arm_to_height_ratio,
        up_to_forearm_ratio=up_to_forearm_ratio,
    )

    # Loose garment detection via skin coverage on central torso vs shoulder/hip/thigh overhang
    yy_idx = np.arange(mask.shape[0], dtype=np.float32)[:, None]
    xx_idx = np.arange(mask.shape[1], dtype=np.float32)[None, :]
    t_row = np.clip((yy_idx - sh_mid[1]) / max(torso_len, 1.0), 0.0, 1.0)
    cx_row = (1.0 - t_row) * sh_mid[0] + t_row * hip_mid[0]
    torso_core = (mask > 0) & (yy_idx >= y_at(0.15)) & (yy_idx <= y_at(0.85)) & (np.abs(xx_idx - cx_row) < 0.36 * sh_dist)
    torso_skin_frac = float(skin_m[torso_core].mean()) if np.any(torso_core) else 0.0

    sh_overhang = sh_out_w / max(sh_dist, 1.0)
    waist_boxiness = waist_w / max(ub_w, 1e-4)
    hip_overhang = hip_out_w / max(hip_dist, 1.0)
    loose_top = bool(torso_skin_frac < 0.22 and (sh_overhang > 1.26 or waist_boxiness > 0.88))
    loose_bottom = bool(torso_skin_frac < 0.22 and (hip_overhang > 2.22 or (thigh_up_w > 0 and calf_w > 0 and thigh_up_w / calf_w > 2.10)))
    clothed_loose = bool(loose_top or loose_bottom)

    skeletal_proportions = dict(
        true_head_height_ratio=proportions['true_head_height_ratio'],
        face_to_sh_bone=proportions['face_to_sh_bone'],
        sh_bone_ratio=sh_bone_ratio,
        hip_bone_ratio=hip_bone_ratio,
        sh_to_hip_bone=sh_to_hip_bone,
        neck_to_head_ratio=proportions['neck_to_head_ratio'],
        upper_lower_ratio=proportions['upper_lower_ratio'],
        thigh_to_calf_ratio=thigh_to_calf_ratio,
        arm_to_height_ratio=arm_to_height_ratio,
        up_to_forearm_ratio=up_to_forearm_ratio,
    )
    clothed_proportions = dict(
        visual_head_to_shoulder=proportions['visual_head_to_shoulder'],
        visual_head_to_sh_bone=proportions['visual_head_to_sh_bone'],
        face_to_shoulder=proportions['face_to_shoulder'],
        shoulder_slope_deg=shoulder_slope_deg,
        sh_overhang=round(float(sh_overhang), 4),
        clothed_loose=clothed_loose,
        loose_top=loose_top,
        loose_bottom=loose_bottom,
    )

    feat = np.array([
        sh_dist / S,
        sh_out_w / S,
        neck_w / S,
        ub_w / S,
        lb_w / S,
        waist_w / S,
        waist_t,
        lw_w / S,
        hip_out_w / S,
        hip_dist / S,
        thigh_up_w / S,
        thigh_low_w / S,
        calf_w / S,
        ankle_w / S,
        up_arm_w / S,
        forearm_w / S,
        leg_torso,
        head_body,
    ], dtype=np.float32)

    weights = np.array([
        1.0, 0.9, 0.65 if neck_w / max(sh_dist, 1.0) < 0.48 else 0.20,
        0.9, 0.9, 1.0, 0.8, 0.95, 1.0, 0.95,
        1.0 if thigh_up_w > 0 else 0.0,
        0.9 if thigh_low_w > 0 else 0.0,
        0.95 if calf_w > 0 else 0.0,
        0.75 if ankle_w > 0 else 0.0,
        0.7 if up_arm_w > 0 else 0.0,
        0.6 if forearm_w > 0 else 0.0,
        0.9 if ankles_ok else 0.0,
        0.8,
    ], dtype=np.float32)

    if loose_top:
        for idx_g, scale_g, w_g in ((1, 0.86, 0.40), (3, 0.82, 0.22), (4, 0.82, 0.20), (5, 0.80, 0.22), (7, 0.82, 0.22), (14, 0.84, 0.35), (15, 0.86, 0.35)):
            feat[idx_g] *= scale_g
            weights[idx_g] = min(float(weights[idx_g]), w_g)
    if loose_bottom:
        for idx_g, scale_g, w_g in ((8, 0.86, 0.42), (10, 0.82, 0.38)):
            feat[idx_g] *= scale_g
            weights[idx_g] = min(float(weights[idx_g]), w_g)

    # Diagnostic overlay
    overlay = rgb_r.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (115, 228, 206), 2)
    for a, b in ((11, 12), (23, 24), (11, 23), (12, 24), (23, 25), (24, 26), (25, 27), (26, 28)):
        if min(vis[a], vis[b]) >= 0.45:
            cv2.line(overlay, tuple(np.round(pts_r[a]).astype(int)), tuple(np.round(pts_r[b]).astype(int)), (90, 170, 255), 2)
    for p1, p2 in lines:
        if p1 != (0, 0) and p2 != (0, 0):
            cv2.line(overlay, p1, p2, (255, 120, 90), 2)
    cv2.line(overlay, (int(sh_mid[0] - 30), int(head_top_y)), (int(sh_mid[0] + 30), int(head_top_y)), (255, 220, 90), 2)

    # Crop overlay nicely around person bounding box
    ys, xs = np.where(mask > 0)
    if len(ys):
        pad_x = max(24, int(0.12 * (xs.max() - xs.min())))
        pad_y = max(24, int(0.06 * (ys.max() - ys.min())))
        y0 = max(0, int(ys.min()) - pad_y)
        y1 = min(overlay.shape[0], int(ys.max()) + pad_y)
        x0 = max(0, int(xs.min()) - pad_x)
        x1 = min(overlay.shape[1], int(xs.max()) + pad_x)
        overlay = overlay[y0:y1, x0:x1]

    yaw_proxy = float(abs(pts_r[0, 0] - sh_mid[0]) / max(sh_dist, 1.0))
    meta = dict(
        partial_body=partial_body,
        ankles_ok=ankles_ok,
        knees_ok=knees_ok,
        yaw_proxy=yaw_proxy,
        torso_px=torso_len,
        scale_px=float(S),
        confidence=float(np.mean(vis[[11, 12, 23, 24]])),
        reliable=bool(yaw_proxy < 0.32 and torso_len >= 40.0),
        clothed_loose=clothed_loose,
        loose_top=loose_top,
        loose_bottom=loose_bottom,
        torso_skin_frac=round(torso_skin_frac, 3),
        proportions=proportions,
        skeletal_proportions=skeletal_proportions,
        clothed_proportions=clothed_proportions,
    )
    return feat, weights, meta, overlay


def analyze_side(rgb):
    res = _pose().process(rgb)
    if not res.pose_landmarks or res.segmentation_mask is None:
        raise ValueError('未能检测到侧面人体姿态')
    h, w = rgb.shape[:2]
    lm = res.pose_landmarks.landmark
    pts = np.array([(p.x * w, p.y * h) for p in lm], dtype=np.float32)
    vis = np.array([p.visibility for p in lm], dtype=np.float32)
    if max(vis[11], vis[12]) < 0.45 or max(vis[23], vis[24]) < 0.45:
        raise ValueError('未能定位侧面肩髋位置')
    sh = pts[11] if vis[11] >= vis[12] else pts[12]
    hip = pts[23] if vis[23] >= vis[24] else pts[24]
    raw_mask = _clean_mask(res.segmentation_mask, 0.5 * (sh[0] + hip[0]), 0.5 * (sh[1] + hip[1]))
    # Rotate by single-side torso axis
    pts_s = pts.copy()
    pts_s[11] = pts_s[12] = sh
    pts_s[23] = pts_s[24] = hip
    rgb_r, mask, pts_r = _rotate_pose(rgb, raw_mask, pts_s)
    sh_y = float(pts_r[11, 1])
    hip_y = float(pts_r[23, 1])
    torso_len = max(hip_y - sh_y, 20.0)
    head_top_y = _estimate_head_top(mask, pts_r, torso_len)
    ank_vis = max(vis[27], vis[28])
    ank_y = float(pts_r[27, 1] if vis[27] >= vis[28] else pts_r[28, 1])
    if ank_vis >= 0.45 and ank_y > hip_y + 0.5 * torso_len:
        S = max(ank_y + 0.05 * torso_len - head_top_y, 1.8 * torso_len)
    else:
        S = torso_len / 0.315

    def span_at(y):
        iy = int(np.clip(round(y), 0, mask.shape[0] - 1))
        cols = np.where(mask[iy] > 0)[0]
        if len(cols) < 2:
            return 0.0, None
        return float(cols[-1] - cols[0] + 1), (int(cols[0]), iy, int(cols[-1]))

    empty = np.zeros_like(mask)
    _ = empty
    bust_d, b_seg = span_at(sh_y + 0.25 * torso_len)
    waist_d, w_seg = span_at(sh_y + 0.62 * torso_len)
    hip_d, h_seg = span_at(hip_y + 0.06 * torso_len)
    knee_vis = max(vis[25], vis[26])
    knee_y = float(pts_r[25, 1] if vis[25] >= vis[26] else pts_r[26, 1])
    if knee_vis >= 0.45 and knee_y > hip_y + 0.15 * torso_len:
        thigh_d, t_seg = span_at(hip_y + 0.30 * (knee_y - hip_y))
    else:
        thigh_d, t_seg = 0.0, None

    overlay = rgb_r.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (115, 228, 206), 2)
    for seg in (b_seg, w_seg, h_seg, t_seg):
        if seg:
            cv2.line(overlay, (seg[0], seg[1]), (seg[2], seg[1]), (255, 160, 90), 2)

    feat = np.array([bust_d / S, waist_d / S, hip_d / S, thigh_d / S], dtype=np.float32)
    weights = np.array([1.0 if bust_d > 0 else 0.0, 1.0 if waist_d > 0 else 0.0,
                        1.0 if hip_d > 0 else 0.0, 0.9 if thigh_d > 0 else 0.0], dtype=np.float32)
    meta = dict(scale_px=float(S), torso_px=float(torso_len))
    return feat, weights, meta, overlay
