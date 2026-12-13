"""Dense 40-dim normalized facial geometry metrics (vertical ratios, upper/lower lip split, philtrum, jaw)."""
import numpy as np
from .vision import detectors

DENSE_FEATURES = [
    '外眼角宽', '内眼角距', '眼裂宽', '眼裂高', '眼尾上扬',
    '上睑内y', '上睑中y', '上睑外y', '下睑中y', '虹膜占比',
    '眉头间距', '眉宽', '眉眼内距', '眉眼中距', '眉眼外距',
    '鼻梁长', '鼻翼宽', '鼻孔宽', '鼻梁宽', '人中长',
    '嘴宽', '上唇厚', '下唇厚', '上下唇比', '嘴角走势', '嘴唇y',
    '太阳穴宽', '颧弓宽', '中颊宽', '下颌角宽', '下颌下宽', '下巴尖宽',
    '鼻尖y', '鼻底y', '下巴y', '下唇至下巴', '脸高宽比', '下颌颧骨比', '眼宽脸宽比', '眼高宽比',
]

DENSE_SCALE = np.array([
    0.045, 0.030, 0.025, 0.015, 0.035,
    0.015, 0.015, 0.015, 0.015, 0.040,
    0.030, 0.035, 0.020, 0.020, 0.022,
    0.040, 0.025, 0.025, 0.020, 0.018,
    0.035, 0.012, 0.014, 0.140, 0.018, 0.030,
    0.055, 0.050, 0.050, 0.045, 0.040, 0.030,
    0.032, 0.032, 0.055, 0.035, 0.050, 0.035, 0.014, 0.025,
], dtype=np.float32)


def dense_features(rgb):
    """Extract 32 iris-span-normalized, roll-corrected facial features."""
    res = detectors()[1].process(rgb).multi_face_landmarks or []
    if len(res) != 1:
        raise ValueError('无法定位单张人脸关键点')
    p = np.array([(pt.x * rgb.shape[1], pt.y * rgb.shape[0]) for pt in res[0].landmark], dtype=np.float32)
    axis = p[473] - p[468]
    span = float(np.linalg.norm(axis))
    if span < 18.0:
        raise ValueError('人脸区域过小')
    u = axis / span
    R = np.array([u, [-u[1], u[0]]], dtype=np.float32)
    q = (p - 0.5 * (p[468] + p[473])) @ R.T / span

    def dist(i, j):
        return float(np.linalg.norm(q[i] - q[j]))

    eye_w = 0.5 * (dist(33, 133) + dist(263, 362))
    eye_h = 0.5 * (dist(159, 145) + dist(386, 374))
    tilt = 0.5 * ((q[133, 1] - q[33, 1]) + (q[362, 1] - q[263, 1])) / max(eye_w, 1e-4)
    up_in = 0.5 * (q[158, 1] + q[385, 1])
    up_mid = 0.5 * (q[159, 1] + q[386, 1])
    up_out = 0.5 * (q[160, 1] + q[387, 1])
    lo_mid = 0.5 * (q[145, 1] + q[374, 1])
    iris_r = 0.5 * (dist(469, 471) + dist(474, 476)) / max(eye_w, 1e-4)

    brow_in_gap = 0.5 * ((q[159, 1] - q[55, 1]) + (q[386, 1] - q[285, 1]))
    brow_mid_gap = 0.5 * ((q[159, 1] - q[105, 1]) + (q[386, 1] - q[334, 1]))
    brow_out_gap = 0.5 * ((q[159, 1] - q[70, 1]) + (q[386, 1] - q[300, 1]))
    brow_span = 0.5 * (dist(55, 70) + dist(285, 300))

    up_lip = dist(0, 13)
    lo_lip = dist(14, 17)
    lip_ratio = up_lip / max(lo_lip, 1e-4)
    mouth_corner_dy = 0.5 * (q[61, 1] + q[291, 1]) - q[13, 1]
    mouth_y = q[13, 1]

    face_w = dist(234, 454)
    jaw_w = dist(172, 397)
    chin_y = float(q[152, 1])
    chin_below_lip = chin_y - float(q[17, 1])
    face_h_over_w = (chin_y - float(q[10, 1])) / max(face_w, 1e-4)

    feat = np.array([
        dist(33, 263),
        dist(133, 362),
        eye_w,
        eye_h,
        tilt,
        up_in, up_mid, up_out, lo_mid, iris_r,
        dist(55, 285), brow_span, brow_in_gap, brow_mid_gap, brow_out_gap,
        dist(168, 1), dist(48, 278), dist(98, 327), dist(195, 419), dist(2, 0),
        dist(61, 291), up_lip, lo_lip, lip_ratio, mouth_corner_dy, mouth_y,
        dist(127, 356), face_w, dist(93, 323), jaw_w, dist(150, 379), dist(148, 377),
        float(q[1, 1]), float(q[2, 1]), chin_y, chin_below_lip,
        face_h_over_w, jaw_w / max(face_w, 1e-4), eye_w / max(face_w, 1e-4), eye_h / max(eye_w, 1e-4),
    ], dtype=np.float32)
    return feat


def dense_loss(f_render, f_target):
    return float(np.sqrt(np.mean(((f_render - f_target) / DENSE_SCALE) ** 2)))
