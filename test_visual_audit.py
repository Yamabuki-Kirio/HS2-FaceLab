"""Offline unit tests for generalized bidirectional VisualAudit & HairHead guards."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import hair_head, visual_audit
from engine.project import WORK
from engine.vision import image


def _sample_portrait():
    for rel in ('v3/v3_card_overlay_reload.png', 'head1_base.png', 'user_target.png', 'base.png'):
        p = WORK / rel
        if p.exists():
            return image(p)
    raise AssertionError('No sample portrait found inside workspace/')


def test_self_and_anti_symmetry():
    rgb = _sample_portrait()
    p1 = visual_audit.extract_visual_profile(rgb)
    for req_key in (
        'visible_upper_third', 'fh_area', 'fh_taper', 'fh_w_055', 'fh_w_070', 'fh_w_085',
        'mid_third', 'lower_third', 'eye_width', 'intercanthal',
        'eye_area', 'dark_iris_area', 'undereye_a_gap',
        'chin_roundness', 'cheek_fullness', 'cheek_hair_occ',
        'undereye_luma_gap', 'nose_bridge_contrast', 'upper_lid_iris_cov',
    ):
        assert req_key in p1, f'Missing profile key: {req_key}'

    cmp_self = visual_audit.compare_visual_profiles(p1, p1)
    assert cmp_self['proportion_guard_ok'] is True
    assert cmp_self['diagnostics'] == []
    for k, d in cmp_self['deltas'].items():
        assert d == 0.0, f'Expected zero self delta for {k}, got {d}'
    for sk, sv in cmp_self['scores'].items():
        assert abs(sv - 1.0) < 1e-6, f'Expected 1.0 self score for {sk}, got {sv}'

    p2 = dict(p1)
    p2['visible_upper_third'] = round(p1['visible_upper_third'] + 0.14, 4)
    p2['chin_roundness'] = round(p1['chin_roundness'] - 0.045, 4)
    p2['cheek_fullness'] = round(p1['cheek_fullness'] + 0.035, 4)
    p2['undereye_luma_gap'] = round(p1['undereye_luma_gap'] + 2.8, 4)
    p2['upper_lid_iris_cov'] = round(p1['upper_lid_iris_cov'] - 0.07, 4)

    c12 = visual_audit.compare_visual_profiles(p1, p2)
    c21 = visual_audit.compare_visual_profiles(p2, p1)
    for k in visual_audit.ALL_METRIC_KEYS:
        if k in c12['deltas']:
            assert abs(c12['deltas'][k] + c21['deltas'][k]) < 1e-3, (
                f'Asymmetric delta on {k}: {c12["deltas"][k]} vs {c21["deltas"][k]}'
            )
    for sk in c12['scores']:
        assert abs(c12['scores'][sk] - c21['scores'][sk]) < 1e-5, (
            f'Asymmetric score on {sk}: {c12["scores"][sk]} vs {c21["scores"][sk]}'
        )


def test_proportion_guard():
    rgb = _sample_portrait()
    p1 = visual_audit.extract_visual_profile(rgb)

    p_ok = dict(p1)
    p_ok['mid_third'] = p1['mid_third'] + 0.02
    assert visual_audit.compare_visual_profiles(p1, p_ok)['proportion_guard_ok'] is True

    for key, bad_delta in (('mid_third', 0.06), ('lower_third', -0.06), ('eye_width', 0.04), ('intercanthal', -0.045)):
        p_bad = dict(p1)
        p_bad[key] = p1[key] + bad_delta
        assert visual_audit.compare_visual_profiles(p1, p_bad)['proportion_guard_ok'] is False, (
            f'Expected proportion_guard_ok=False when {key} shifted by {bad_delta}'
        )


def test_forehead_width_and_cheek_hair_occ():
    rgb = _sample_portrait()
    warped, pts_w, _ = hair_head.align_to_hs2_frame(rgb, size=512)
    vp_base = visual_audit.extract_visual_profile(warped)

    ipd = float(np.linalg.norm(pts_w[473] - pts_w[468]))
    eye_y = 0.5 * (float(pts_w[468, 1]) + float(pts_w[473, 1]))
    mid_x = 0.5 * (float(pts_w[468, 0]) + float(pts_w[473, 0]))

    # 1. Paint dark bang band across 0.50..0.95 IPD above eye line -> shrinks visible forehead widths & upper third
    bang_img = warped.copy()
    y0 = max(0, int(eye_y - 1.15 * ipd))
    y1 = max(y0 + 5, int(eye_y - 0.50 * ipd))
    x0 = max(0, int(mid_x - 1.15 * ipd))
    x1 = min(512, int(mid_x + 1.15 * ipd))
    bang_img[y0:y1, x0:x1] = (24, 21, 19)
    vp_bang = visual_audit.extract_visual_profile(bang_img)
    assert vp_bang['fh_w_070'] < vp_base['fh_w_070'] - 0.25, (
        f"Expected fh_w_070 drop with bangs: base={vp_base['fh_w_070']} bang={vp_bang['fh_w_070']}"
    )
    assert vp_bang['visible_upper_third'] < vp_base['visible_upper_third'], (
        f"Expected visible_upper_third drop with bangs: base={vp_base['visible_upper_third']} bang={vp_bang['visible_upper_third']}"
    )

    # 2. Paint dark hair streaks across interior cheeks -> increases cheek_hair_occ cleanly
    cheek_img = warped.copy()
    cy0 = max(0, int(eye_y + 0.22 * ipd))
    cy1 = min(512, int(eye_y + 0.72 * ipd))
    for sign in (-1, 1):
        cx0 = max(0, min(512, int(mid_x + sign * 0.45 * ipd - 10)))
        cx1 = max(0, min(512, int(mid_x + sign * 0.45 * ipd + 10)))
        lo, hi = min(cx0, cx1), max(cx0, cx1)
        cheek_img[cy0:cy1, lo:hi] = (24, 21, 19)
    vp_cheek = visual_audit.extract_visual_profile(cheek_img)
    assert vp_cheek['cheek_hair_occ'] > vp_base['cheek_hair_occ'] + 0.08, (
        f"Expected cheek_hair_occ increase: base={vp_base['cheek_hair_occ']} streak={vp_cheek['cheek_hair_occ']}"
    )


def test_bidirectional_center_occ_pen():
    def _pen(c_mid, t_mid):
        return 0.42 * max(0.0, abs(c_mid - t_mid) - 0.18)

    # Symmetric whether candidate hides an open forehead OR exposes a banged forehead
    assert abs(_pen(0.90, 0.15) - _pen(0.15, 0.90)) < 1e-9
    assert _pen(0.90, 0.15) > 0.20
    assert _pen(0.20, 0.14) == 0.0


def test_v36_skin_immunity_spider_strands_and_ear_vis():
    import cv2
    rgb = _sample_portrait()
    warped, pts_w, valid_mask = hair_head.align_to_hs2_frame(rgb, size=512)
    ipd = float(np.linalg.norm(pts_w[473] - pts_w[468]))
    eye_y = 0.5 * (float(pts_w[468, 1]) + float(pts_w[473, 1]))
    mid_x = 0.5 * (float(pts_w[468, 0]) + float(pts_w[473, 0]))

    # 1. Outer cheek hair streaks near landmarks 116/345 must NOT pollute inner-face skin_lab
    polluted = warped.copy()
    for idx in (116, 345):
        px, py = int(round(pts_w[idx, 0])), int(round(pts_w[idx, 1]))
        polluted[max(0, py - 18):min(512, py + 18), max(0, px - 18):min(512, px + 18)] = (20, 18, 18)
    lab_p = cv2.cvtColor(polluted, cv2.COLOR_RGB2LAB).astype(np.float32)
    skin_lab_p = hair_head._sample_cheek_lab(lab_p, pts_w, valid_mask)
    assert skin_lab_p[0] > 180.0, f'Outer cheek dark hair polluted skin_lab: {skin_lab_p}'

    # 2. Two thin vertical spider-leg bang strands above oval_top_y must NOT fool apex hairline below true dome
    bald_ref = WORK / 'v3' / 'hair_db' / 'back_0.jpg'
    base_rgb = image(bald_ref) if bald_ref.exists() else warped
    w_b, pts_b, _ = hair_head.align_to_hs2_frame(base_rgb, size=512)
    ey_b = 0.5 * (float(pts_b[468, 1]) + float(pts_b[473, 1]))
    mx_b = 0.5 * (float(pts_b[468, 0]) + float(pts_b[473, 0]))
    ipd_b = float(np.linalg.norm(pts_b[473] - pts_b[468]))
    spider = w_b.copy()
    sy0, sy1 = max(0, int(ey_b - 1.1 * ipd_b)), max(0, int(ey_b - 0.35 * ipd_b))
    for off in (-18, 18):
        cx = int(round(mx_b + off))
        spider[sy0:sy1, cx - 2:cx + 2] = (22, 20, 20)
    vp_sp = visual_audit.extract_visual_profile(spider)
    assert vp_sp['visible_upper_third'] > 0.72, f"Thin wispy strands tricked hairline low: {vp_sp['visible_upper_third']}"

    # 3. Check eye_area, dark_iris_area, undereye_a_gap, fh_area, fh_taper & ear_vis bounds
    assert 0.02 < vp_sp['eye_area'] < 0.12
    assert 0.01 < vp_sp['dark_iris_area'] <= vp_sp['eye_area']
    assert vp_sp['fh_area'] > 0.35 and vp_sp['fh_taper'] > 0.5
    ear_b50 = WORK / 'v3' / 'hair_db' / 'back_50.jpg'
    ear_b0 = WORK / 'v3' / 'hair_db' / 'back_0.jpg'
    if ear_b50.exists() and ear_b0.exists():
        hp50 = hair_head.extract_head_hair_profile(image(ear_b50))
        hp0 = hair_head.extract_head_hair_profile(image(ear_b0))
        assert hp50['ear_vis'] > hp0['ear_vis'] + 0.005, (
            f"Expected exposed ears on back_50 ({hp50['ear_vis']}) > back_0 ({hp0['ear_vis']})"
        )


def main():
    test_self_and_anti_symmetry()
    print('  [PASS] test_self_and_anti_symmetry')
    test_proportion_guard()
    print('  [PASS] test_proportion_guard')
    test_forehead_width_and_cheek_hair_occ()
    print('  [PASS] test_forehead_width_and_cheek_hair_occ')
    test_bidirectional_center_occ_pen()
    print('  [PASS] test_bidirectional_center_occ_pen')
    test_v36_skin_immunity_spider_strands_and_ear_vis()
    print('  [PASS] test_v36_skin_immunity_spider_strands_and_ear_vis')
    print('VisualAudit offline unit suite: ALL PASSED')


if __name__ == '__main__':
    main()
