"""Offline unit tests for V4.0 2K UV mapping, lip chroma decoupling, 9-knot brows, EyeOver iris, and 7-region texture scoring."""
import struct
import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import brow_studio, eye_studio, face_overlay, identity, v3_scoring
from engine.project import WORK
from engine.vision import detectors, image


def _sample_portrait():
    for rel in ('v3/v3_card_overlay_reload.png', 'head1_base.png', 'base.png'):
        p = WORK / rel
        if p.exists():
            return image(p)
    raise AssertionError('No sample portrait found inside workspace/')


def _write_synthetic_fuv(path):
    """Create minimal valid FUV1 triangle covering screen [128..384] -> UV [0.25..0.75]."""
    verts = [
        (0.25, 0.75, 128.0, 128.0, 1.0),
        (0.75, 0.75, 384.0, 128.0, 1.0),
        (0.25, 0.25, 128.0, 384.0, 1.0),
        (0.75, 0.25, 384.0, 384.0, 1.0),
    ]
    tris = [(0, 1, 2), (1, 3, 2)]
    buf = bytearray(b'FUV1')
    buf.extend(struct.pack('<ii', len(verts), len(tris)))
    for v in verts:
        buf.extend(struct.pack('<5f', *v))
    for t in tris:
        buf.extend(struct.pack('<3i', *t))
    Path(path).write_bytes(bytes(buf))


def test_uv_remap_scaling_and_2k_bake():
    with tempfile.TemporaryDirectory() as td:
        fuv_p = Path(td) / 'tri.fuv'
        _write_synthetic_fuv(fuv_p)
        lut_1k = face_overlay.build_uv_remap(fuv_p, h=512, w=512, tex_size=1024)
        lut_2k = face_overlay.build_uv_remap(fuv_p, h=1024, w=1024, tex_size=2048)

        assert lut_1k['tex_size'] == 1024 and lut_1k['work_h'] == 512 and lut_1k['work_w'] == 512
        assert lut_2k['tex_size'] == 2048 and lut_2k['work_h'] == 1024 and lut_2k['work_w'] == 1024
        # Center UV coordinate should map back to screen center in both scales: (256,256) vs (512,512)
        assert lut_1k['valid'][512, 512] and lut_2k['valid'][1024, 1024]
        assert abs(float(lut_1k['map_x'][512, 512]) - 256.0) <= 1.5
        assert abs(float(lut_2k['map_x'][1024, 1024]) - 512.0) <= 2.5

        img_1k = np.full((1024, 1024, 3), 180, dtype=np.uint8)
        alp_1k = np.ones((1024, 1024), dtype=np.float32)
        uv_2k = face_overlay.rasterize_with_lut(img_1k, alp_1k, lut_2k)
        assert uv_2k.shape == (2048, 2048, 4)
        assert int(uv_2k[1024, 1024, 3]) > 240


def test_lip_chroma_decoupling():
    h, w = 128, 128
    cheek_m = np.zeros((h, w), dtype=np.uint8)
    cheek_m[20:50, 20:50] = 1
    lip_m = np.zeros((h, w), dtype=np.float32)
    lip_m[70:100, 40:90] = 1.0

    # Target has rosy/berry lips (high a*=165) vs cheek (a*=136)
    t_lab = np.zeros((h, w, 3), dtype=np.float32)
    t_lab[..., 0] = 185.0
    t_lab[..., 1] = 136.0
    t_lab[..., 2] = 142.0
    t_lab[70:100, 40:90, 0] = 152.0
    t_lab[70:100, 40:90, 1] = 166.0
    t_lab[70:100, 40:90, 2] = 148.0

    h_lab = np.zeros((h, w, 3), dtype=np.float32)
    h_lab[..., 0] = 190.0
    h_lab[..., 1] = 135.0
    h_lab[..., 2] = 140.0

    out_lab = face_overlay.compute_lip_target_lab(t_lab, h_lab, cheek_m, lip_m)
    lip_a = float(out_lab[85, 65, 1])
    cheek_a = float(h_lab[30, 30, 1])
    # Relative lip redness (+30 over cheek) should stay well preserved (> +22) rather than squashed by cheek gain
    assert lip_a - cheek_a > 22.0, f'Expected preserved lip delta-a, got {lip_a - cheek_a:.2f}'


def test_brow_9knot_profile_and_hd_synthesis():
    rgb = _sample_portrait()
    prof = brow_studio.extract_brow_profile(rgb)
    for k in ('dy_curve', 'thick_curve', 'thick_up_curve', 'thick_lo_curve', 'density_curve', 'color_lab_curve'):
        assert k in prof, f'Missing brow profile key {k}'
        assert len(prof[k]) == 9, f'Expected 9 knots for {k}, got {len(prof[k])}'

    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / 'brow_1k.png'
        brow_studio.synthesize_eyebrow_under(prof, out_p, tex_size=1024)
        arr = np.array(Image.open(out_p).convert('RGBA'))
        assert arr.shape == (1024, 1024, 4)
        # Channel-packed EyebrowUnder must reach rich density inside arch (B >= 175) & zero bg bleed
        assert int(arr[10, 10, 2]) == 0
        assert int(arr[..., 2].max()) >= 175, f'Expected rich brow density max B >= 175, got {arr[..., 2].max()}'


def test_eye_profile_and_eyeover_isolation():
    rgb = _sample_portrait()
    prof = eye_studio.extract_eye_profile(rgb)
    for k in ('iris_outer_rgb', 'iris_mid_rgb', 'iris_inner_rgb', 'iris_warmth', 'limbal_darkness', 'sclera_rgb'):
        assert k in prof, f'Missing eye profile key {k}'

    with tempfile.TemporaryDirectory() as td:
        u_p = Path(td) / 'u.png'
        o_p = Path(td) / 'o.png'
        eye_studio.synthesize_eye_textures(prof, u_p, o_p, size=512, over_alpha=210, bake_catchlight=False)
        over = np.array(Image.open(o_p).convert('RGBA'))
        assert over.shape == (512, 512, 4)
        # Corners and outside iris ring must be completely transparent (zero sclera bleed!)
        assert int(over[10, 10, 3]) == 0
        assert int(over[256, 30, 3]) == 0
        assert int(over[256, 480, 3]) == 0
        # Inside iris annulus (r ~ 80px from center ~255) must have strong alpha & non-flat RGB texture
        ann = over[180:330, 180:330]
        assert int(ann[..., 3].max()) >= 195
        assert float(ann[..., :3].std()) > 5.0


def test_7region_texture_scoring_sensitivity():
    rgb = _sample_portrait()
    sc_self = v3_scoring.texture_region_scores(rgb, rgb)
    assert len(sc_self) == 7
    assert sc_self['overall_texture_score'] >= 0.92, f'Expected >=0.92 self texture score, got {sc_self}'

    # Synthesize degraded candidate: flatten lip saturation + darken iris + blur brows + sharpen nose shadow
    al = identity._align_512(rgb).copy()
    det = detectors()[1]
    res = det.process(al).multi_face_landmarks[0]
    pts = np.array([(lm.x * 512.0, lm.y * 512.0) for lm in res.landmark], dtype=np.float32)

    deg = al.copy()
    # Wash out lip color
    lip_m = np.zeros((512, 512), dtype=np.uint8)
    cv2.fillPoly(lip_m, [np.round(pts[[61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]]).astype(np.int32)], 1)
    deg[lip_m > 0] = np.array([210, 192, 184], dtype=np.uint8)
    # Crush irises to black
    for ci, e1, e2 in ((468, 469, 471), (473, 474, 476)):
        cx, cy = int(round(pts[ci, 0])), int(round(pts[ci, 1]))
        r = int(round(0.45 * np.linalg.norm(pts[e1] - pts[e2])))
        cv2.circle(deg, (cx, cy), r, (5, 5, 5), -1)
    # Blur eyebrows
    for b_idx in ([70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]):
        x0, y0 = np.maximum(0, np.min(pts[b_idx], axis=0).astype(int) - 4)
        x1, y1 = np.minimum(512, np.max(pts[b_idx], axis=0).astype(int) + 4)
        deg[y0:y1, x0:x1] = cv2.GaussianBlur(deg[y0:y1, x0:x1], (21, 21), 8.0)

    sc_deg = v3_scoring.texture_region_scores(rgb, deg)
    assert sc_deg['lip_fidelity_score'] < sc_self['lip_fidelity_score'] - 0.15, (sc_self, sc_deg)
    assert sc_deg['iris_color_match'] < sc_self['iris_color_match'] - 0.10, (sc_self, sc_deg)
    assert sc_deg['brow_detail_score'] < sc_self['brow_detail_score'] - 0.10, (sc_self, sc_deg)
    assert sc_deg['overall_texture_score'] < sc_self['overall_texture_score'] - 0.12, (sc_self, sc_deg)


if __name__ == '__main__':
    tests = [
        test_uv_remap_scaling_and_2k_bake,
        test_lip_chroma_decoupling,
        test_brow_9knot_profile_and_hd_synthesis,
        test_eye_profile_and_eyeover_isolation,
        test_7region_texture_scoring_sensitivity,
    ]
    for fn in tests:
        fn()
        print('PASS:', fn.__name__)
    print(f'ALL {len(tests)}/{len(tests)} V4.0 MATERIAL UNIT TESTS PASSED!')
