"""Offline unit tests for BodyLab dual skeletal/clothed proportions & realistic preset library."""
import shutil
import struct
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import body_presets, body_vision
from engine.project import WORK
from engine.vision import image
from tools.cards import read, body


def _sample_body_photo():
    for rel in (
        Path(r'Z:\01-illustarotor\HoneySelect 2\UserData\chara\female\04\生成全身照.png'),
        WORK / 'body_synth_front.png',
    ):
        if Path(rel).exists():
            return image(rel)
    raise AssertionError('No sample full-body photo available')


def test_dual_proportions_split():
    rgb = _sample_body_photo()
    feat, w, meta, _ = body_vision.analyze_front(rgb)
    assert len(feat) == 18 and len(w) == 18
    assert 'skeletal_proportions' in meta and 'clothed_proportions' in meta
    sp = meta['skeletal_proportions']
    cp = meta['clothed_proportions']
    for k in ('true_head_height_ratio', 'face_to_sh_bone', 'sh_bone_ratio', 'hip_bone_ratio',
              'sh_to_hip_bone', 'neck_to_head_ratio', 'upper_lower_ratio', 'thigh_to_calf_ratio',
              'arm_to_height_ratio', 'up_to_forearm_ratio'):
        assert k in sp and np.isfinite(float(sp[k])), (k, sp)
    for k in ('visual_head_to_shoulder', 'visual_head_to_sh_bone', 'face_to_shoulder',
              'shoulder_slope_deg', 'sh_overhang', 'clothed_loose'):
        assert k in cp, (k, cp)
    assert sp['sh_bone_ratio'] > 0.10 and sp['hip_bone_ratio'] > 0.05, sp


def test_select_body_preset_and_locks():
    rgb = _sample_body_photo()
    feat, _, meta, _ = body_vision.analyze_front(rgb)
    b0 = np.full(33, 0.50, dtype=np.float32)
    b0[0] = 0.44
    b0[7], b0[8], b0[32] = 0.21, 0.29, 0.37
    b0[9] = 0.777  # distinctive locked HeadSize value
    a0 = np.ones(5, dtype=np.float32)

    b_out, a_out, name, pmeta = body_presets.select_body_preset(
        feat, meta, 160.0, b0, a0, locks=('头身比',),
    )
    assert b_out.shape == (33,) and a_out.shape == (5,)
    assert np.isclose(b_out[9], 0.777, atol=1e-6), f'HeadSize lock violated: {b_out[9]}'
    assert np.isclose(b_out[0], b0[0], atol=1e-6)
    assert np.allclose(b_out[[7, 8, 32]], b0[[7, 8, 32]], atol=1e-6)
    assert 0.12 <= float(b_out[1:32].min()) and float(b_out[1:32].max()) <= 0.88
    assert name and 'preset' in pmeta

    # Taller target should select a different preset than short target when archetypes exist
    _, _, tall_name, _ = body_presets.select_body_preset(
        feat, meta, 174.0, b0, a0, locks=('头身比',),
    )
    _, _, short_name, _ = body_presets.select_body_preset(
        feat, meta, 155.0, b0, a0, locks=('头身比',),
    )
    assert tall_name != short_name, (tall_name, short_name)


def test_scan_local_presets_safety():
    tmp_dir = WORK / '_tmp_preset_scan'
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)
    try:
        # Empty dir
        recs, skipped = body_presets.scan_local_presets(preset_dir=tmp_dir, measure_live=False)
        assert recs == [] and skipped == []

        base_card = WORK / 'base.png'
        if base_card.exists():
            ok_card = tmp_dir / 'ok_real.png'
            bad_card = tmp_dir / 'extreme_mod.png'
            shutil.copyfile(base_card, ok_card)
            raw = bytearray(base_card.read_bytes())
            _, blocks = read(base_card)
            old_f = b'\xca' + struct.pack('>f', float(body(blocks)['shapeValueBody'][1]))
            new_f = b'\xca' + struct.pack('>f', 1.85)
            pos = raw.find(old_f)
            assert pos >= 0
            raw[pos:pos + 5] = new_f
            bad_card.write_bytes(bytes(raw))

            recs, skipped = body_presets.scan_local_presets(preset_dir=tmp_dir, measure_live=False)
            assert len(recs) == 1 and recs[0]['name'] == 'local_ok_real', recs
            assert len(skipped) == 1 and skipped[0][0] == 'extreme_mod.png', skipped
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    test_dual_proportions_split()
    print('  [PASS] test_dual_proportions_split')
    test_select_body_preset_and_locks()
    print('  [PASS] test_select_body_preset_and_locks')
    test_scan_local_presets_safety()
    print('  [PASS] test_scan_local_presets_safety')
    print('ALL BODY PRESET TESTS PASSED!')


if __name__ == '__main__':
    main()
