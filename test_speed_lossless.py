"""Offline tests for lossless feature caching (mutation safety & exact parity) and <9 card UI safety."""
import shutil
import sys
from pathlib import Path
import numpy as np
from PyQt5.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'workspace'
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import eye_studio, hair_head, identity, visual_audit
from engine.project import Project, digest, uid
from engine.vision import image
import facelab


def _sample_portrait():
    for rel in ('v3/v3_card_overlay_reload.png', 'head1_base.png', 'base.png'):
        p = WORK / rel
        if p.exists():
            return image(p)
    raise AssertionError('No sample portrait found inside workspace/')


def test_lossless_caches_parity_and_mutation_safety():
    rgb = _sample_portrait()
    # 1. align_112, dual_embedding, _align_512, regional_scores
    b1 = identity.align_112(rgb)
    b1[0, 0, 0] = 255
    b2 = identity.align_112(rgb)
    assert not np.array_equal(b1, b2)

    e1 = identity.dual_embedding(rgb)
    arc0 = e1['arcface'].copy()
    e1['arcface'][:] = 0.0
    e2 = identity.dual_embedding(rgb)
    assert np.allclose(e2['arcface'], arc0, atol=1e-7)

    a1 = identity._align_512(rgb)
    a2 = identity._align_512(rgb)
    assert np.array_equal(a1, a2)
    a1[10, 10, 0] = (int(a1[10, 10, 0]) + 77) % 256
    assert np.array_equal(identity._align_512(rgb), a2)

    r1 = identity.regional_scores(rgb, rgb)
    r2 = identity.regional_scores(rgb, rgb)
    assert r1 == r2 and r1['eyes'] > 0.999

    # 2. visual_audit & aegyosal & hair_head caches
    vp1 = visual_audit.extract_visual_profile(rgb)
    vp1['ipd'] = -999.0
    vp2 = visual_audit.extract_visual_profile(rgb)
    assert vp2['ipd'] > 0 and vp2['mid_third'] == vp1['mid_third']

    ag1 = eye_studio.extract_aegyosal_profile(rgb)
    ag1['fold_depth'] = -99.0
    ag2 = eye_studio.extract_aegyosal_profile(rgb)
    assert ag2['fold_depth'] >= 0.0

    hp1 = hair_head.extract_head_hair_profile(rgb)
    s32 = hp1['silhouette_32'].copy()
    hp1['silhouette_32'][:] = 99
    hp2 = hair_head.extract_head_hair_profile(rgb)
    assert np.array_equal(hp2['silhouette_32'], s32)


def test_gui_short_round_handling():
    photo = WORK / 'user_target.png'
    template = WORK / 'head1_base.png'
    if not photo.exists():
        photo = template
    p = Project.create(photo, template)
    try:
        img_src = WORK / 'v3' / 'v3_card_overlay_reload.png'
        if not img_src.exists():
            img_src = template
        for n_slots in (1, 4):
            ids = []
            for k in range(n_slots):
                cid = uid()
                shutil.copyfile(img_src, p.folder / f'{cid}.png')
                p.data['candidates'][cid] = dict(
                    id=cid, parents=[], values=np.zeros(59).tolist(), extras=np.zeros(11).tolist(),
                    hash=digest(p.folder / f'{cid}.png'), seed=1, template=p.data['template'],
                    label=f'short_{n_slots}_{k}', error=0.2, idSim=0.55,
                )
                ids.append(cid)
            p.data['rounds'].append(dict(
                ids=ids, selected=[ids[0]], best=ids[0], first=ids[0],
                previous=p.data['cursor'], depth=len(p.data['rounds']) + 1, seed=1,
                locks=[], abmx=False, focus='短轮次测试', seconds=1.0, peakMiB=1000, explore=False,
            ))
            p.data['cursor'] = len(p.data['rounds']) - 1
            p.save()

        app = QApplication.instance() or QApplication(sys.argv)
        win = facelab.Window()
        win.attach(p)
        win.refresh()
        # Out-of-bounds slot toggle must be a safe no-op, valid slot must work
        win.toggle(8)
        assert win.tiles[0].isEnabled() and not win.tiles[8].isEnabled()
        assert win.tiles[3].isEnabled() and not win.tiles[4].isEnabled()
        win.jump(0)
        assert win.tiles[0].isEnabled() and not win.tiles[1].isEnabled()
        win.close()
    finally:
        shutil.rmtree(p.folder, ignore_errors=True)


if __name__ == '__main__':
    test_lossless_caches_parity_and_mutation_safety()
    print('PASS: test_lossless_caches_parity_and_mutation_safety')
    test_gui_short_round_handling()
    print('PASS: test_gui_short_round_handling')
    print('ALL LOSSLESS SPEEDUP TESTS PASSED!')
