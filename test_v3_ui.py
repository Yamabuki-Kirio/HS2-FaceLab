"""Automated V3 UI & Project State Verification (Toggles, Rollback, Zonal Sliders, Synced Zoom, Multi-Angle, BodyLab Handoff)."""
import os
import shutil
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from PyQt5.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'workspace'
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.project import Project, uid
from engine import v3_project
import facelab


def main():
    photo = WORK / 'user_target.png'
    template = WORK / 'head1_base.png'
    assert photo.exists() and template.exists(), 'Missing test photo or template'

    p = Project.create(photo, template)
    try:
        # 1. Verify V3 state toggles, zonal weights, checkpoints, and stage rollback
        st = p.v3_state()
        assert st['toggles']['bones_locked'] is True
        p.set_v3_toggles({'brows': False, 'eyes': True})
        p.set_v3_weights({'skin': 0.55, 'eye': 0.84, 'lip': 0.66, 'shadow_lift': 0.70})
        st2 = p.v3_state()
        assert st2['toggles']['brows'] is False and abs(st2['weights']['eye'] - 0.84) < 1e-6

        # Populate two synthetic V3 candidate rounds using existing V3 renders to test UI & rollback deterministically
        src_a = WORK / 'v3' / 'v3_card_pure_reload.png'
        src_b = WORK / 'v3' / 'v3_card_overlay_reload.png'
        if not src_a.exists():
            src_a = template
        if not src_b.exists():
            src_b = template

        def _fake_round(focus, img_path, stage_name):
            ids = []
            for k in range(9):
                cid = uid()
                shutil.copyfile(img_path, p.folder / f'{cid}.png')
                from engine.project import digest
                p.data['candidates'][cid] = dict(
                    id=cid, parents=[], values=np.zeros(59).tolist(), extras=np.zeros(11).tolist(),
                    hash=digest(p.folder / f'{cid}.png'), seed=1, template=p.data['template'],
                    label=f'{stage_name}_{k}', error=0.2 + 0.01 * k,
                    idSim=0.55 - 0.01 * k, arcSim=0.56, sfaceSim=0.54,
                    headscale=[1.0, 1.0, 1.0],
                )
                ids.append(cid)
            p.data['rounds'].append(dict(
                ids=ids, selected=[ids[0]], best=ids[0], first=ids[0],
                previous=p.data['cursor'], depth=len(p.data['rounds']) + 1, seed=1,
                locks=['脸型'], abmx=False, focus=focus, seconds=1.2, peakMiB=2900, explore=False,
            ))
            p.data['cursor'] = len(p.data['rounds']) - 1
            p.save()
            v3_project.record_checkpoint(p, stage_name, ids[0], p.data['cursor'])
            return ids[0]

        cid_e = _fake_round('眼神专调', src_a, 'eyes')
        cid_o = _fake_round('分区贴图', src_b, 'overlay')
        assert p.data['cursor'] == 1
        assert len(p.v3_state()['checkpoints']) == 2

        # Attach multi-angle mock for cid_o to verify angle switcher
        ang_dir = p.folder / f'angles_{cid_o}'
        ang_dir.mkdir(exist_ok=True)
        ang_map = {}
        for idx, (lbl, _, _) in enumerate(v3_project.ANGLES):
            dst = ang_dir / f'{idx}.png'
            shutil.copyfile(src_b if idx == 0 else src_a, dst)
            ang_map[lbl] = str(dst.relative_to(p.folder))
        st_ang = p.v3_state()
        st_ang['angles'][cid_o] = ang_map
        v3_project.save_v3_state(p.folder, st_ang)

        # 2. Verify Qt V3 Desktop UI widgets, synced zoom (全脸 / 眼部 / 鼻唇), multi-angle, sliders, rollback
        app = QApplication.instance() or QApplication(sys.argv)
        win = facelab.Window()
        win.attach(p)
        win.show()
        for _ in range(8):
            app.processEvents()

        assert win.v3AutoBtn.isEnabled()
        assert win.v3EyeBtn.isEnabled() and win.v3HairBtn.isEnabled()
        assert win.v3BrowBtn.isEnabled() and win.v3OverlayBtn.isEnabled()
        assert win.v3RollbackBtn.isEnabled()
        assert win.bodyMergeBtn.isEnabled()
        assert win.ovSliders['eye'].value() == 84
        assert win.v3Toggles['brows'].isChecked() is False

        # Test Synced Zoom modes: 眼部 <-> 鼻唇 <-> 全脸
        win.zoomRegion.setCurrentText('眼部')
        for _ in range(6):
            app.processEvents()
        assert win.zoom.isChecked() is True
        win.tiles[0].simulate_hover(0.50)
        for _ in range(4):
            app.processEvents()

        win.zoomRegion.setCurrentText('鼻唇')
        for _ in range(6):
            app.processEvents()
        assert win.zoom.isChecked() is True

        win.zoomRegion.setCurrentText('全脸')
        for _ in range(6):
            app.processEvents()
        assert win.zoom.isChecked() is False

        # Test Multi-Angle Preview Switcher
        win.angleBox.setCurrentText('+58° 大侧')
        for _ in range(6):
            app.processEvents()
        win.angleBox.setCurrentText('0° 正脸')
        for _ in range(6):
            app.processEvents()

        # Save V3 UI screenshot
        ui_shot = WORK / 'v3' / 'v3_ui_test.png'
        ui_shot.parent.mkdir(parents=True, exist_ok=True)
        win.grab().save(str(ui_shot))

        # Test Stage Rollback via UI button (round 1 'overlay' -> round 0 'eyes')
        win.v3_rollback()
        for _ in range(6):
            app.processEvents()
        assert win.p.data['cursor'] == 0, f'Expected cursor 0 after rollback, got {win.p.data["cursor"]}'
        assert len(win.p.v3_state()['checkpoints']) == 1

        # Verify BodyLab handoff hook validates selection cleanly
        called = {}
        win.run = lambda fn: called.setdefault('fn', fn)
        win.merge_body_dialog(body_photo=str(WORK / 'body_synth_front.png'), height_cm=165.0)
        assert 'fn' in called, 'BodyLab merge runner was not scheduled'

        win.close()
        for _ in range(4):
            app.processEvents()
        print('V3 UI & STATE INTEGRATION TEST PASSED!')
    finally:
        shutil.rmtree(p.folder, ignore_errors=True)


if __name__ == '__main__':
    main()
