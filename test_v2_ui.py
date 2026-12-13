import sys
import shutil
from pathlib import Path
from PyQt5.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'workspace'
sys.path.insert(0, str(ROOT))

from engine.project import Project
import facelab


def main():
    photo = WORK / 'user_target.png'
    template = WORK / 'head1_base.png'
    assert photo.exists(), f'missing {photo}'
    assert template.exists(), f'missing {template}'

    p = Project.create(photo, template)
    print(f'[Test] Created project: {p.folder}')
    try:
        # Round 1: Stage 1 + Stage 1.5
        p.advance()
        r1 = p.current
        assert r1 and r1['depth'] == 1 and len(r1['ids']) == 9, f'unexpected r1: {r1}'
        print(f'[Test] Round 1 OK: focus={r1.get("focus")} ids={len(r1["ids"])} sec={r1.get("seconds")} best={r1.get("best")[:8]}')
        p.select([r1['ids'][0]])

        # Round 2: Stage 1.5 makeup 9-grid
        p.advance_makeup()
        r2 = p.current
        assert r2 and r2['focus'] == '妆容优选' and len(r2['ids']) == 9, f'unexpected r2: {r2}'
        print(f'[Test] Round 2 OK: focus={r2.get("focus")} ids={len(r2["ids"])} sec={r2.get("seconds")}')
        p.select([r2['ids'][0]])

        # Round 3: Stage 2 overlay 9-grid
        p.advance_overlay()
        r3 = p.current
        assert r3 and r3['focus'] == '贴图融合' and len(r3['ids']) == 9, f'unexpected r3: {r3}'
        cid = r3['ids'][6]  # 全脸精融 70%
        c_item = p.item(cid)
        assert c_item.get('idSim') is not None, 'idSim missing on candidate'
        print(f'[Test] Round 3 OK: focus={r3.get("focus")} ids={len(r3["ids"])} sec={r3.get("seconds")} pick={c_item.get("label")} idSim={c_item.get("idSim")}')
        p.select([cid])

        # Export selected candidate
        card_path = p.export(cid)
        assert card_path.exists(), f'export missing: {card_path}'
        exp = p.data['exports'][-1]
        print(f'[Test] Export OK: file={exp["file"]} mae={exp["mae"]:.4f} round={exp["round"]}')

        # GUI verification (Window + Hover Half-Split + Review)
        app = QApplication.instance() or QApplication(sys.argv)
        win = facelab.Window()
        win.attach(p)
        win.show()
        for _ in range(10):
            app.processEvents()
        ui_shot = WORK / 'v2_ui_test.png'
        win.grab().save(str(ui_shot))
        assert win.makeupBtn.isEnabled() and win.deepBtn.isEnabled() and win.overlayBtn.isEnabled(), 'Stage 1.5/Deep/2 buttons disabled'
        assert win.hoverSplit.isChecked(), 'hoverSplit should default checked'

        # Verify interactive hover 50/50 split & curtain wipe on tiles
        win.tiles[5].simulate_hover(0.50)
        win.tiles[6].simulate_hover(0.38)
        for _ in range(10):
            app.processEvents()
        hover_shot = WORK / 'v2_ui_hover_test.png'
        win.grab().save(str(hover_shot))

        rev = facelab.Review(win, p)
        rev.show()
        for _ in range(10):
            app.processEvents()
        rev_shot = WORK / 'v2_review_test.png'
        rev.grab().save(str(rev_shot))

        # Trigger hover split on Review's Final Reload SplitLabel
        from engine.split_view import SplitLabel
        splits = rev.findChildren(SplitLabel)
        assert len(splits) >= 2, f'Expected SplitLabels in Review, got {len(splits)}'
        splits[1].simulate_hover(0.50)
        for _ in range(10):
            app.processEvents()
        rev_hover_shot = WORK / 'v2_review_hover_test.png'
        rev.grab().save(str(rev_hover_shot))

        rev.close()
        win.close()
        for _ in range(5):
            app.processEvents()
        print(f'[Test] UI shots saved: {ui_shot.name}, {hover_shot.name}, {rev_shot.name}, {rev_hover_shot.name}')
        print('V2 UI INTEGRATION TEST PASSED!')
    finally:
        # Remove temporary test project so user's project list stays clean
        if p.folder.exists() and p.folder.parent.name == 'projects':
            shutil.rmtree(p.folder, ignore_errors=True)
            print(f'[Test] Cleaned temp project dir: {p.folder.name}')


if __name__ == '__main__':
    main()
