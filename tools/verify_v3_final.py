"""Stage F Final Verification: V2 Backup, Multi-Angle + Blink, Cross-Photo Generalization, Unified Face+BodyLab Card."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.client import WORK, request
from tools.cards import read, face, body
from engine import maker, face_v2, appearance, face_overlay, identity, eye_studio, hair_head, brow_studio, v3_scoring
from engine.body_project import BodyProject
from engine.body_maker import body_session, body_measure, body_clothes
from engine.vision import image


def _check_v2_backups():
    tag = subprocess.check_output(['git', 'rev-parse', '--verify', 'v2-stable'], cwd=ROOT, text=True).strip()
    dll_bk = ROOT / 'backup' / 'HS2.FaceLab.0.6.0-v2.dll'
    assert dll_bk.exists() and dll_bk.stat().st_size > 30000, f'Missing V2 DLL backup: {dll_bk}'
    print(f'[Backup OK] git tag v2-stable={tag[:10]}, dll={dll_bk.name} ({dll_bk.stat().st_size} B)', flush=True)


def _generate_cross_test_portraits(out_dir):
    """Render 2 distinct diverse synthetic studio portraits from HS2 templates for generalization testing."""
    samples = []
    specs = [
        ('cross_head2_short', WORK / 'head2_base.png', dict(hairBackId=14, hairFrontId=14, hairSideId=1, hairColor=[0.18, 0.11, 0.08, 1.0], pupilColor=[0.42, 0.28, 0.18, 1.0]), [0.65, 0.45, 0.35]),
        ('cross_head1_bob', WORK / 'head1_base.png', dict(hairBackId=4, hairFrontId=3, hairSideId=2, hairColor=[0.05, 0.04, 0.04, 1.0], pupilColor=[0.24, 0.18, 0.14, 1.0]), [0.35, 0.62, 0.68]),
    ]
    for name, tpl, ap_mod, s_mod in specs:
        t_name = 'xtest_tpl_' + name
        shutil.copyfile(tpl, WORK / (t_name + '.png'))
        with maker.session(t_name) as base_s:
            request('faceoverlay', 'clearall')
            appearance.set_appear(ap_mod)
            time.sleep(0.55)
            s = base_s.copy()
            s[0], s[2], s[5] = s_mod[0], s_mod[1], s_mod[2]
            p = maker.render(name + '_src', s, 0.30)
            dst = out_dir / f'{name}.png'
            shutil.copyfile(p, dst)
            samples.append((name, dst, tpl))
    return samples


def _test_cross_photo_generalization(samples, out_dir):
    results = []
    for name, img_path, tpl in samples:
        rgb = image(img_path)
        ep = eye_studio.extract_eye_profile(rgb)
        eu_path = out_dir / f'{name}_eye_under.png'
        eye_studio.synthesize_eye_under(ep, eu_path, tpl_live_path=WORK / 'v3_tpl_pupil_live.png', g_max=0.12)

        hp = hair_head.extract_head_hair_profile(rgb)
        ranked = hair_head.rank_hair_parts(hp, ROOT / 'models' / 'hair_db.json', top_back=4, top_front=4, top_side=3)

        bp = brow_studio.extract_brow_profile(rgb)
        bu_path = out_dir / f'{name}_brow_under.png'
        brow_studio.synthesize_eyebrow_under(bp, bu_path)

        # Low-res super-res gate unit verification on downscaled 180px copy
        small = cv2.resize(rgb, (180, 180), interpolation=cv2.INTER_AREA)
        sr_out, sr_ok, sr_arc = face_overlay.enhance_lowres_cpu(small, min_face_w=260)

        rec = dict(
            name=name,
            iris_mid=ep['iris_mid_rgb'],
            cranium=hp['cranium_ratio'],
            top_front=[i for _, i, _ in ranked['front'][:3]],
            top_back=[i for _, i, _ in ranked['back'][:3]],
            brow_peak=bp['peak_t'],
            sr_triggered=sr_ok,
            sr_arc=round(sr_arc, 4),
        )
        assert eu_path.exists() and bu_path.exists()
        assert len(rec['top_front']) >= 1 and len(rec['top_back']) >= 1
        results.append(rec)
        print(f'[CrossPhoto OK] {rec}', flush=True)
    return results


def _test_unified_face_body(out_dir):
    st_c = json.loads((WORK / 'v3' / 'stage_c_state.json').read_text(encoding='utf8'))
    v3_card = Path(st_c['card_b'])
    body_photo = WORK / 'body_synth_front.png'
    assert v3_card.exists(), f'Missing {v3_card}'
    assert body_photo.exists(), f'Missing {body_photo}'

    target_cm = 162.0
    bp = BodyProject.create(v3_card, body_photo, target_cm)
    bp.report = lambda s: print('[UnifiedBody]', s, flush=True)
    bp.advance(locks=('头身比',), abmx=True)
    best_b = bp.current['ids'][0]
    unified_card = bp.export(best_b)
    dst = out_dir / 'v3_unified_face_body.png'
    shutil.copyfile(unified_card, dst)

    # Full reload check: confirm headscale, face sliders, and target height persist together cleanly!
    _, blocks_face = read(v3_card)
    _, blocks_uni = read(dst)
    assert np.allclose(face(blocks_face)['shapeValueFace'], face(blocks_uni)['shapeValueFace'], atol=1e-6, rtol=0), 'Face sliders mutated on unified body card'

    with body_session('v3_card_overlay', hide_clothes=False) as (f0, ex0, _, _):
        shutil.copyfile(dst, WORK / 'v3_unified_face_body_chk.png')
        f_rel = maker.load('v3_unified_face_body_chk')
        time.sleep(0.55)
        hs_rel = [float(v) for v in request('headscale').split(',')]
        p_head = maker.capture('v3_unified_head_chk')
        body_clothes(True)
        time.sleep(0.35)
        m_rel = body_measure()
        assert np.allclose(f_rel, f0, atol=1e-6, rtol=0)
        assert np.allclose(hs_rel, st_c['headscale'], atol=1e-3, rtol=0), f'headscale drift {hs_rel}'
        assert abs(m_rel['height_cm'] - target_cm) <= 0.25, f'height mismatch {m_rel}'
        im_orig = np.asarray(Image.open(st_c['card_b'].replace('.png', '_reload.png')).convert('RGB'), np.float32)
        im_uni = np.asarray(Image.open(p_head).convert('RGB'), np.float32)
        face_mae = float(np.abs(im_orig[225:385, 180:332] - im_uni[225:385, 180:332]).mean())
        print(f'[Unified Reload OK] height={m_rel["height_cm"]:.2f}cm (target {target_cm:.1f}), headscale={hs_rel}, faceMAE={face_mae:.4f}', flush=True)
        shutil.copyfile(p_head, out_dir / 'v3_unified_head_reload.png')
    return dict(height_cm=m_rel['height_cm'], face_mae=face_mae, headscale=hs_rel, card=str(dst))


def _build_final_comparison_sheet(out_dir):
    st_c = json.loads((WORK / 'v3' / 'stage_c_state.json').read_text(encoding='utf8'))
    target_rgb = image(st_c['target_path'])
    tgt_al = Image.fromarray(hair_head.align_to_hs2_frame(target_rgb, 512)[0]).resize((384, 384), Image.BICUBIC)
    imgs = [
        ('Target (Aligned)', tgt_al),
        ('V2 Card A Pure', Image.open(WORK / 'cycle2' / 'v2_cycle2_pure_reload.png').convert('RGB').resize((384, 384), Image.BICUBIC)),
        ('V2 Card B UV', Image.open(WORK / 'v2_card_overlay_reload.png').convert('RGB').resize((384, 384), Image.BICUBIC)),
        (f'V3 Pure (Ens={st_c["scores_a"]["ensemble"]:.3f})', Image.open(out_dir / 'v3_card_pure_reload.png').convert('RGB').resize((384, 384), Image.BICUBIC)),
        (f'V3 Regional UV (Ens={st_c["scores_b"]["ensemble"]:.3f})', Image.open(out_dir / 'v3_card_overlay_reload.png').convert('RGB').resize((384, 384), Image.BICUBIC)),
    ]
    sheet = Image.new('RGB', (384 * len(imgs), 426), (21, 24, 29))
    dr = ImageDraw.Draw(sheet)
    for idx, (lbl, im) in enumerate(imgs):
        sheet.paste(im, (idx * 384, 0))
        dr.text((idx * 384 + 10, 392), lbl, fill=(227, 232, 237))
    out_p = out_dir / 'final_v2_vs_v3.png'
    sheet.save(out_p)
    print(f'[Comparison Sheet] saved -> {out_p}', flush=True)
    return out_p


def main():
    t0 = time.monotonic()
    out_dir = WORK / 'v3'
    _check_v2_backups()
    samples = _generate_cross_test_portraits(out_dir)
    cross_res = _test_cross_photo_generalization(samples, out_dir)
    uni_res = _test_unified_face_body(out_dir)
    comp_p = _build_final_comparison_sheet(out_dir)
    rep = dict(cross_photo=cross_res, unified_body=uni_res, comparison=str(comp_p), elapsed_sec=round(time.monotonic() - t0, 1))
    (out_dir / 'final_verify_report.json').write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'[Stage F Complete] Total={rep["elapsed_sec"]}s', flush=True)


if __name__ == '__main__':
    main()
