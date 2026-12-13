"""Cycle 2: Deep Pure-3D Asset + 42-Slider + 8-ABMX + Brow-Pose Dual-Identity Optimization & Visual Audit."""
import json
import shutil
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
from tools.cards import read, face
from engine import maker, face_v2, appearance, face_overlay, identity
from engine.vision import image, detectors
from engine.face_metrics import dense_features, dense_loss


def _wait_maker():
    entered = False
    for _ in range(90):
        beat = WORK / 'heartbeat.txt'
        probe = WORK / 'probe.txt'
        if beat.exists() and time.time() - beat.stat().st_mtime < 6 and beat.read_text().strip() == '0.6.0':
            st = probe.read_text().splitlines() if probe.exists() else []
            if any(l.startswith('Maker ready') for l in st):
                time.sleep(0.5)
                return
            if 'title ready' in st and not entered:
                request('maker')
                entered = True
        time.sleep(1.0)
    raise RuntimeError('Timeout waiting for HS2 0.6.0 Maker ready')


def _align_ipd(img, sz=512):
    lm = detectors()[1].process(img).multi_face_landmarks[0].landmark
    pts = np.array([(q.x * img.shape[1], q.y * img.shape[0]) for q in lm], dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(
        np.array([pts[468], pts[473]], np.float32),
        np.array([[196.0, 230.0], [316.0, 230.0]], np.float32),
    )
    return cv2.warpAffine(img, M, (sz, sz), flags=cv2.INTER_LINEAR, borderValue=(36, 38, 42))


def _score_str(target_rgb, cand_rgb):
    ds = identity.detailed_similarity(target_rgb, cand_rgb) or dict(sface=0.0, arcface=0.0, ensemble=0.0)
    reg = identity.regional_scores(target_rgb, cand_rgb) or dict(eyes=0.0, nose=0.0, mouth=0.0)
    return ds, reg


def _save_and_verify(name, tpl_name, sliders, z_arr, abmx, ap_dict, out_dir):
    (WORK / (name + '.png')).unlink(missing_ok=True)
    ap_eff = dict(ap_dict)
    ap_eff['eyebrowLayout'] = [float(v) for v in z_arr[:4]]
    ap_eff['eyebrowTilt'] = float(z_arr[4])
    appearance.set_appear(ap_eff)
    time.sleep(0.55)
    face_v2.apply_face_abmx(abmx)
    face_overlay.set_overlay(None, mode='under')
    face_overlay.set_overlay(None, mode='over')
    shot = maker.render(name + '_pre', sliders, 0.40)
    request('save', name, shot.stem)
    card = WORK / (name + '.png')

    # Full reload verification
    maker.load(tpl_name)
    s_rel = maker.load(name)
    ab_rel = face_v2.read_face_abmx()
    ex_rel = maker.extras()
    assert np.allclose(s_rel, sliders, atol=1e-6, rtol=0), 'Reload slider mismatch'
    assert np.allclose(ex_rel[:5], z_arr[:5], atol=1e-5, rtol=0), 'Reload eyebrow layout mismatch'
    for k in abmx:
        assert np.allclose(ab_rel[k], abmx[k], atol=1e-5, rtol=0), f'Reload ABMX mismatch: {k}'
    rel_shot = maker.capture(name + '_reload')
    im_pre = np.asarray(Image.open(shot).convert('RGB'), np.float32)
    im_rel = np.asarray(Image.open(rel_shot).convert('RGB'), np.float32)
    face_mae = float(np.abs(im_pre[225:385, 180:332] - im_rel[225:385, 180:332]).mean())
    assert face_mae < 2.0, f'Reload face-ROI MAE too large: {face_mae:.3f}'
    out_card = out_dir / (name + '.png')
    shutil.copyfile(card, out_card)
    shutil.copyfile(rel_shot, out_dir / (name + '_reload.png'))
    return out_card, out_dir / (name + '_reload.png'), face_mae


def main():
    t0 = time.monotonic()
    _wait_maker()
    out_dir = WORK / 'cycle2'
    out_dir.mkdir(parents=True, exist_ok=True)
    photo_path = WORK / 'user_target.png'
    tpl_path = WORK / 'head1_base.png'
    target_rgb = image(photo_path)
    tpl_name = 'v2tpl_' + tpl_path.stem[:20]
    shutil.copyfile(tpl_path, WORK / (tpl_name + '.png'))
    head_id = int(face(read(tpl_path)[1])['headId'])
    prof = face_v2.load_head_profile(head_id, tpl_path)
    print(f'[Cycle 2] Target={photo_path.name}, Template={tpl_path.name} (headId={head_id})', flush=True)

    hair_keys = {'hairBackId', 'hairFrontId', 'hairSideId', 'hairColor'}

    with maker.session(tpl_name) as base_sliders:
        z_init = maker.extras()
        # Clear hair for completely unobstructed fitting, asset search, and deep optimization
        appearance.set_appear({'hairFrontId': 0, 'hairSideId': 0})
        time.sleep(0.55)

        # Stage 1: 40-dim + 205-dim closed-loop bone fit
        def s1_render(step, s, ab):
            face_v2.apply_face_abmx(ab)
            return maker.render(f'c2_s1_{step}', s, 0.25)

        best_s, best_ab, s1_info = face_v2.fit_bone_structure(
            target_rgb, base_sliders, prof, s1_render, bone_strength=0.85, iterations=5
        )
        face_v2.apply_face_abmx(best_ab)
        s0_vec = np.array(s1_info['s0'], dtype=np.float32)
        shutil.copyfile(maker.render('c2_stage1_bone', best_s, 0.30), out_dir / 'stage1_bone.png')
        print('[Stage 1] Done:', [(h['step'], round(h['total'], 4)) for h in s1_info['history']], flush=True)

        # Stage 1.5a: Color calibration + brow layout on Cycle 1 winning base assets
        ap_cal, _ = appearance.calibrate_appearance(
            target_rgb, lambda: maker.render('c2_col', best_s, 0.25)
        )
        z_best, brow_err = face_v2.fit_eyebrow_layout(
            target_rgb,
            lambda z: (
                appearance.set_appear({'eyebrowLayout': [float(v) for v in z[:4]], 'eyebrowTilt': float(z[4])}),
                face_v2.apply_face_abmx(best_ab),
                maker.render('c2_brow', best_s, 0.20),
            )[2],
            z_init,
            steps=2,
        )
        ap_cal['eyebrowLayout'] = [float(v) for v in z_best[:4]]
        ap_cal['eyebrowTilt'] = float(z_best[4])
        ap_cal = appearance.set_appear({k: v for k, v in ap_cal.items() if k not in hair_keys})
        face_v2.apply_face_abmx(best_ab)
        pre_shot = maker.render('c2_before_opt', best_s, 0.30)
        shutil.copyfile(pre_shot, out_dir / 'before_opt.png')
        pre_ds, pre_reg = _score_str(target_rgb, image(pre_shot))
        print(f'[Pre-DeepOpt] brow_err={brow_err:.4f} sface={pre_ds["sface"]:.4f} arc={pre_ds["arcface"]:.4f} '
              f'ens={pre_ds["ensemble"]:.4f} reg=[e:{pre_reg["eyes"]:.3f} n:{pre_reg["nose"]:.3f} m:{pre_reg["mouth"]:.3f}]', flush=True)

        # Stage 1.5b: Asset coordinate search (verified vanilla assets only)
        def ap_render(idx, ap_upd):
            appearance.set_appear(ap_upd)
            return maker.render(f'c2_ap_{idx}', best_s, 0.18)

        ap_best, ap_info = appearance.optimize_appearance_assets(target_rgb, ap_cal, ap_render, fast=False)
        # Preserve original template's no-front-hair state in ap_best for unobstructed steps
        ap_best = appearance.set_appear({k: v for k, v in ap_best.items() if k not in hair_keys})
        print(f'[Assets Opt] evals={ap_info.get("evals", 0)} ens: {ap_info.get("before_sim", 0):.4f} -> {ap_info.get("after_sim", 0):.4f} '
              f'(arc={ap_info.get("after_arcface", 0):.4f}) changes={ap_info.get("changes", [])}', flush=True)

        # Stage 1.8: Deep 42-slider + 8-ABMX + 5-brow Dual-Identity Optimization (130 evals)
        def deep_render(idx, s, ab):
            face_v2.apply_face_abmx(ab)
            return maker.render(f'c2_id_{idx}', s, 0.18)

        def brow_render(z_cand, s, ab):
            appearance.set_appear({'eyebrowLayout': [float(v) for v in z_cand[:4]], 'eyebrowTilt': float(z_cand[4])})
            face_v2.apply_face_abmx(ab)
            return maker.render('c2_id_brow', s, 0.18)

        best_s, best_ab, z_best, id_info = face_v2.optimize_identity_deep(
            target_rgb, best_s, best_ab, s0_vec, deep_render, max_evals=165,
            brow_fn=brow_render, z_init=z_best,
        )
        ap_best['eyebrowLayout'] = [float(v) for v in z_best[:4]]
        ap_best['eyebrowTilt'] = float(z_best[4])
        print(f'[Deep 3D Opt] evals={id_info.get("evals", 0)} ens: {id_info.get("before_sim", 0):.4f} -> {id_info.get("after_sim", 0):.4f} '
              f'| sface: {id_info.get("before_sface", 0):.4f} -> {id_info.get("after_sface", 0):.4f} '
              f'| arc: {id_info.get("before_arcface", 0):.4f} -> {id_info.get("after_arcface", 0):.4f} '
              f'| geom: {id_info.get("before_geom", 0):.3f} -> {id_info.get("after_geom", 0):.3f}', flush=True)
        print(f'[Deep 3D Opt] improvements={id_info.get("improvements", [])}', flush=True)

        # Stage 1.9: Quick re-polish of pupilW/Y, browAlpha, lipAlpha on the final sculpted 3D face
        ap_polish_candidates = []
        bc = list(ap_best['eyebrowColor'])
        lc = list(ap_best['lipColor'])
        pw0 = float(ap_best.get('pupilW', 0.62))
        py0 = float(ap_best.get('pupilY', 0.50))
        cur_ap = dict(ap_best)
        best_pol_obj = id_info.get('after_sim', 0.0) + 0.08 * id_info.get('after_reg', 0.0)
        emb_t = identity.dual_embedding(target_rgb)
        polish_groups = [
            [('pw_lo', dict(pupilW=round(max(0.54, pw0 - 0.03), 4), pupilH=round(max(0.52, (pw0 - 0.03) * 0.96), 4))),
             ('pw_hi', dict(pupilW=round(min(0.72, pw0 + 0.03), 4), pupilH=round(min(0.70, (pw0 + 0.03) * 0.96), 4)))],
            [('py_lo', dict(pupilY=round(max(0.40, py0 - 0.03), 4))),
             ('py_hi', dict(pupilY=round(min(0.60, py0 + 0.03), 4)))],
            [('b_soft', dict(eyebrowColor=[bc[0], bc[1], bc[2], max(0.68, bc[3] - 0.10)])),
             ('b_bold', dict(eyebrowColor=[bc[0], bc[1], bc[2], min(0.98, bc[3] + 0.08)]))],
            [('l_soft', dict(lipColor=[lc[0], lc[1], lc[2], max(0.38, lc[3] - 0.10)], lipGloss=0.20)),
             ('l_full', dict(lipColor=[lc[0], lc[1], lc[2], min(0.72, lc[3] + 0.10)], lipGloss=0.35))],
        ]
        pol_changes = []
        for grp in polish_groups:
            for lbl, upd in grp:
                cand = dict(cur_ap)
                cand.update(upd)
                appearance.set_appear({k: v for k, v in cand.items() if k not in hair_keys})
                p = maker.render(f'c2_pol_{lbl}', best_s, 0.18)
                rr = image(p)
                sd = identity.dual_similarity(identity.dual_embedding(rr), emb_t)
                rg = identity.regional_scores(target_rgb, rr)
                if sd and rg:
                    obj = float(sd['ensemble']) + 0.08 * ((rg['eyes'] + rg['nose'] + rg['mouth']) / 3.0)
                    if obj > best_pol_obj + 0.0015:
                        best_pol_obj = obj
                        cur_ap = cand
                        pol_changes.append(lbl)
        ap_open = appearance.set_appear({k: v for k, v in cur_ap.items() if k not in hair_keys})
        face_v2.apply_face_abmx(best_ab)
        print(f'[Stage 1.9 Polish] changes={pol_changes}', flush=True)

        # Capture unobstructed open-face render + FUV for Cycle 3
        face_overlay.set_overlay(None, mode='under')
        face_overlay.set_overlay(None, mode='over')
        open_shot = maker.render('c2_open_final', best_s, 0.35)
        shutil.copyfile(open_shot, out_dir / 'pure3d_open.png')
        request('faceuv', 'c2_open_final', 0, 0.5, 0, 19, 9)
        shutil.copyfile(WORK / 'c2_open_final.fuv', out_dir / 'cycle2_base.fuv')
        open_ds, open_reg = _score_str(target_rgb, image(open_shot))
        print(f'[Cycle 2 Open 3D] sface={open_ds["sface"]:.4f} arc={open_ds["arcface"]:.4f} ens={open_ds["ensemble"]:.4f} '
              f'reg=[e:{open_reg["eyes"]:.3f} n:{open_reg["nose"]:.3f} m:{open_reg["mouth"]:.3f}]', flush=True)

        # Test Cycle 1 top 3 vanilla hairs + apply_face_abmx after Reload!
        hair_cands = [
            ('B4_F5_S2', dict(hairBackId=4, hairFrontId=5, hairSideId=2, hairColor=[0.04, 0.032, 0.03, 1.0])),
            ('B4_F56_S2', dict(hairBackId=4, hairFrontId=56, hairSideId=2, hairColor=[0.04, 0.032, 0.03, 1.0])),
            ('B4_F57_S2', dict(hairBackId=4, hairFrontId=57, hairSideId=2, hairColor=[0.04, 0.032, 0.03, 1.0])),
        ]
        best_hair = None
        best_hair_score = -9.9
        hair_results = {}
        for htag, hd in hair_cands:
            ap_h = dict(ap_open)
            ap_h.update(hd)
            appearance.set_appear(ap_h)
            time.sleep(0.55)
            face_v2.apply_face_abmx(best_ab)
            hs = maker.render(f'c2_hair_{htag}', best_s, 0.35)
            shutil.copyfile(hs, out_dir / f'hair_{htag}.png')
            h_ds, h_reg = _score_str(target_rgb, image(hs))
            h_obj = h_ds['ensemble'] + 0.05 * ((h_reg['eyes'] + h_reg['nose'] + h_reg['mouth']) / 3.0)
            hair_results[htag] = dict(ds=h_ds, reg=h_reg, obj=h_obj)
            print(f'[Hair Test] {htag}: sface={h_ds["sface"]:.4f} arc={h_ds["arcface"]:.4f} ens={h_ds["ensemble"]:.4f}', flush=True)
            if h_obj > best_hair_score:
                best_hair_score = h_obj
                best_hair = (htag, hd, h_ds, h_reg)

        ap_hair = dict(ap_open)
        ap_hair.update(best_hair[1])
        card_a, rel_a, mae_a = _save_and_verify('v2_cycle2_pure', tpl_name, best_s, z_best, best_ab, ap_hair, out_dir)
        shutil.copyfile(card_a, WORK / 'v2_cycle2_pure.png')
        shutil.copyfile(rel_a, out_dir / 'pure3d_hair.png')
        hair_ds, hair_reg = _score_str(target_rgb, image(rel_a))
        print(f'[Card A Exported] hair={best_hair[0]} reload_MAE={mae_a:.4f} | sface={hair_ds["sface"]:.4f} arc={hair_ds["arcface"]:.4f} ens={hair_ds["ensemble"]:.4f}', flush=True)

    # Save checkpoint state for Cycle 3 & 4
    state = dict(
        target_path=str(photo_path),
        template_path=str(tpl_path),
        tpl_name=tpl_name,
        sliders=best_s.tolist(),
        s0=s0_vec.tolist(),
        abmx={k: v.tolist() for k, v in best_ab.items()},
        z_best=z_best.tolist(),
        ap_open=ap_open,
        ap_hair=ap_hair,
        fuv_path=str(out_dir / 'cycle2_base.fuv'),
        hs2_open_path=str(out_dir / 'pure3d_open.png'),
        card_a_path=str(card_a),
        card_a_reload_path=str(rel_a),
        metrics=dict(
            pre_opt=dict(ds=pre_ds, reg=pre_reg),
            open_3d=dict(ds=open_ds, reg=open_reg, geom=dense_loss(dense_features(image(out_dir / 'pure3d_open.png')), dense_features(target_rgb))),
            hair_3d=dict(ds=hair_ds, reg=hair_reg, hair=best_hair[0], mae=mae_a),
        ),
        elapsed_sec=round(time.monotonic() - t0, 1),
    )
    (out_dir / 'state.json').write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf8')

    # Find previous pure3d baseline if available for side-by-side comparison
    prev_pure = WORK / 'v2_runs' / '20261214-025136' / 'v2_card_pure_reload.png'
    if not prev_pure.exists():
        prev_pure = out_dir / 'stage1_bone.png'
        prev_lbl = 'Stage 1 Bone'
    else:
        prev_lbl = 'Prev Pure 3D'

    # Generate visual audit sheet 1: 5-tile IPD-aligned half-splits
    at = _align_ipd(target_rgb)
    cols = [('Target Photo', None, at)]
    for name_lbl, p in [
        (prev_lbl, prev_pure),
        ('Pre-DeepOpt', out_dir / 'before_opt.png'),
        ('Cycle2 Open 3D', out_dir / 'pure3d_open.png'),
        (f'Cycle2 Hair ({best_hair[0]})', out_dir / 'pure3d_hair.png'),
    ]:
        rgb = image(p)
        ds, reg = _score_str(target_rgb, rgb)
        ar = _align_ipd(rgb)
        sp = at.copy()
        sp[:, 256:] = ar[:, 256:]
        cv2.line(sp, (256, 0), (256, 512), (0, 255, 255), 1)
        lbl = f'{name_lbl} | E={ds["ensemble"]:.3f} A={ds["arcface"]:.3f} S={ds["sface"]:.3f} | r[{reg["eyes"]:.2f},{reg["nose"]:.2f},{reg["mouth"]:.2f}]'
        cols.append((lbl, None, sp))

    sheet = Image.new('RGB', (512 * len(cols), 548), (21, 24, 29))
    dr = ImageDraw.Draw(sheet)
    for idx, (lbl, _, im) in enumerate(cols):
        sheet.paste(Image.fromarray(im), (idx * 512, 0))
        dr.text((idx * 512 + 8, 516), lbl, fill=(227, 232, 237))
    sheet.save(out_dir / 'cycle2_audit_sheet.png')

    # Generate visual audit sheet 2: 2x zoomed Eyes+Brows / Nose / Mouth+Chin
    imgs_al = [at, _align_ipd(image(out_dir / 'before_opt.png')), _align_ipd(image(out_dir / 'pure3d_open.png')), _align_ipd(image(out_dir / 'pure3d_hair.png'))]
    hdrs = ['Target', 'Pre-DeepOpt', 'Cycle2 Open 3D', f'Cycle2 + {best_hair[0]}']
    rois = [
        ('Eyes+Brows', (115, 165, 397, 275)),
        ('Nose', (195, 225, 317, 345)),
        ('Mouth+Chin', (170, 325, 342, 465)),
    ]
    cw, ch = 360, 190
    zsheet = Image.new('RGB', (cw * len(imgs_al), 40 + ch * len(rois)), (21, 24, 29))
    zdr = ImageDraw.Draw(zsheet)
    for c_idx, htxt in enumerate(hdrs):
        zdr.text((c_idx * cw + 14, 12), htxt, fill=(119, 228, 208))
    for r_idx, (rname, (x0, y0, x1, y1)) in enumerate(rois):
        for c_idx, arr in enumerate(imgs_al):
            crop = Image.fromarray(arr[y0:y1, x0:x1]).resize((cw - 12, ch - 24), Image.BICUBIC)
            zsheet.paste(crop, (c_idx * cw + 6, 40 + r_idx * ch))
        zdr.text((10, 40 + r_idx * ch + ch - 20), rname, fill=(200, 210, 220))
    zsheet.save(out_dir / 'cycle2_zoom_features.png')
    print(f'[Cycle 2 Complete] Total time={time.monotonic() - t0:.1f}s -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
