"""End-to-end FaceLab v2 pipeline CLI: Cycle 2 Deep 3D Opt -> Cycle 3 Closed-Loop UV De-Lighting -> Cycle 4 Multi-Angle Check."""
import argparse
import shutil
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from tools.cards import read, face
from tools.client import WORK, request
from engine import maker, face_v2, appearance, face_overlay, identity
from engine.vision import image, analyze, detectors
from engine.face_metrics import dense_features, dense_loss
from engine.fde import predict

# Long straight dark hair matching natural East Asian brow visibility (B0 F56 S2)
DEFAULT_HAIR = dict(
    hairBackId=0,
    hairFrontId=56,
    hairSideId=2,
    hairColor=[0.04, 0.032, 0.03, 1.0],
)

ANGLES = [
    ('0° Front', 0.0, 0.0),
    ('+25° 3/4', 25.0, 0.0),
    ('-25° 3/4', -25.0, 0.0),
    ('+58° Profile', 58.0, -3.0),
]


def _align_ipd(img, sz=512):
    lm = detectors()[1].process(img).multi_face_landmarks[0].landmark
    pts = np.array([(q.x * img.shape[1], q.y * img.shape[0]) for q in lm], dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(
        np.array([pts[468], pts[473]], np.float32),
        np.array([[196.0, 230.0], [316.0, 230.0]], np.float32),
    )
    return cv2.warpAffine(img, M, (sz, sz), flags=cv2.INTER_LINEAR, borderValue=(36, 38, 42))


def _save_and_verify(name, tpl_name, sliders, z_extras, abmx, ap_dict, ov_path, ov_mode, out_dir):
    (WORK / (name + '.png')).unlink(missing_ok=True)
    z_arr = np.asarray(z_extras, dtype=np.float32)
    ap_eff = dict(ap_dict)
    ap_eff['eyebrowLayout'] = [float(v) for v in z_arr[:4]]
    ap_eff['eyebrowTilt'] = float(z_arr[4])
    appearance.set_appear(ap_eff)
    time.sleep(0.55)
    face_v2.apply_face_abmx(abmx)
    face_overlay.set_overlay(None, mode='under')
    face_overlay.set_overlay(None, mode='over')
    if ov_path is not None:
        face_overlay.set_overlay(ov_path, mode=ov_mode)
    shot = maker.render(name + '_pre', sliders, 0.45)
    request('save', name, shot.stem)
    card = WORK / (name + '.png')

    # Full reload verification from template -> saved card
    face_overlay.set_overlay(None, mode='under')
    face_overlay.set_overlay(None, mode='over')
    maker.load(tpl_name)
    s_rel = maker.load(name)
    ab_rel = face_v2.read_face_abmx()
    ap_rel = appearance.read_appear()
    ex_rel = maker.extras()
    assert np.allclose(s_rel, sliders, atol=1e-6, rtol=0), 'Reload slider mismatch'
    assert np.allclose(ex_rel[:5], z_arr[:5], atol=1e-5, rtol=0), 'Reload eyebrow layout mismatch'
    for k in abmx:
        assert np.allclose(ab_rel[k], abmx[k], atol=1e-5, rtol=0), f'Reload ABMX mismatch: {k}'
    assert int(ap_rel['moleId']) == int(ap_eff['moleId']), 'Reload moleId mismatch'
    rel_shot = maker.capture(name + '_reload')
    im_pre = np.asarray(Image.open(shot).convert('RGB'), np.float32)
    im_rel = np.asarray(Image.open(rel_shot).convert('RGB'), np.float32)
    full_mae = float(np.abs(im_pre - im_rel).mean())
    face_mae = float(np.abs(im_pre[225:385, 180:332] - im_rel[225:385, 180:332]).mean())
    face_overlay.set_overlay(None, mode='under')
    face_overlay.set_overlay(None, mode='over')
    assert face_mae < 2.0, f'Reload face-ROI MAE too large: face={face_mae:.3f}, full={full_mae:.3f}'
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(card, out_dir / (name + '.png'))
    shutil.copyfile(rel_shot, out_dir / (name + '_reload.png'))
    return out_dir / (name + '.png'), out_dir / (name + '_reload.png'), face_mae


def _wait_maker():
    entered = False
    for _ in range(90):
        beat = WORK / 'heartbeat.txt'
        probe = WORK / 'probe.txt'
        if beat.exists() and time.time() - beat.stat().st_mtime < 6 and beat.read_text().strip() == '0.6.0':
            st = probe.read_text().splitlines() if probe.exists() else []
            if any(l.startswith('Maker ready') for l in st):
                time.sleep(0.8)
                return
            if 'title ready' in st and not entered:
                request('maker')
                entered = True
        time.sleep(1.0)
    raise RuntimeError('Timeout waiting for HS2 0.6.0 Maker ready')


def run_pipeline(photo_path, template_path=None, out_dir=None, match_hair=True, old_render_path=None):
    _wait_maker()
    default_tpl = WORK / 'head1_base.png' if (WORK / 'head1_base.png').exists() else (WORK / 'head2_base.png')
    tpl = Path(template_path) if template_path else default_tpl
    out_dir = Path(out_dir) if out_dir else (WORK / 'v2_runs' / time.strftime('%Y%m%d-%H%M%S'))
    out_dir.mkdir(parents=True, exist_ok=True)

    target_rgb = image(photo_path)
    Image.fromarray(target_rgb).save(out_dir / 'target.png')
    tpl_name = 'v2tpl_' + tpl.stem[:20]
    shutil.copyfile(tpl, WORK / (tpl_name + '.png'))
    head_id = int(face(read(tpl)[1])['headId'])

    prof = face_v2.load_head_profile(head_id, tpl)
    print(f'[v2] Template={tpl.name} (headId={head_id}), calibrated={prof is not None}', flush=True)

    hair_keys = {'hairBackId', 'hairFrontId', 'hairSideId', 'hairColor'}

    with maker.session(tpl_name) as base_sliders:
        z_init = maker.extras()
        orig_ap = appearance.read_appear()
        orig_hair = {k: orig_ap[k] for k in hair_keys}
        # Clear front/side bangs so Stage 1 bone fit, color calibration, brow fit, and faceuv have 0 hair occlusion
        appearance.set_appear({'hairFrontId': 0, 'hairSideId': 0})
        time.sleep(0.55)

        # Stage 1: Full FDE 205-dim + Prior-Regularized 40-dim Closed-Loop Bone Fit
        def s1_render(step, s, ab):
            face_v2.apply_face_abmx(ab)
            return maker.render(f'v2_s1_{step}', s, 0.30)

        best_s, best_ab, s1_info = face_v2.fit_bone_structure(
            target_rgb, base_sliders, prof, s1_render, bone_strength=0.85, iterations=5
        )
        print('[Stage 1] Fit history:', [(h['step'], round(h['total'], 4), round(h['geom'], 4), round(h['fde'], 4)) for h in s1_info['history']], flush=True)

        face_v2.apply_face_abmx(best_ab)
        s1_shot = maker.render('v2_stage1_bone', best_s, 0.35)
        shutil.copyfile(s1_shot, out_dir / 'stage1_bone.png')

        # Stage 1.5: Color/skin/eye calibration + eyebrow pose fit + realistic asset search on open forehead
        ap_best, _ = appearance.calibrate_appearance(
            target_rgb, lambda: maker.render('v2_s15_col', best_s, 0.25), apply_hair=None
        )
        z_best, brow_err = face_v2.fit_eyebrow_layout(
            target_rgb,
            lambda z: (appearance.set_appear({'eyebrowLayout': [float(v) for v in z[:4]], 'eyebrowTilt': float(z[4])}), face_v2.apply_face_abmx(best_ab), maker.render('v2_brow_fit', best_s, 0.20))[2],
            z_init,
            steps=2,
        )
        ap_best['eyebrowLayout'] = [float(v) for v in z_best[:4]]
        ap_best['eyebrowTilt'] = float(z_best[4])
        ap_best = appearance.set_appear({k: v for k, v in ap_best.items() if k not in hair_keys})
        face_v2.apply_face_abmx(best_ab)

        ap_best, ap_info = appearance.optimize_appearance_assets(
            target_rgb, ap_best, lambda idx, upd: (appearance.set_appear(upd), maker.render(f'v2_ap_{idx}', best_s, 0.18))[1], fast=False
        )
        ap_best = appearance.set_appear({k: v for k, v in ap_best.items() if k not in hair_keys})
        print(f'[Stage 1.5b] Assets Ens: {ap_info.get("before_sim", 0):.4f} -> {ap_info.get("after_sim", 0):.4f} changes={ap_info.get("changes", [])}', flush=True)

        # Stage 1.8: Deep 42-slider + 8-ABMX + 5-brow Dual-Identity Optimization (open forehead, matte skin)
        s0_vec = np.array(s1_info['s0'], dtype=np.float32)
        best_s, best_ab, z_opt, id_info = face_v2.optimize_identity_deep(
            target_rgb,
            best_s,
            best_ab,
            s0_vec,
            lambda idx, s, ab: (face_v2.apply_face_abmx(ab), maker.render(f'v2_id_{idx}', s, 0.18))[1],
            max_evals=120,
            brow_fn=lambda zc, s, ab: (appearance.set_appear({'eyebrowLayout': [float(v) for v in zc[:4]], 'eyebrowTilt': float(zc[4])}), face_v2.apply_face_abmx(ab), maker.render('v2_id_brow', s, 0.18))[2],
            z_init=z_best,
        )
        if z_opt is not None:
            z_best = z_opt
        ap_best['eyebrowLayout'] = [float(v) for v in z_best[:4]]
        ap_best['eyebrowTilt'] = float(z_best[4])
        ap_open = appearance.set_appear({k: v for k, v in ap_best.items() if k not in hair_keys})
        face_v2.apply_face_abmx(best_ab)
        s15_open_shot = maker.render('v2_stage15_open', best_s, 0.35)
        shutil.copyfile(s15_open_shot, out_dir / 'stage15_open.png')
        print(f'[Stage 1.8] Deep 3D open-face: ens {id_info.get("before_sim", 0):.4f} -> {id_info.get("after_sim", 0):.4f} '
              f'(Arc={id_info.get("after_arcface", 0):.4f}, SFace={id_info.get("after_sface", 0):.4f}, evals={id_info.get("evals", 0)})', flush=True)

        # Stage 2 projection map & cached LUT on final unobstructed mesh
        face_overlay.set_overlay(None, mode='under')
        face_overlay.set_overlay(None, mode='over')
        base_for_ov = maker.render('v2_ov_base', best_s, 0.35)
        request('faceuv', 'v2_ov_base', 0, 0.5, 0, 19, 9)
        fuv_path = WORK / 'v2_ov_base.fuv'
        hs2_rgb = image(base_for_ov)
        lut = face_overlay.build_uv_remap(fuv_path, h=512, w=512, tex_size=1024)

        # Pre-bake closed-loop de-lit overlays while forehead is clear of hair
        candidates = [
            ('cl_over_nobrow_75', 'over', 0.75, 'core', False, 0.22, None),
            ('cl_over_brow_80', 'over', 0.80, 'core', True, 0.12, 0.05),
            ('cl_over_brow_90', 'over', 0.90, 'core', True, 0.08, 0.03),
            ('cl_under_brow_85', 'under', 0.85, 'core', True, 0.12, 0.05),
        ]
        ov_pre = []
        for tag, mode, opac, mstyle, inc_b, lip_scale, brow_alpha in candidates:
            ap_step = {k: v for k, v in ap_open.items() if k not in hair_keys}
            lc = list(ap_open['lipColor'])
            ap_step['lipColor'] = [lc[0], lc[1], lc[2], lc[3] * lip_scale]
            if inc_b and brow_alpha is not None:
                bc = list(ap_open['eyebrowColor'])
                ap_step['eyebrowColor'] = [bc[0], bc[1], bc[2], brow_alpha]
            appearance.set_appear(ap_step)
            face_v2.apply_face_abmx(best_ab)
            ov_png = out_dir / f'uv_{tag}.png'

            def cl_render(png_p, md):
                face_overlay.set_overlay(None, 'under')
                face_overlay.set_overlay(None, 'over')
                face_overlay.set_overlay(png_p, mode=md)
                return maker.render(f'v2_cl_{tag}', best_s, 0.22)

            _, rmse_hist, _, _ = face_overlay.bake_face_overlay_closed_loop(
                target_rgb, hs2_rgb, fuv_path, ov_png, cl_render,
                mode=mode, opacity=opac, mask_style=mstyle, include_brows=inc_b,
                iters=3, tex_size=1024, skin_color=ap_open['skinColor'][:3], lut=lut,
            )
            ov_pre.append((tag, mode, opac, ov_png, ap_step, rmse_hist))

        # Apply matching long straight hair once, restore ABMX, capture Card A & score all Stage 2 variants
        face_overlay.set_overlay(None, mode='under')
        face_overlay.set_overlay(None, mode='over')
        hair_set = DEFAULT_HAIR if match_hair else orig_hair
        ap_hair = appearance.set_appear({**ap_open, **{k: hair_set[k] for k in hair_keys}})
        time.sleep(0.55)
        face_v2.apply_face_abmx(best_ab)
        s15_shot = maker.render('v2_stage15_appear', best_s, 0.35)
        shutil.copyfile(s15_shot, out_dir / 'stage15_appear.png')

        # Evaluate overlay candidates with hair ON (zero Reload between swaps!)
        emb_t = identity.dual_embedding(target_rgb)
        ov_results = []
        for tag, mode, opac, ov_png, ap_step, rmse_hist in ov_pre:
            ap_ov = {**ap_hair, **ap_step}
            appearance.set_appear(ap_step)
            face_v2.apply_face_abmx(best_ab)
            face_overlay.set_overlay(None, 'under')
            face_overlay.set_overlay(None, 'over')
            face_overlay.set_overlay(ov_png, mode=mode)
            shot = maker.render(f'v2_s2_{tag}', best_s, 0.30)
            shutil.copyfile(shot, out_dir / f'stage2_{tag}.png')
            ds = identity.dual_similarity(identity.dual_embedding(image(shot)), emb_t) or dict(sface=0.0, arcface=0.0, ensemble=0.0)
            print(f'[Stage 2] {tag}: Ens={ds["ensemble"]:.4f} Arc={ds["arcface"]:.4f} SFace={ds["sface"]:.4f} RMSE={rmse_hist}', flush=True)
            ov_results.append((tag, mode, opac, ov_png, ap_ov, out_dir / f'stage2_{tag}.png', ds))

        # Export & reload-verify Card A (Pure 3D Bone + Identity + Appearance)
        card_a, rel_a, mae_a = _save_and_verify(
            'v2_card_pure', tpl_name, best_s, z_best, best_ab, ap_hair, None, 'under', out_dir
        )
        print(f'[Card A] Pure bone+makeup exported & reloaded MAE={mae_a:.4f}', flush=True)

        # Export & reload-verify Card B (Winning Closed-Loop De-Lit UV Card)
        chosen = max(ov_results, key=lambda x: x[6]['ensemble'])
        card_b, rel_b, mae_b = _save_and_verify(
            'v2_card_overlay', tpl_name, best_s, z_best, best_ab, chosen[4], chosen[3], chosen[1], out_dir
        )
        print(f'[Card B] Overlay ({chosen[0]}) exported & reloaded MAE={mae_b:.4f}', flush=True)

        # Multi-angle verification on both exported cards (0°, +25°, -25°, +58°)
        angle_rows = []
        for rtitle, cname, ctag in [('Card A (Pure 3D)', 'v2_card_pure', 'ca'), ('Card B (Closed-Loop UV)', 'v2_card_overlay', 'cb')]:
            face_overlay.set_overlay(None, 'under')
            face_overlay.set_overlay(None, 'over')
            maker.load(cname)
            r_imgs = []
            for a_idx, (albl, yaw, pitch) in enumerate(ANGLES):
                ap_p = maker.capture_angle(f'v2_ang_{ctag}_{a_idx}', yaw=yaw, pitch=pitch)
                r_imgs.append((f'{rtitle} | {albl}', Image.open(ap_p).convert('RGB').resize((384, 384), Image.BICUBIC)))
            angle_rows.append(r_imgs)
            face_overlay.set_overlay(None, 'under')
            face_overlay.set_overlay(None, 'over')

    # Save multi_angle_check.png
    ang_sheet = Image.new('RGB', (384 * len(ANGLES), (384 + 34) * 2), (21, 24, 29))
    adr = ImageDraw.Draw(ang_sheet)
    for r_idx, r_imgs in enumerate(angle_rows):
        y0 = r_idx * (384 + 34)
        for c_idx, (albl, aim) in enumerate(r_imgs):
            ang_sheet.paste(aim, (c_idx * 384, y0))
            adr.text((c_idx * 384 + 10, y0 + 384 + 8), albl, fill=(227, 232, 237))
    ang_sheet.save(out_dir / 'multi_angle_check.png')
    shutil.copyfile(out_dir / 'multi_angle_check.png', WORK / 'v2_multi_angle_check.png')

    # Quantitative comparison + pixel-aligned half-split check
    f_t = dense_features(target_rgb)
    f_open = dense_features(image(out_dir / 'stage15_open.png'))
    f_a = dense_features(image(rel_a))
    f_b = dense_features(image(rel_b))
    c_t, _, _ = analyze(target_rgb)
    c_a, _, _ = analyze(image(rel_a))
    c_b, _, _ = analyze(image(rel_b))
    vt, va, vb = predict(c_t), predict(c_a), predict(c_b)
    ds_open = identity.detailed_similarity(target_rgb, image(out_dir / 'stage15_open.png')) or dict(sface=0.0, arcface=0.0, ensemble=0.0)
    ds_a = identity.detailed_similarity(target_rgb, image(rel_a)) or dict(sface=0.0, arcface=0.0, ensemble=0.0)
    ds_b = identity.detailed_similarity(target_rgb, image(rel_b)) or dict(sface=0.0, arcface=0.0, ensemble=0.0)
    reg_a = identity.regional_scores(target_rgb, image(rel_a)) or dict(eyes=0.0, nose=0.0, mouth=0.0)
    reg_b = identity.regional_scores(target_rgb, image(rel_b)) or dict(eyes=0.0, nose=0.0, mouth=0.0)
    print('\n=== Quantitative Comparison (Dual SFace + ArcFace_R50 + 40-dim) ===')
    print(f'Open 3D: Ens={ds_open["ensemble"]:.4f} (Arc={ds_open["arcface"]:.4f}, SFace={ds_open["sface"]:.4f})')
    print(f'Card A:  Ens={ds_a["ensemble"]:.4f} (Arc={ds_a["arcface"]:.4f}, SFace={ds_a["sface"]:.4f}) | Reg=[e:{reg_a["eyes"]:.3f} n:{reg_a["nose"]:.3f} m:{reg_a["mouth"]:.3f}] | MAE={mae_a:.4f}')
    print(f'Card B:  Ens={ds_b["ensemble"]:.4f} (Arc={ds_b["arcface"]:.4f}, SFace={ds_b["sface"]:.4f}) | Reg=[e:{reg_b["eyes"]:.3f} n:{reg_b["nose"]:.3f} m:{reg_b["mouth"]:.3f}] | MAE={mae_b:.4f}')
    print(f'Dense 40-dim error: Open={dense_loss(f_open, f_t):.4f}, Card A={dense_loss(f_a, f_t):.4f}, Card B={dense_loss(f_b, f_t):.4f}')
    print(f'FDE 54-dim RMSE:    Card A={float(np.sqrt(np.mean((va[:54]-vt[:54])**2))):.4f}, Card B={float(np.sqrt(np.mean((vb[:54]-vt[:54])**2))):.4f}')

    # Save IPD-aligned half-split check
    at = _align_ipd(target_rgb)
    split_tiles = [('Target Photo', at)]
    for lbl, img_p in [
        ('Open 3D', out_dir / 'stage15_open.png'),
        ('Card A Pure 3D', rel_a),
        ('Over NoBrow 75%', out_dir / 'stage2_cl_over_nobrow_75.png'),
        ('Over Brow 90%', out_dir / 'stage2_cl_over_brow_90.png'),
        ('Under Brow 85%', out_dir / 'stage2_cl_under_brow_85.png'),
    ]:
        ar = _align_ipd(image(img_p))
        sp = at.copy()
        sp[:, 256:] = ar[:, 256:]
        cv2.line(sp, (256, 0), (256, 512), (0, 255, 255), 1)
        split_tiles.append((lbl, sp))
    sh_img = Image.new('RGB', (512 * len(split_tiles), 544), (21, 24, 29))
    dr = ImageDraw.Draw(sh_img)
    for idx, (lbl, im) in enumerate(split_tiles):
        sh_img.paste(Image.fromarray(im), (idx * 512, 0))
        dr.text((idx * 512 + 10, 516), lbl, fill=(227, 232, 237))
    sh_img.save(out_dir / 'half_split_check.png')
    shutil.copyfile(out_dir / 'half_split_check.png', WORK / 'v2_half_split_check.png')

    if old_render_path and Path(old_render_path).exists():
        ds_old = identity.detailed_similarity(target_rgb, image(old_render_path)) or dict(sface=0.0, arcface=0.0, ensemble=0.0)
        f_old = dense_features(image(old_render_path))
        print(f'OLD BrowEye: Ens={ds_old["ensemble"]:.4f} (Arc={ds_old["arcface"]:.4f}, SFace={ds_old["sface"]:.4f}), dense_err={dense_loss(f_old, f_t):.4f}')
        cols = [
            ('Target Photo', out_dir / 'target.png'),
            ('Old (BrowEye)', Path(old_render_path)),
            ('V2 Pure 3D (Card A)', rel_a),
            ('V2 Closed-Loop (Card B)', rel_b),
        ]
    else:
        cols = [
            ('Target Photo', out_dir / 'target.png'),
            ('V2 Open 3D', out_dir / 'stage15_open.png'),
            ('V2 Pure 3D (Card A)', rel_a),
            ('V2 Closed-Loop (Card B)', rel_b),
        ]
    tile = 384
    sheet = Image.new('RGB', (tile * len(cols), tile + 34), (21, 24, 29))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, path) in enumerate(cols):
        im = Image.open(path).convert('RGB')
        im.thumbnail((tile, tile))
        px = idx * tile + (tile - im.width) // 2
        py = (tile - im.height) // 2
        sheet.paste(im, (px, py))
        draw.text((idx * tile + 12, tile + 8), label, fill=(227, 232, 237))
    sheet.save(out_dir / 'comparison.png')
    shutil.copyfile(out_dir / 'comparison.png', WORK / 'v2_comparison.png')
    print('Saved comparison, half_split_check, & multi_angle_check in:', out_dir, flush=True)
    return out_dir


def run_v3_pipeline(photo_path, template_path=None, out_dir=None, body_photo=None, height_cm=None, side_body=None, freeze_bones=True):
    """Run full V3 pipeline (Bones -> Eyes -> Hair+HeadScale -> Eyebrows -> Regional Youthful UV -> Optional BodyLab)."""
    from engine.project import Project
    _wait_maker()
    default_tpl = WORK / 'head1_base.png' if (WORK / 'head1_base.png').exists() else (WORK / 'head2_base.png')
    tpl = Path(template_path) if template_path else default_tpl
    out_dir = Path(out_dir) if out_dir else (WORK / 'v3_runs' / time.strftime('%Y%m%d-%H%M%S'))
    out_dir.mkdir(parents=True, exist_ok=True)

    proj = Project.create(photo_path, tpl, manual=False)
    proj.report = lambda s: print('[V3 Auto]', s, flush=True)
    pure_cid, ov_cid = proj.run_v3_auto(toggles={'bones_locked': freeze_bones})
    card_pure = proj.export(pure_cid)
    card_ov = proj.export(ov_cid)
    shutil.copyfile(card_pure, out_dir / 'v3_card_pure.png')
    shutil.copyfile(card_ov, out_dir / 'v3_card_overlay.png')
    angles = proj.capture_multi_angles(ov_cid)
    print(f'[V3 Auto] Pure={card_pure.name} Overlay={card_ov.name} Angles={len(angles)}', flush=True)
    if body_photo and height_cm is not None:
        unified_card, bp = proj.merge_body(ov_cid, body_photo, float(height_cm), side_photo=side_body, abmx=True)
        shutil.copyfile(unified_card, out_dir / 'v3_full_body_card.png')
        print(f'[V3 Auto + BodyLab] Unified={unified_card.name} Folder={bp.folder}', flush=True)
    return proj, out_dir


def main():
    ap = argparse.ArgumentParser(description='HS2 FaceLab v3 / v2 全流程自动生成与对比验证')
    ap.add_argument('--photo', default=str(WORK / 'user_target.png'))
    ap.add_argument('--template', default=str(WORK / 'head1_base.png'))
    ap.add_argument('--out', default=None)
    ap.add_argument('--no-hair', action='store_true')
    ap.add_argument('--old', default=None)
    ap.add_argument('--v2', action='store_true', help='使用 V2 旧版流程')
    ap.add_argument('--body-photo', default=None, help='可选全身身材照路径（触发 BodyLab 统一合并导出）')
    ap.add_argument('--side-body', default=None, help='可选侧面身材照路径')
    ap.add_argument('--height', type=float, default=None, help='目标身高厘米（搭配 --body-photo 使用）')
    ap.add_argument('--unlock-bones', action='store_true', help='允许 V3 眼神阶段微调眼睑骨骼')
    args = ap.parse_args()
    if args.v2:
        run_pipeline(args.photo, args.template, args.out, match_hair=not args.no_hair, old_render_path=args.old)
    else:
        run_v3_pipeline(
            args.photo, args.template, args.out,
            body_photo=args.body_photo, height_cm=args.height,
            side_body=args.side_body, freeze_bones=not args.unlock_bones,
        )


if __name__ == '__main__':
    main()
