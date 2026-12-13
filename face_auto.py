"""End-to-end FaceLab v2 pipeline CLI: Stage 1 (headId=1 40-dim regularized dual fit + brow fit) -> Stage 1.5 -> Stage 2."""
import argparse
import shutil
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from tools.cards import read, face
from tools.client import ROOT, WORK, request
from engine import maker, face_v2, appearance, face_overlay, identity
from engine.vision import image, analyze, detectors
from engine.face_metrics import dense_features, dense_loss
from engine.fde import predict

# Clean forehead-exposing soft parted dark hair matching target brow visibility (B4 F56 S2)
DEFAULT_HAIR = dict(
    hairBackId=4,
    hairFrontId=56,
    hairSideId=2,
    hairColor=[0.04, 0.032, 0.03, 1.0],
)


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
    face_v2.apply_face_abmx(abmx)
    if ov_path is not None:
        face_overlay.set_overlay(None, mode='under')
        face_overlay.set_overlay(None, mode='over')
        face_overlay.set_overlay(ov_path, mode=ov_mode)
    else:
        face_overlay.set_overlay(None, mode='under')
        face_overlay.set_overlay(None, mode='over')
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

    with maker.session(tpl_name) as base_sliders:
        z_init = maker.extras()
        orig_ap = appearance.read_appear()
        orig_hair = {k: orig_ap[k] for k in ('hairBackId', 'hairFrontId', 'hairSideId', 'hairColor')}
        # Clear front/side bangs so Stage 1 bone fit, color calibration, brow fit, and faceuv have 0 hair occlusion
        appearance.set_appear({'hairFrontId': 0, 'hairSideId': 0})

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

        # Stage 1.5: Color/skin/eye calibration + eyebrow pose fit on open forehead
        ap_best, _ = appearance.calibrate_appearance(
            target_rgb, lambda: maker.render('v2_s15_col', best_s, 0.28), apply_hair=None
        )
        z_best, brow_err = face_v2.fit_eyebrow_layout(
            target_rgb,
            lambda z: (maker.extras(np.r_[z[:5], np.ones(6, np.float32)]), face_v2.apply_face_abmx(best_ab), maker.render('v2_brow_fit', best_s, 0.25))[2],
            z_init,
            steps=2,
        )
        ap_best['eyebrowLayout'] = [float(v) for v in z_best[:4]]
        ap_best['eyebrowTilt'] = float(z_best[4])
        ap_best = appearance.set_appear(ap_best)
        face_v2.apply_face_abmx(best_ab)

        # Stage 1.8: Identity-guided 3D refinement using CPU SFace cosine similarity (still open forehead, matte skin)
        s0_vec = np.array(s1_info['s0'], dtype=np.float32)
        best_s, best_ab, id_info = face_v2.optimize_identity_3d(
            target_rgb,
            best_s,
            best_ab,
            s0_vec,
            lambda idx, s, ab: (face_v2.apply_face_abmx(ab), maker.render(f'v2_id_{idx}', s, 0.25))[1],
            max_evals=24,
        )
        face_v2.apply_face_abmx(best_ab)
        s15_open_shot = maker.render('v2_stage15_open', best_s, 0.35)
        shutil.copyfile(s15_open_shot, out_dir / 'stage15_open.png')
        print(f'[Stage 1.8] SFace open-face: {id_info.get("before_sim", 0):.4f} -> {id_info.get("after_sim", 0):.4f} '
              f'({id_info.get("evals", 0)} evals, improved={id_info.get("improvements", [])})', flush=True)
        print(f'[Stage 1.5] Brow fit err={brow_err:.4f}, skin={[round(x,3) for x in ap_best["skinColor"]]}, '
              f'lip={[round(x,3) for x in ap_best["lipColor"]]}, pupil={[round(x,3) for x in ap_best["pupilColor"]]}', flush=True)

        # Stage 2 projection map on final identity-refined unobstructed mesh
        face_overlay.set_overlay(None, mode='under')
        face_overlay.set_overlay(None, mode='over')
        base_for_ov = maker.render('v2_ov_base', best_s, 0.35)
        request('faceuv', 'v2_ov_base', 0, 0.5, 0, 19, 9)
        fuv_path = WORK / 'v2_ov_base.fuv'
        hs2_rgb = image(base_for_ov)

        # Apply matching brow-exposing hair if requested (otherwise restore template hair)
        hair_set = DEFAULT_HAIR if match_hair else orig_hair
        ap_best = appearance.set_appear({k: hair_set[k] for k in ('hairBackId', 'hairFrontId', 'hairSideId', 'hairColor')})
        time.sleep(0.60)
        face_v2.apply_face_abmx(best_ab)
        s15_shot = maker.render('v2_stage15_appear', best_s, 0.35)
        shutil.copyfile(s15_shot, out_dir / 'stage15_appear.png')

        # Export & reload-verify Card A (Pure 3D Bone + Identity + Appearance)
        card_a, rel_a, mae_a = _save_and_verify(
            'v2_card_pure', tpl_name, best_s, z_best, best_ab, ap_best, None, 'under', out_dir
        )
        print(f'[Card A] Pure bone+makeup exported & reloaded MAE={mae_a:.4f}', flush=True)

        # Restore state and evaluate seamless Stage 2 photo-to-UV blends (keeping crisp HS2 brows)
        ap_best['eyebrowLayout'] = [float(v) for v in z_best[:4]]
        ap_best['eyebrowTilt'] = float(z_best[4])
        appearance.set_appear(ap_best)
        face_v2.apply_face_abmx(best_ab)

        emb_t = identity.embedding(target_rgb)
        ov_results = []
        candidates = [
            ('over_55_nobrow', 'over', 0.55, 'core', False),
            ('over_65_nobrow', 'over', 0.65, 'core', False),
            ('over_75_nobrow', 'over', 0.75, 'core', False),
        ]
        for tag, mode, opac, mstyle, inc_b in candidates:
            ov_png = out_dir / f'uv_{tag}.png'
            face_overlay.bake_face_overlay(
                target_rgb, hs2_rgb, fuv_path, ov_png,
                opacity=opac, mask_style=mstyle, include_brows=inc_b, tex_size=1024,
                mode=mode, skin_color=ap_best['skinColor'][:3],
            )
            ap_ov = dict(ap_best)
            lc = list(ap_best['lipColor'])
            ap_ov['lipColor'] = [lc[0], lc[1], lc[2], lc[3] * (0.18 if inc_b else 0.25)]
            appearance.set_appear(ap_ov)
            face_v2.apply_face_abmx(best_ab)
            face_overlay.set_overlay(None, 'under')
            face_overlay.set_overlay(None, 'over')
            face_overlay.set_overlay(ov_png, mode=mode)
            shot = maker.render(f'v2_s2_{tag}', best_s, 0.35)
            shutil.copyfile(shot, out_dir / f'stage2_{tag}.png')
            sim = identity.cosine(identity.embedding(image(shot)), emb_t) or 0.0
            print(f'[Stage 2] {tag}: SFace_cos={sim:.4f}', flush=True)
            ov_results.append((tag, mode, opac, ov_png, ap_ov, out_dir / f'stage2_{tag}.png', sim))

        chosen = max(ov_results, key=lambda x: x[6])
        card_b, rel_b, mae_b = _save_and_verify(
            'v2_card_overlay', tpl_name, best_s, z_best, best_ab, chosen[4], chosen[3], chosen[1], out_dir
        )
        print(f'[Card B] Overlay ({chosen[0]}) exported & reloaded MAE={mae_b:.4f}', flush=True)

    # Quantitative comparison + pixel-aligned half-split check
    f_t = dense_features(target_rgb)
    f_open = dense_features(image(out_dir / 'stage15_open.png'))
    f_a = dense_features(image(rel_a))
    f_b = dense_features(image(rel_b))
    c_t, _, _ = analyze(target_rgb)
    c_a, _, _ = analyze(image(rel_a))
    c_b, _, _ = analyze(image(rel_b))
    vt, va, vb = predict(c_t), predict(c_a), predict(c_b)
    sim_open = identity.similarity(target_rgb, image(out_dir / 'stage15_open.png')) or 0.0
    sim_a = identity.similarity(target_rgb, image(rel_a)) or 0.0
    sim_b = identity.similarity(target_rgb, image(rel_b)) or 0.0
    print('\n=== Quantitative Comparison (40-dim + SFace Identity) ===')
    print(f'SFace Cosine Sim:      Open={sim_open:.4f}, Card A={sim_a:.4f}, Card B={sim_b:.4f}')
    print(f'Dense 40-dim error:    Open={dense_loss(f_open, f_t):.4f}, Card A={dense_loss(f_a, f_t):.4f}, Card B={dense_loss(f_b, f_t):.4f}')
    print(f'Upper/Lower lip ratio: target={f_t[23]:.3f}, Open={f_open[23]:.3f}, Card A={f_a[23]:.3f}, Card B={f_b[23]:.3f}')
    print(f'Chin below lip:        target={f_t[35]:.4f}, Open={f_open[35]:.4f}, Card B={f_b[35]:.4f}')
    print(f'Jaw / Cheek:           target={f_t[37]:.4f}, Open={f_open[37]:.4f}, Card B={f_b[37]:.4f}')
    print(f'FDE 54-dim RMSE:       Card A={float(np.sqrt(np.mean((va[:54]-vt[:54])**2))):.4f}, Card B={float(np.sqrt(np.mean((vb[:54]-vt[:54])**2))):.4f}')

    # Save IPD-aligned half-split check
    at = _align_ipd(target_rgb)
    split_tiles = [('Target Photo', at)]
    for lbl, img_p in [
        ('Half: Open 3D (h1)', out_dir / 'stage15_open.png'),
        ('Half: Pure 3D + Hair', rel_a),
        ('Half: Over 55% (matte)', out_dir / 'stage2_over_55_nobrow.png'),
        ('Half: Over 65% (matte)', out_dir / 'stage2_over_65_nobrow.png'),
        ('Half: Over 75% (matte)', out_dir / 'stage2_over_75_nobrow.png'),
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

    if old_render_path and Path(old_render_path).exists():
        f_old = dense_features(image(old_render_path))
        c_old, _, _ = analyze(image(old_render_path))
        v_old = predict(c_old)
        sim_old = identity.similarity(target_rgb, image(old_render_path)) or 0.0
        print(f'OLD BrowEye: SFace_cos={sim_old:.4f}, dense_err={dense_loss(f_old, f_t):.4f}, lip_ratio={f_old[23]:.3f}, FDE_rmse={float(np.sqrt(np.mean((v_old[:54]-vt[:54])**2))):.4f}')

        cols = [
            ('Target Photo', out_dir / 'target.png'),
            ('Old (BrowEye)', Path(old_render_path)),
            ('V2 Pure 3D (h1)', rel_a),
            ('V2 Stage2 Overlay', rel_b),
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
        print('Saved comparison & half_split_check in:', out_dir, flush=True)

    return out_dir


def main():
    ap = argparse.ArgumentParser(description='HS2 FaceLab v2 全流程自动生成与对比验证')
    ap.add_argument('--photo', default=str(WORK / 'user_target.png'))
    ap.add_argument('--template', default=str(WORK / 'head1_base.png'))
    ap.add_argument('--out', default=None)
    ap.add_argument('--no-hair', action='store_true')
    ap.add_argument('--old', default=None)
    args = ap.parse_args()
    run_pipeline(args.photo, args.template, args.out, match_hair=not args.no_hair, old_render_path=args.old)


if __name__ == '__main__':
    main()
