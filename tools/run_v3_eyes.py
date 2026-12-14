"""V3 Stage A Verification: Photoreal EyeUnder/EyeOver + Ocular Shape + Blink/Gaze Check."""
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
from tools.cards import read as read_card, face as card_face
from engine import maker, face_v2, appearance, face_overlay, identity, eye_studio
from engine.vision import image, detectors


def _align_ipd(img, sz=512):
    lm = detectors()[1].process(img).multi_face_landmarks[0].landmark
    pts = np.array([(q.x * img.shape[1], q.y * img.shape[0]) for q in lm], dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(
        np.array([pts[468], pts[473]], np.float32),
        np.array([[196.0, 230.0], [316.0, 230.0]], np.float32),
    )
    return cv2.warpAffine(img, M, (sz, sz), flags=cv2.INTER_LINEAR, borderValue=(36, 38, 42))


def _save_and_verify_eyes(name, tpl_name, sliders, z_arr, abmx, ap_dict, eye_u, eye_o, out_dir):
    (WORK / (name + '.png')).unlink(missing_ok=True)
    ap_eff = dict(ap_dict)
    ap_eff['eyebrowLayout'] = [float(v) for v in z_arr[:4]]
    ap_eff['eyebrowTilt'] = float(z_arr[4])
    appearance.set_appear(ap_eff)
    time.sleep(0.55)
    face_v2.apply_face_abmx(abmx)
    request('faceoverlay', 'clearall')
    if eye_u is not None:
        face_overlay.set_overlay(eye_u, mode='eyeunder')
    if eye_o is not None:
        face_overlay.set_overlay(eye_o, mode='eyeover')
    shot = maker.render(name + '_pre', sliders, 0.45)
    request('save', name, shot.stem)
    card = WORK / (name + '.png')

    # Full clean reload from template -> saved card
    request('faceoverlay', 'clearall')
    request('eyesstate', 'reset')
    maker.load(tpl_name)
    s_rel = maker.load(name)
    request('eyesstate', 'reset')
    time.sleep(0.75)
    ab_rel = face_v2.read_face_abmx()
    ex_rel = maker.extras()
    assert np.allclose(s_rel, sliders, atol=1e-6, rtol=0), 'Reload slider mismatch'
    assert np.allclose(ex_rel[:5], z_arr[:5], atol=1e-5, rtol=0), 'Reload brow mismatch'
    for k in abmx:
        assert np.allclose(ab_rel[k], abmx[k], atol=1e-5, rtol=0), f'Reload ABMX mismatch: {k}'
    rel_shot = maker.capture(name + '_reload')
    im_pre = np.asarray(Image.open(shot).convert('RGB'), np.float32)
    im_rel = np.asarray(Image.open(rel_shot).convert('RGB'), np.float32)
    # Check both full face ROI and tight eye ROI reload consistency
    face_mae = float(np.abs(im_pre[225:385, 180:332] - im_rel[225:385, 180:332]).mean())
    eye_mae = float(np.abs(im_pre[220:268, 185:327] - im_rel[220:268, 185:327]).mean())
    assert face_mae < 2.0 and eye_mae < 2.5, f'Reload MAE too large: face={face_mae:.3f}, eye={eye_mae:.3f}'
    shutil.copyfile(card, out_dir / (name + '.png'))
    shutil.copyfile(rel_shot, out_dir / (name + '_reload.png'))
    return out_dir / (name + '.png'), out_dir / (name + '_reload.png'), face_mae, eye_mae


def main():
    t0 = time.monotonic()
    st2 = json.loads((WORK / 'cycle2' / 'state.json').read_text(encoding='utf8'))
    out_dir = WORK / 'v3'
    out_dir.mkdir(parents=True, exist_ok=True)

    target_rgb = image(st2['target_path'])
    tpl_name = st2['tpl_name']
    sliders = np.array(st2['sliders'], dtype=np.float32)
    s0_vec = np.array(st2['s0'], dtype=np.float32)
    abmx = {k: np.array(v, dtype=np.float32) for k, v in st2['abmx'].items()}
    z_best = np.array(st2['z_best'], dtype=np.float32)
    ap_open = dict(st2['ap_open'])
    ap_open['eyebrowLayout'] = [float(v) for v in z_best[:4]]
    ap_open['eyebrowTilt'] = float(z_best[4])
    ap_hair = dict(st2['ap_hair'])
    ap_hair['eyebrowLayout'] = [float(v) for v in z_best[:4]]
    ap_hair['eyebrowTilt'] = float(z_best[4])
    hair_keys = {'hairBackId', 'hairFrontId', 'hairSideId', 'hairColor'}

    with maker.session(tpl_name):
        # Capture fresh same-session V2 full hair-on baseline first for apples-to-apples comparison
        request('faceoverlay', 'clearall')
        appearance.set_appear(ap_hair)
        time.sleep(0.55)
        face_v2.apply_face_abmx(abmx)
        v2_live_shot = maker.render('v2_eyes_live_ref', sliders, 0.35)
        shutil.copyfile(v2_live_shot, out_dir / 'v2_eyes_live_ref.png')

        request('faceoverlay', 'clearall')
        appearance.set_appear(ap_open)
        time.sleep(0.55)
        face_v2.apply_face_abmx(abmx)
        maker.apply(sliders)

        # Closed-loop exposure calibration: keep bare 3D cheek RGB in non-clipped [208..232] range
        ap_open, exp_diag = appearance.calibrate_skin_exposure(
            target_rgb,
            ap_open,
            lambda tag: maker.render(tag, sliders, 0.18),
        )
        print(f'[V3 Exposure] {exp_diag}', flush=True)

        # Anchor eye-group sliders [19:32] between Cycle2b and V2_B (if present) using live eye_focus_score
        v2_ov_card = WORK / 'v2_card_overlay.png'
        if v2_ov_card.exists():
            _, b_v2ov = read_card(v2_ov_card)
            sv_v2 = np.array(card_face(b_v2ov)['shapeValueFace'], dtype=np.float32)
            sliders_v2eye = sliders.copy()
            sliders_v2eye[19:32] = sv_v2[19:32]
            if float(np.abs(sliders_v2eye[19:32] - sliders[19:32]).max()) > 1e-3:
                ep_a = eye_studio.extract_eye_profile(target_rgb)
                emb_a = identity.dual_embedding(target_rgb)
                ap_chk = dict(ap_open, **{k: ap_hair[k] for k in hair_keys if k in ap_hair})
                appearance.set_appear(ap_chk)
                time.sleep(0.45)
                face_v2.apply_face_abmx(abmx)
                o_cur, ds_cur, er_cur = eye_studio.eye_focus_score(target_rgb, image(maker.render('v3_anc_cur', sliders, 0.20)), ep_a, emb_a)
                o_v2e, ds_v2e, er_v2e = eye_studio.eye_focus_score(target_rgb, image(maker.render('v3_anc_v2e', sliders_v2eye, 0.20)), ep_a, emb_a)
                adopted = o_v2e > o_cur
                print(f'[V3 EyeAnchor] cur={o_cur:.4f}(reg={er_cur:.3f},ens={ds_cur["ensemble"]:.4f}) vs v2eye={o_v2e:.4f}(reg={er_v2e:.3f},ens={ds_v2e["ensemble"]:.4f}) -> adopted_v2eye={adopted}', flush=True)
                if adopted:
                    sliders = sliders_v2eye
                appearance.set_appear({k: v for k, v in ap_open.items() if k not in hair_keys})
                time.sleep(0.35)

        best_s, best_ab, best_ap_open, eye_u, eye_o, info = eye_studio.optimize_eyes_live(
            target_rgb,
            sliders,
            abmx,
            ap_open,
            s0_vec,
            lambda tag, s, delay: maker.render(tag, s, delay),
            face_v2.apply_face_abmx,
            out_dir,
            eval_hair_ap=ap_hair,
            freeze_bones=True,
            refine_eyelids=True,
        )
        print(f'[V3 Eyes] profile={info["profile"]}', flush=True)
        print(f'[V3 Eyes] evals={info["evals"]} eye_obj: {info["init_obj"]:.4f} -> {info["best_obj"]:.4f} | '
              f'eye_reg: {info["init_eye_reg"]:.3f} -> {info["best_eye_reg"]:.3f} | '
              f'ens: {info["init_ds"]["ensemble"]:.4f} -> {info["best_ds"]["ensemble"]:.4f}', flush=True)
        print(f'[V3 Eyes] changes={info["changes"]}', flush=True)

        # Save open-face V3 eyes render
        request('faceoverlay', 'clearall')
        if eye_u is not None:
            face_overlay.set_overlay(eye_u, 'eyeunder')
        if eye_o is not None:
            face_overlay.set_overlay(eye_o, 'eyeover')
        appearance.set_appear({k: v for k, v in best_ap_open.items() if k not in hair_keys})
        face_v2.apply_face_abmx(best_ab)
        open_shot = maker.render('v3_eyes_open', best_s, 0.35)
        shutil.copyfile(open_shot, out_dir / 'v3_eyes_open.png')

        # Apply Cycle 2b winning hair + export & verify card reload with EyeUnder + EyeOver
        ap_v3_hair = {**best_ap_open, **{k: ap_hair[k] for k in hair_keys}}
        card_e, rel_e, face_mae, eye_mae = _save_and_verify_eyes(
            'v3_eyes_pure', tpl_name, best_s, z_best, best_ab, ap_v3_hair, eye_u, eye_o, out_dir
        )
        shutil.copyfile(rel_e, out_dir / 'v3_eyes_full.png')
        shutil.copyfile(card_e, WORK / 'v3_eyes_pure.png')

        # Dynamic naturalness verification (blink 100%, 50%, 0%, gaze right/left) while reloaded card is active
        maker.load('v3_eyes_pure')
        dyn_cases = [
            ('Open 100%', '1.0', '0'),
            ('Half Blink 50%', '0.5', '0'),
            ('Closed 0%', '0.0', '0'),
            ('Gaze Right', '1.0', '28'),
            ('Gaze Left', '1.0', '-28'),
        ]
        dyn_imgs = []
        for idx, (lbl, op_s, yaw_s) in enumerate(dyn_cases):
            request('eyesstate', op_s, yaw_s)
            time.sleep(0.20)
            p_d = maker.capture(f'v3_dyn_{idx}')
            im_d = np.asarray(Image.open(p_d).convert('RGB'))
            # Crop upper face (eyes + brows) 2x
            crop = Image.fromarray(im_d[185:305, 130:382]).resize((340, 162), Image.BICUBIC)
            dyn_imgs.append((lbl, crop))
        request('eyesstate', 'reset')
        request('faceoverlay', 'clearall')

    # Save dynamic sheet
    dsheet = Image.new('RGB', (340 * len(dyn_imgs), 196), (21, 24, 29))
    ddr = ImageDraw.Draw(dsheet)
    for idx, (lbl, cim) in enumerate(dyn_imgs):
        dsheet.paste(cim, (idx * 340, 0))
        ddr.text((idx * 340 + 10, 168), lbl, fill=(227, 232, 237))
    dsheet.save(out_dir / 'eyes_dynamic_check.png')

    # Score full hair-on V2 (same-session live ref) vs V3
    v2_full_rgb = image(out_dir / 'v2_eyes_live_ref.png')
    v3_full_rgb = image(out_dir / 'v3_eyes_full.png')
    ds_v2 = identity.detailed_similarity(target_rgb, v2_full_rgb)
    ds_v3 = identity.detailed_similarity(target_rgb, v3_full_rgb)
    rg_v2 = identity.regional_scores(target_rgb, v2_full_rgb)
    rg_v3 = identity.regional_scores(target_rgb, v3_full_rgb)
    print(f'[Full Hair-On] V2: Ens={ds_v2["ensemble"]:.4f} Arc={ds_v2["arcface"]:.4f} EyeReg={rg_v2["eyes"]:.3f}')
    print(f'[Full Hair-On] V3: Ens={ds_v3["ensemble"]:.4f} Arc={ds_v3["arcface"]:.4f} EyeReg={rg_v3["eyes"]:.3f} | '
          f'faceMAE={face_mae:.4f} eyeMAE={eye_mae:.4f}', flush=True)

    # Save macro eyes audit sheet (Target | V2 Open | V3 Open | 50/50 Half Split | EyeOver Texture)
    at = _align_ipd(target_rgb)
    av2 = _align_ipd(image(st2['hs2_open_path']))
    av3 = _align_ipd(image(out_dir / 'v3_eyes_open.png'))
    asp = at.copy()
    asp[:, 256:] = av3[:, 256:]
    cv2.line(asp, (256, 0), (256, 512), (0, 255, 255), 1)

    crop_box = (118, 178, 394, 278)  # 276x100 eyes+brows
    cw, ch = 414, 150
    esheet = Image.new('RGB', (cw * 4, ch + 188), (21, 24, 29))
    edr = ImageDraw.Draw(esheet)
    panels = [
        ('Target Eyes', Image.fromarray(at[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]]).resize((cw - 8, ch - 8), Image.BICUBIC)),
        (f'V2 Open | E_reg={rg_v2["eyes"]:.3f}', Image.fromarray(av2[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]]).resize((cw - 8, ch - 8), Image.BICUBIC)),
        (f'V3 Eyes | E_reg={info["best_eye_reg"]:.3f}', Image.fromarray(av3[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]]).resize((cw - 8, ch - 8), Image.BICUBIC)),
        (f'50/50 Split | Hair+Eye Ens={ds_v3["ensemble"]:.3f}', Image.fromarray(asp[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]]).resize((cw - 8, ch - 8), Image.BICUBIC)),
    ]
    for idx, (lbl, cim) in enumerate(panels):
        esheet.paste(cim, (idx * cw + 4, 4))
        edr.text((idx * cw + 12, ch + 4), lbl, fill=(227, 232, 237))

    # Row 2: Iris textures + V2 vs V3 full-eye hair-on crops
    swatch = eye_o if eye_o is not None else (out_dir / 'v3_eye_over.png')
    if swatch is not None and Path(swatch).exists():
        im_eo = Image.open(swatch).convert('RGB').resize((140, 140), Image.BILINEAR)
        esheet.paste(im_eo, (12, ch + 34))
        edr.text((160, ch + 52), f'V3 EyeUnder Swatch (iris_mid={info["profile"]["iris_mid_rgb"]})', fill=(180, 220, 210))
        edr.text((160, ch + 74), f'Changes: {", ".join(info["changes"])}', fill=(200, 210, 220))
        edr.text((160, ch + 96), f'Reload faceMAE={face_mae:.4f} | eyeMAE={eye_mae:.4f}', fill=(200, 210, 220))
    av2_h = _align_ipd(v2_full_rgb)
    av3_h = _align_ipd(v3_full_rgb)
    esheet.paste(Image.fromarray(av2_h[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]]).resize((cw - 8, ch - 8), Image.BICUBIC), (cw * 2 + 4, ch + 32))
    esheet.paste(Image.fromarray(av3_h[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]]).resize((cw - 8, ch - 8), Image.BICUBIC), (cw * 3 + 4, ch + 32))
    esheet.save(out_dir / 'eyes_audit_sheet.png')

    # Save Stage A checkpoint
    st_a = dict(
        target_path=st2['target_path'],
        template_path=st2['template_path'],
        tpl_name=tpl_name,
        sliders=best_s.tolist(),
        s0=s0_vec.tolist(),
        abmx={k: v.tolist() for k, v in best_ab.items()},
        z_best=z_best.tolist(),
        ap_open=best_ap_open,
        ap_hair=ap_v3_hair,
        eye_under=str(eye_u) if eye_u else None,
        eye_over=str(eye_o) if eye_o else None,
        info=info,
        card_a_v3_eyes=str(card_e),
        full_metrics=dict(v2=ds_v2, v3=ds_v3, v2_reg=rg_v2, v3_reg=rg_v3, face_mae=face_mae, eye_mae=eye_mae),
        elapsed_sec=round(time.monotonic() - t0, 1),
    )
    (out_dir / 'stage_a_state.json').write_text(json.dumps(st_a, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'[Stage A Done] Total={time.monotonic() - t0:.1f}s -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
