"""V3 Stage C Verification: EyebrowUnder Decoupling + Regional Youthful Skin/Lip Overlay."""
import json
import shutil
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.client import WORK, request
from engine import maker, face_v2, appearance, face_overlay, identity, brow_studio, hair_head, v3_scoring
from engine.vision import image

ANGLES = [
    ('0° Front', 0.0, 0.0),
    ('+25° 3/4', 25.0, 0.0),
    ('-25° 3/4', -25.0, 0.0),
    ('+58° Profile', 58.0, -3.0),
]


def _save_and_verify_card(name, tpl_name, sliders, z_arr, abmx, ap_dict, headscale, eye_u, brow_u, face_ov, out_dir):
    (WORK / (name + '.png')).unlink(missing_ok=True)
    ap_eff = dict(ap_dict)
    ap_eff['eyebrowLayout'] = [float(v) for v in z_arr[:4]]
    ap_eff['eyebrowTilt'] = float(z_arr[4])
    appearance.set_appear(ap_eff)
    time.sleep(0.55)
    face_v2.apply_face_abmx(abmx)
    request('headscale', f'{headscale[0]:.4f},{headscale[1]:.4f},{headscale[2]:.4f}')
    request('faceoverlay', 'clearall')
    if eye_u is not None:
        face_overlay.set_overlay(eye_u, mode='eyeunder')
    if brow_u is not None:
        face_overlay.set_overlay(brow_u, mode='eyebrow')
    if face_ov is not None:
        face_overlay.set_overlay(face_ov, mode='over')
    shot = maker.render(name + '_pre', sliders, 0.45)
    request('save', name, shot.stem)
    card = WORK / (name + '.png')

    # Full clean reload check
    request('faceoverlay', 'clearall')
    request('headscale', 'reset')
    maker.load(tpl_name)
    s_rel = maker.load(name)
    time.sleep(0.55)
    ab_rel = face_v2.read_face_abmx()
    hs_rel = [float(x) for x in request('headscale').split(',')]
    assert np.allclose(s_rel, sliders, atol=1e-6, rtol=0), 'Reload slider mismatch'
    for k in abmx:
        assert np.allclose(ab_rel[k], abmx[k], atol=1e-5, rtol=0), f'Reload ABMX mismatch: {k}'
    assert np.allclose(hs_rel, headscale, atol=1e-3, rtol=0), 'Reload headscale mismatch'
    rel_shot = maker.capture(name + '_reload')
    im_pre = np.asarray(Image.open(shot).convert('RGB'), np.float32)
    im_rel = np.asarray(Image.open(rel_shot).convert('RGB'), np.float32)
    face_mae = float(np.abs(im_pre[225:385, 180:332] - im_rel[225:385, 180:332]).mean())
    assert face_mae < 2.2, f'Reload faceMAE too large: {face_mae:.3f}'
    shutil.copyfile(card, out_dir / (name + '.png'))
    shutil.copyfile(rel_shot, out_dir / (name + '_reload.png'))
    return out_dir / (name + '.png'), out_dir / (name + '_reload.png'), face_mae


def main():
    t0 = time.monotonic()
    out_dir = WORK / 'v3'
    st_b = json.loads((out_dir / 'stage_b_state.json').read_text(encoding='utf8'))
    target_rgb = image(st_b['target_path'])
    tpl_name = st_b['tpl_name']
    sliders = np.array(st_b['sliders'], dtype=np.float32)
    abmx = {k: np.array(v, dtype=np.float32) for k, v in st_b['abmx'].items()}
    z_best = np.array(st_b['z_best'], dtype=np.float32)
    ap_hair = dict(st_b['ap_hair'])
    headscale = list(st_b['headscale'])
    eye_u = Path(st_b['eye_under']) if st_b.get('eye_under') else None
    hair_prof = hair_head.extract_head_hair_profile(target_rgb)

    hair_keys = {'hairBackId', 'hairFrontId', 'hairSideId', 'hairColor', 'hairSmoothness', 'hairMetallic', 'hairSpecular',
                 'hairFrontPos', 'hairFrontRot', 'hairSidePos', 'hairSideRot'}

    with maker.session(tpl_name):
        # Step 1: Decoupled EyebrowUnder optimization with clean forehead (bangs temporarily cleared so brow strokes are clear)
        request('faceoverlay', 'clearall')
        ap_open_brows = dict(ap_hair, hairFrontId=0, hairSideId=0)
        appearance.set_appear(ap_open_brows)
        time.sleep(0.55)
        face_v2.apply_face_abmx(abmx)
        request('headscale', f'{headscale[0]:.4f},{headscale[1]:.4f},{headscale[2]:.4f}')
        if eye_u is not None:
            face_overlay.set_overlay(eye_u, mode='eyeunder')

        best_ap_brow, z_best, brow_u, brow_info = brow_studio.optimize_eyebrows_live(
            target_rgb,
            ap_open_brows,
            z_best,
            abmx,
            sliders,
            lambda tag, s, delay: maker.render(tag, s, delay),
            face_v2.apply_face_abmx,
            out_dir,
        )
        # Merge brow result onto hair
        ap_v3_base = dict(best_ap_brow)
        for hk in hair_keys:
            if hk in ap_hair:
                ap_v3_base[hk] = ap_hair[hk]
        ap_v3_base['eyebrowLayout'] = [float(v) for v in z_best[:4]]
        ap_v3_base['eyebrowTilt'] = float(z_best[4])
        print(f'[V3 Brows] obj: {brow_info["init_obj"]:.4f} -> {brow_info["best_obj"]:.4f} | '
              f'brow_reg: {brow_info["init_brow_reg"]:.3f} -> {brow_info["best_brow_reg"]:.3f} | changes={brow_info["changes"]}', flush=True)

        # Capture unobstructed open base + BakeMesh UV with headscale=reset (prevents FaceUv double-scaling!)
        request('faceoverlay', 'clearall')
        request('headscale', 'reset')
        appearance.set_appear(dict(ap_v3_base, hairFrontId=0, hairSideId=0))
        time.sleep(0.55)
        face_v2.apply_face_abmx(abmx)
        if eye_u is not None:
            face_overlay.set_overlay(eye_u, mode='eyeunder')
        if brow_u is not None:
            face_overlay.set_overlay(brow_u, mode='eyebrow')
        hs2_open_p = maker.render('v3_c_open_base', sliders, 0.25)
        hs2_open_rgb = image(hs2_open_p)
        request('faceuv', hs2_open_p.stem, 0, 0.5, 0, 19, 9)
        fuv_p = WORK / (hs2_open_p.stem + '.fuv')
        lut = face_overlay.build_uv_remap(fuv_p, h=512, w=512, tex_size=1024)

        def _render_uv(ov_p, mode):
            face_overlay.set_overlay(ov_p, mode=mode)
            return maker.render('v3_c_uv_step', sliders, 0.16)

        # Step 2: Bake Regional Youthful Skin/Lip/Brow Overlays across crisp presets & score with hair ON
        # Each tuple: (tag, skin_op, eye_op, lip_op, shadow_lift, brow_op)
        presets = [
            ('decoupled_crisp', 0.78, 0.88, 0.80, 0.12, 0.0),
            ('harmonized_bal', 0.80, 0.88, 0.82, 0.14, 0.82),
            ('harmonized_rich', 0.85, 0.90, 0.86, 0.10, 0.88),
            ('youthful_soft', 0.74, 0.86, 0.78, 0.22, 0.78),
        ]
        built = []
        for ptag, sk_o, ey_o, lp_o, sh_l, br_o in presets:
            # Ensure clean open-face render loop without faceover stacked on previous preset
            face_overlay.set_overlay(None, mode='over')
            ov_out = out_dir / f'v3_face_over_{ptag}.png'
            _, binfo = face_overlay.build_regional_face_overlay(
                target_rgb, hs2_open_rgb, fuv_p, ov_out, _render_uv,
                skin_opacity=sk_o, eye_opacity=ey_o, lip_opacity=lp_o, shadow_lift=sh_l,
                exclude_brows=(br_o <= 0.15), brow_opacity=br_o, de_bang=True, iters=5, lut=lut,
            )
            built.append((ptag, sk_o, ey_o, lp_o, sh_l, br_o, ov_out, binfo))

        # Apply full hair & evaluate baseline + regional presets with V3 decomposed scoring
        face_overlay.set_overlay(None, mode='over')
        appearance.set_appear(ap_v3_base)
        time.sleep(0.55)
        face_v2.apply_face_abmx(abmx)
        request('headscale', f'{headscale[0]:.4f},{headscale[1]:.4f},{headscale[2]:.4f}')
        if eye_u is not None:
            face_overlay.set_overlay(eye_u, mode='eyeunder')
        if brow_u is not None:
            face_overlay.set_overlay(brow_u, mode='eyebrow')

        # Mild natural lipGloss calibration
        ap_v3_card_b = dict(ap_v3_base, lipGloss=0.30)
        appearance.set_appear({'lipGloss': 0.30})
        a_shot = maker.render('v3_c_pure_chk', sliders, 0.22)
        sc_a = v3_scoring.decomposed_scores(target_rgb, image(a_shot), hair_prof)
        print(f'[V3 Card A] scores={sc_a}', flush=True)

        best_choice = None
        cand_scores = []
        for ptag, sk_o, ey_o, lp_o, sh_l, br_o, ov_out, binfo in built:
            face_overlay.set_overlay(ov_out, mode='over')
            sh = maker.render(f'v3_c_ov_{ptag}', sliders, 0.22)
            sc = v3_scoring.decomposed_scores(target_rgb, image(sh), hair_prof)
            ok, why = v3_scoring.guardrail_accept(sc_a, sc, freeze_bones=True)
            print(f'[V3 Overlay {ptag}] rmse={binfo["rmse_hist"]} guardrail={ok}({why}) scores={sc}', flush=True)
            cand_scores.append((ptag, ov_out, sc, ok, dict(skin=sk_o, eye=ey_o, lip=lp_o, shadow_lift=sh_l, brow=br_o)))
            if ok and (best_choice is None or sc['overall'] > best_choice[2]['overall']):
                best_choice = cand_scores[-1]
        if best_choice is None:
            best_choice = max(cand_scores, key=lambda x: x[2]['overall'])

        chosen_tag, chosen_ov, chosen_sc, _, chosen_weights = best_choice

        # Neck Delta-E check: gently nudge skinColor brightness/warmth if jaw-neck mismatch > 4.0
        if chosen_sc['neck_delta_e'] > 4.0:
            sc_cur = list(ap_v3_card_b.get('skinColor', [0.89, 0.72, 0.60, 1.0]))
            for mult in (0.96, 1.04):
                try_sc = [round(float(np.clip(x * mult, 0.2, 0.98)), 4) for x in sc_cur[:3]] + [1.0]
                appearance.set_appear({'skinColor': try_sc})
                sh_n = maker.render(f'v3_c_neck_{int(mult*100)}', sliders, 0.18)
                sc_n = v3_scoring.decomposed_scores(target_rgb, image(sh_n), hair_prof)
                if sc_n['neck_delta_e'] < chosen_sc['neck_delta_e'] and sc_n['overall'] >= chosen_sc['overall'] - 0.004:
                    ap_v3_card_b['skinColor'] = try_sc
                    chosen_sc = sc_n

        # Export & full clean reload verification of Card A and Card B
        card_a, rel_a, mae_a = _save_and_verify_card(
            'v3_card_pure', tpl_name, sliders, z_best, abmx, ap_v3_base, headscale, eye_u, brow_u, None, out_dir
        )
        card_b, rel_b, mae_b = _save_and_verify_card(
            'v3_card_overlay', tpl_name, sliders, z_best, abmx, ap_v3_card_b, headscale, eye_u, brow_u, chosen_ov, out_dir
        )
        shutil.copyfile(card_a, WORK / 'v3_card_pure.png')
        shutil.copyfile(card_b, WORK / 'v3_card_overlay.png')

        # Multi-angle renders on reloaded Card B
        ang_imgs = []
        for idx, (lbl, yaw, pitch) in enumerate(ANGLES):
            p_a = maker.capture_angle(f'v3_c_ang_{idx}', yaw=yaw, pitch=pitch)
            ang_imgs.append((lbl, Image.open(p_a).convert('RGB').resize((384, 384), Image.BICUBIC)))
        request('headscale', 'reset')
        request('faceoverlay', 'clearall')

    # Save visual audit sheet (Row 1: Target | V2 Card B | V3 Card A | V3 Card B ; Row 2: Card B 0° | +25° | -25° | +58°)
    v2_b_path = WORK / 'v2_card_overlay_reload.png'
    v2_b_im = Image.open(v2_b_path).convert('RGB').resize((384, 384), Image.BICUBIC) if v2_b_path.exists() else Image.new('RGB', (384, 384))
    tgt_im = Image.fromarray(hair_head.align_to_hs2_frame(target_rgb, 512)[0]).resize((384, 384), Image.BICUBIC)
    va_im = Image.open(rel_a).convert('RGB').resize((384, 384), Image.BICUBIC)
    vb_im = Image.open(rel_b).convert('RGB').resize((384, 384), Image.BICUBIC)

    sheet = Image.new('RGB', (384 * 4, 384 * 2 + 68), (21, 24, 29))
    dr = ImageDraw.Draw(sheet)
    row1 = [
        ('Target (Aligned)', tgt_im),
        ('V2 Card B (Ref)', v2_b_im),
        (f'V3 Card A Pure (Ens={sc_a["ensemble"]:.3f} mae={mae_a:.2f})', va_im),
        (f'V3 Card B {chosen_tag} (Ens={chosen_sc["ensemble"]:.3f} dE={chosen_sc["neck_delta_e"]:.1f})', vb_im),
    ]
    for idx, (lbl, im) in enumerate(row1):
        sheet.paste(im, (idx * 384, 0))
        dr.text((idx * 384 + 8, 388), lbl, fill=(227, 232, 237))
    for idx, (lbl, im) in enumerate(ang_imgs):
        sheet.paste(im, (idx * 384, 418))
        dr.text((idx * 384 + 8, 418 + 388), f'Card B | {lbl}', fill=(227, 232, 237))
    sheet.save(out_dir / 'skin_brow_audit_sheet.png')

    st_c = dict(
        target_path=st_b['target_path'],
        template_path=st_b['template_path'],
        tpl_name=tpl_name,
        sliders=sliders.tolist(),
        s0=st_b['s0'],
        abmx={k: v.tolist() for k, v in abmx.items()},
        z_best=z_best.tolist(),
        ap_a=ap_v3_base,
        ap_b=ap_v3_card_b,
        headscale=headscale,
        eye_under=str(eye_u) if eye_u else None,
        brow_under=str(brow_u) if brow_u else None,
        face_over=str(chosen_ov),
        overlay_weights=chosen_weights,
        scores_a=sc_a,
        scores_b=chosen_sc,
        card_a=str(card_a),
        card_b=str(card_b),
        reload_mae_a=mae_a,
        reload_mae_b=mae_b,
        elapsed_sec=round(time.monotonic() - t0, 1),
    )
    (out_dir / 'stage_c_state.json').write_text(json.dumps(st_c, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'[Stage C Done] CardA Ens={sc_a["ensemble"]:.4f} MAE={mae_a:.3f} | CardB Ens={chosen_sc["ensemble"]:.4f} Arc={chosen_sc["arcface"]:.4f} NeckDE={chosen_sc["neck_delta_e"]:.2f} MAE={mae_b:.3f} ({time.monotonic()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
