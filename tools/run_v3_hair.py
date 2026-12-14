"""V3 Stage B Verification: Head Proportion (headscale) + Local DB Hair Matching + Multi-Angle Reload."""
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
from engine import maker, face_v2, appearance, face_overlay, identity, hair_head
from engine.vision import image

ANGLES = [
    ('0° Front', 0.0, 0.0),
    ('+25° 3/4', 25.0, 0.0),
    ('-25° 3/4', -25.0, 0.0),
    ('+58° Profile', 58.0, -3.0),
]


def _save_and_verify_hair(name, tpl_name, sliders, z_arr, abmx, ap_dict, headscale, eye_under, out_dir):
    (WORK / (name + '.png')).unlink(missing_ok=True)
    ap_eff = dict(ap_dict)
    ap_eff['eyebrowLayout'] = [float(v) for v in z_arr[:4]]
    ap_eff['eyebrowTilt'] = float(z_arr[4])
    appearance.set_appear(ap_eff)
    time.sleep(0.55)
    face_v2.apply_face_abmx(abmx)
    request('headscale', f'{headscale[0]:.4f},{headscale[1]:.4f},{headscale[2]:.4f}')
    request('faceoverlay', 'clearall')
    if eye_under is not None:
        face_overlay.set_overlay(eye_under, mode='eyeunder')
    shot = maker.render(name + '_pre', sliders, 0.45)
    request('save', name, shot.stem)
    card = WORK / (name + '.png')

    # Clean reload check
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
    assert np.allclose(hs_rel, headscale, atol=1e-3, rtol=0), f'Reload headscale mismatch: {hs_rel} vs {headscale}'
    rel_shot = maker.capture(name + '_reload')
    im_pre = np.asarray(Image.open(shot).convert('RGB'), np.float32)
    im_rel = np.asarray(Image.open(rel_shot).convert('RGB'), np.float32)
    face_mae = float(np.abs(im_pre[225:385, 180:332] - im_rel[225:385, 180:332]).mean())
    assert face_mae < 2.2, f'Reload faceMAE too large: {face_mae:.3f}'
    shutil.copyfile(card, out_dir / (name + '.png'))
    shutil.copyfile(rel_shot, out_dir / (name + '_reload.png'))
    return out_dir / (name + '.png'), out_dir / (name + '_reload.png'), face_mae, hs_rel


def main():
    t0 = time.monotonic()
    out_dir = WORK / 'v3'
    st_a = json.loads((out_dir / 'stage_a_state.json').read_text(encoding='utf8'))
    db_path = ROOT / 'models' / 'hair_db.json'
    assert db_path.exists(), f'Missing {db_path}'

    target_rgb = image(st_a['target_path'])
    tpl_name = st_a['tpl_name']
    sliders = np.array(st_a['sliders'], dtype=np.float32)
    abmx = {k: np.array(v, dtype=np.float32) for k, v in st_a['abmx'].items()}
    z_best = np.array(st_a['z_best'], dtype=np.float32)
    ap_hair = dict(st_a['ap_hair'])
    eye_u = Path(st_a['eye_under']) if st_a.get('eye_under') else None

    with maker.session(tpl_name):
        request('faceoverlay', 'clearall')
        appearance.set_appear(ap_hair)
        time.sleep(0.55)
        face_v2.apply_face_abmx(abmx)
        maker.apply(sliders)
        if eye_u is not None:
            face_overlay.set_overlay(eye_u, mode='eyeunder')

        best_s, best_ab, best_ap_hair, headscale, info = hair_head.optimize_head_hair_live(
            target_rgb,
            sliders,
            abmx,
            ap_hair,
            eye_u,
            db_path,
            lambda tag, s, delay: maker.render(tag, s, delay),
            face_v2.apply_face_abmx,
            request,
            out_dir,
        )
        print(f'[V3 Hair] profile={info["profile"]}', flush=True)
        print(f'[V3 Hair] evals={info["evals"]} obj: {info["init_obj"]:.4f} -> {info["best_obj"]:.4f} | '
              f'ens: {info["init_ds"]["ensemble"]:.4f} -> {info["best_ds"]["ensemble"]:.4f} '
              f'arc: {info["init_ds"]["arcface"]:.4f} -> {info["best_ds"]["arcface"]:.4f}', flush=True)
        print(f'[V3 Hair] selected B={best_ap_hair["hairBackId"]} F={best_ap_hair["hairFrontId"]} '
              f'S={best_ap_hair["hairSideId"]} headscale={headscale} changes={info["changes"]}', flush=True)

        card_h, rel_h, face_mae, hs_rel = _save_and_verify_hair(
            'v3_hair_pure', tpl_name, best_s, z_best, best_ab, best_ap_hair, headscale, eye_u, out_dir
        )
        shutil.copyfile(rel_h, out_dir / 'v3_hair_full.png')
        shutil.copyfile(card_h, WORK / 'v3_hair_pure.png')

        # Multi-angle renders on reloaded Stage B card
        ang_imgs = []
        for idx, (lbl, yaw, pitch) in enumerate(ANGLES):
            p_a = maker.capture_angle(f'v3_hair_ang_{idx}', yaw=yaw, pitch=pitch)
            ang_imgs.append((lbl, Image.open(p_a).convert('RGB').resize((384, 384), Image.BICUBIC)))
        request('headscale', 'reset')
        request('faceoverlay', 'clearall')

    # Save visual audit sheet: Row 1 (Target | Stage A | Stage B Front | Info), Row 2 (0° | +25° | -25° | +58°)
    sheet = Image.new('RGB', (384 * 4, 384 * 2 + 68), (21, 24, 29))
    dr = ImageDraw.Draw(sheet)
    tgt_w = Image.fromarray(hair_head.align_to_hs2_frame(target_rgb, 512)[0]).resize((384, 384), Image.BICUBIC)
    row1 = [
        ('Target (Aligned)', tgt_w),
        (f'Stage A (Ens={info["init_ds"]["ensemble"]:.3f})', Image.open(out_dir / 'v3_eyes_full.png').convert('RGB').resize((384, 384), Image.BICUBIC)),
        (f'Stage B (Ens={info["best_ds"]["ensemble"]:.3f})', Image.open(out_dir / 'v3_hair_full.png').convert('RGB').resize((384, 384), Image.BICUBIC)),
    ]
    for idx, (lbl, im) in enumerate(row1):
        sheet.paste(im, (idx * 384, 0))
        dr.text((idx * 384 + 10, 388), lbl, fill=(227, 232, 237))
    dr.text((3 * 384 + 16, 28), f'Back={best_ap_hair["hairBackId"]} Front={best_ap_hair["hairFrontId"]} Side={best_ap_hair["hairSideId"]}', fill=(180, 220, 210))
    dr.text((3 * 384 + 16, 56), f'HeadScale={hs_rel}', fill=(200, 210, 220))
    dr.text((3 * 384 + 16, 84), f'Reload faceMAE={face_mae:.4f}', fill=(200, 210, 220))
    dr.text((3 * 384 + 16, 112), f'Smooth={best_ap_hair.get("hairSmoothness")} Met={best_ap_hair.get("hairMetallic")}', fill=(200, 210, 220))
    for idx, (lbl, im) in enumerate(ang_imgs):
        sheet.paste(im, (idx * 384, 418))
        dr.text((idx * 384 + 10, 418 + 388), lbl, fill=(227, 232, 237))
    sheet.save(out_dir / 'hair_audit_sheet.png')

    st_b = dict(
        target_path=st_a['target_path'],
        template_path=st_a['template_path'],
        tpl_name=tpl_name,
        sliders=best_s.tolist(),
        s0=st_a['s0'],
        abmx={k: v.tolist() for k, v in best_ab.items()},
        z_best=z_best.tolist(),
        ap_open=st_a['ap_open'],
        ap_hair=best_ap_hair,
        headscale=headscale,
        eye_under=str(eye_u) if eye_u else None,
        info=info,
        card_a_v3_hair=str(card_h),
        reload_face_mae=face_mae,
        elapsed_sec=round(time.monotonic() - t0, 1),
    )
    (out_dir / 'stage_b_state.json').write_text(json.dumps(st_b, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'[Stage B Done] Total={time.monotonic()-t0:.1f}s faceMAE={face_mae:.4f} -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
