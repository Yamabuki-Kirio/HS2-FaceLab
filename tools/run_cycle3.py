"""Cycle 3: Closed-Loop Render-to-Photo UV De-Lighting Benchmark & Visual Audit."""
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
from engine import maker, face_v2, appearance, face_overlay, identity
from engine.vision import image, detectors
from engine.face_metrics import dense_features, dense_loss


def _align_ipd(img, sz=512):
    lm = detectors()[1].process(img).multi_face_landmarks[0].landmark
    pts = np.array([(q.x * img.shape[1], q.y * img.shape[0]) for q in lm], dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(
        np.array([pts[468], pts[473]], np.float32),
        np.array([[196.0, 230.0], [316.0, 230.0]], np.float32),
    )
    return cv2.warpAffine(img, M, (sz, sz), flags=cv2.INTER_LINEAR, borderValue=(36, 38, 42))


def _score(target_rgb, cand_rgb):
    ds = identity.detailed_similarity(target_rgb, cand_rgb) or dict(sface=0.0, arcface=0.0, ensemble=0.0)
    reg = identity.regional_scores(target_rgb, cand_rgb) or dict(eyes=0.0, nose=0.0, mouth=0.0)
    return ds, reg


def _save_and_verify_overlay(name, tpl_name, sliders, z_arr, abmx, ap_dict, ov_png, ov_mode, out_dir):
    (WORK / (name + '.png')).unlink(missing_ok=True)
    ap_eff = dict(ap_dict)
    ap_eff['eyebrowLayout'] = [float(v) for v in z_arr[:4]]
    ap_eff['eyebrowTilt'] = float(z_arr[4])
    appearance.set_appear(ap_eff)
    time.sleep(0.55)
    face_v2.apply_face_abmx(abmx)
    face_overlay.set_overlay(None, mode='under')
    face_overlay.set_overlay(None, mode='over')
    face_overlay.set_overlay(ov_png, mode=ov_mode)
    shot = maker.render(name + '_pre', sliders, 0.40)
    request('save', name, shot.stem)
    card = WORK / (name + '.png')

    face_overlay.set_overlay(None, mode='under')
    face_overlay.set_overlay(None, mode='over')
    maker.load(tpl_name)
    s_rel = maker.load(name)
    ab_rel = face_v2.read_face_abmx()
    ex_rel = maker.extras()
    assert np.allclose(s_rel, sliders, atol=1e-6, rtol=0), 'Reload slider mismatch'
    assert np.allclose(ex_rel[:5], z_arr[:5], atol=1e-5, rtol=0), 'Reload brow mismatch'
    for k in abmx:
        assert np.allclose(ab_rel[k], abmx[k], atol=1e-5, rtol=0), f'Reload ABMX mismatch: {k}'
    rel_shot = maker.capture(name + '_reload')
    im_pre = np.asarray(Image.open(shot).convert('RGB'), np.float32)
    im_rel = np.asarray(Image.open(rel_shot).convert('RGB'), np.float32)
    face_mae = float(np.abs(im_pre[225:385, 180:332] - im_rel[225:385, 180:332]).mean())
    face_overlay.set_overlay(None, mode='under')
    face_overlay.set_overlay(None, mode='over')
    assert face_mae < 2.0, f'Reload face-ROI MAE too large: {face_mae:.3f}'
    out_card = out_dir / (name + '.png')
    shutil.copyfile(card, out_card)
    shutil.copyfile(rel_shot, out_dir / (name + '_reload.png'))
    return out_card, out_dir / (name + '_reload.png'), face_mae


def main():
    t0 = time.monotonic()
    st2 = json.loads((WORK / 'cycle2' / 'state.json').read_text(encoding='utf8'))
    out_dir = WORK / 'cycle3'
    out_dir.mkdir(parents=True, exist_ok=True)

    target_rgb = image(st2['target_path'])
    tpl_name = st2['tpl_name']
    sliders = np.array(st2['sliders'], dtype=np.float32)
    abmx = {k: np.array(v, dtype=np.float32) for k, v in st2['abmx'].items()}
    z_best = np.array(st2['z_best'], dtype=np.float32)
    ap_open = dict(st2['ap_open'])
    ap_hair = dict(st2['ap_hair'])
    fuv_path = Path(st2['fuv_path'])
    hs2_rgb = image(st2['hs2_open_path'])

    lut = face_overlay.build_uv_remap(fuv_path, h=512, w=512, tex_size=1024)
    print('[Cycle 3] Built UV LUT from', fuv_path.name, flush=True)

    hair_keys = {'hairBackId', 'hairFrontId', 'hairSideId', 'hairColor'}
    candidates = [
        ('cl_over_nobrow_75', 'over', 0.75, 'core', False, 0.22, None),
        ('cl_over_brow_78', 'over', 0.78, 'core', True, 0.12, 0.05),
        ('cl_over_brow_90', 'over', 0.90, 'core', True, 0.08, 0.03),
        ('cl_under_nobrow_82', 'under', 0.82, 'core', False, 0.22, None),
        ('cl_under_brow_85', 'under', 0.85, 'core', True, 0.12, 0.05),
    ]

    records = []
    with maker.session(tpl_name):
        face_overlay.set_overlay(None, 'under')
        face_overlay.set_overlay(None, 'over')
        appearance.set_appear(ap_open)
        time.sleep(0.55)
        face_v2.apply_face_abmx(abmx)
        maker.apply(sliders)

        # Solve closed-loop UV textures on open unobstructed forehead
        for tag, mode, opac, mstyle, inc_b, lip_scale, brow_alpha in candidates:
            ap_step = {k: v for k, v in ap_open.items() if k not in hair_keys}
            lc = list(ap_open['lipColor'])
            ap_step['lipColor'] = [lc[0], lc[1], lc[2], lc[3] * lip_scale]
            if inc_b and brow_alpha is not None:
                bc = list(ap_open['eyebrowColor'])
                ap_step['eyebrowColor'] = [bc[0], bc[1], bc[2], brow_alpha]
            appearance.set_appear(ap_step)

            ov_png = out_dir / f'uv_{tag}.png'
            render_idx = [0]

            def cl_render(png_p, md):
                render_idx[0] += 1
                face_overlay.set_overlay(None, 'under')
                face_overlay.set_overlay(None, 'over')
                face_overlay.set_overlay(png_p, mode=md)
                return maker.render(f'c3_{tag}_{render_idx[0]}', sliders, 0.22)

            _, rmse_hist, clean_w, _ = face_overlay.bake_face_overlay_closed_loop(
                target_rgb, hs2_rgb, fuv_path, ov_png, cl_render,
                mode=mode, opacity=opac, mask_style=mstyle, include_brows=inc_b,
                iters=3, tex_size=1024, skin_color=ap_open['skinColor'][:3], lut=lut,
            )
            print(f'[Closed-Loop Bake] {tag}: RMSE={rmse_hist}', flush=True)
            records.append(dict(
                tag=tag, mode=mode, opacity=opac, include_brows=inc_b,
                lip_scale=lip_scale, brow_alpha=brow_alpha,
                ov_png=ov_png, rmse_hist=rmse_hist, clean_warped=clean_w,
            ))

        # Apply Cycle 2 winning hair once & capture all 5 candidates with hair ON
        face_overlay.set_overlay(None, 'under')
        face_overlay.set_overlay(None, 'over')
        appearance.set_appear(ap_hair)
        time.sleep(0.55)
        face_v2.apply_face_abmx(abmx)

        for rec in records:
            ap_h_ov = {k: v for k, v in ap_hair.items() if k not in hair_keys}
            lc = list(ap_hair['lipColor'])
            ap_h_ov['lipColor'] = [lc[0], lc[1], lc[2], lc[3] * rec['lip_scale']]
            if rec['include_brows'] and rec['brow_alpha'] is not None:
                bc = list(ap_hair['eyebrowColor'])
                ap_h_ov['eyebrowColor'] = [bc[0], bc[1], bc[2], rec['brow_alpha']]
            appearance.set_appear(ap_h_ov)
            face_overlay.set_overlay(None, 'under')
            face_overlay.set_overlay(None, 'over')
            face_overlay.set_overlay(rec['ov_png'], mode=rec['mode'])
            shot = maker.render(f'c3_hair_{rec["tag"]}', sliders, 0.30)
            shot_out = out_dir / f'render_{rec["tag"]}.png'
            shutil.copyfile(shot, shot_out)
            ds, reg = _score(target_rgb, image(shot_out))
            rec['shot_path'] = shot_out
            rec['ds'] = ds
            rec['reg'] = reg
            rec['ap_ov'] = {**ap_hair, **ap_h_ov}
            print(f'[Hair-On Score] {rec["tag"]}: ens={ds["ensemble"]:.4f} arc={ds["arcface"]:.4f} sface={ds["sface"]:.4f} '
                  f'reg=[e:{reg["eyes"]:.3f} n:{reg["nose"]:.3f} m:{reg["mouth"]:.3f}]', flush=True)

        # Pick top winner by Ensemble
        winner = max(records, key=lambda r: r['ds']['ensemble'])
        card_b, rel_b, mae_b = _save_and_verify_overlay(
            'v2_cycle3_overlay', tpl_name, sliders, z_best, abmx,
            winner['ap_ov'], winner['ov_png'], winner['mode'], out_dir,
        )
        shutil.copyfile(card_b, WORK / 'v2_cycle3_overlay.png')
        w_ds, w_reg = _score(target_rgb, image(rel_b))
        w_geom = dense_loss(dense_features(image(rel_b)), dense_features(target_rgb))
        print(f'[Card B Exported] winner={winner["tag"]} MAE={mae_b:.4f} ens={w_ds["ensemble"]:.4f} '
              f'arc={w_ds["arcface"]:.4f} sface={w_ds["sface"]:.4f} geom={w_geom:.4f}', flush=True)

    # Save Cycle 3 checkpoint
    st3 = dict(
        target_path=st2['target_path'],
        tpl_name=tpl_name,
        winner=dict(
            tag=winner['tag'], mode=winner['mode'], opacity=winner['opacity'],
            include_brows=winner['include_brows'], ov_png=str(winner['ov_png']),
            ap_ov=winner['ap_ov'], card_b_path=str(card_b), card_b_reload_path=str(rel_b),
            mae=mae_b, rmse_hist=winner['rmse_hist'], ds=w_ds, reg=w_reg, geom=w_geom,
        ),
        candidates=[
            dict(tag=r['tag'], mode=r['mode'], opacity=r['opacity'], include_brows=r['include_brows'],
                 rmse_hist=r['rmse_hist'], ds=r['ds'], reg=r['reg'], shot_path=str(r['shot_path']), ov_png=str(r['ov_png']))
            for r in records
        ],
        elapsed_sec=round(time.monotonic() - t0, 1),
    )
    (out_dir / 'state.json').write_text(json.dumps(st3, ensure_ascii=False, indent=2), encoding='utf8')

    # Sheet 1: cycle3_audit_sheet.png
    at = _align_ipd(target_rgb)
    cols = [('Target Photo', at)]
    items_for_sheet = [('Pure 3D Card A', Path(st2['card_a_reload_path']), st2['metrics']['hair_3d']['ds'], st2['metrics']['hair_3d']['reg'], None)]
    for r in records:
        items_for_sheet.append((r['tag'], r['shot_path'], r['ds'], r['reg'], r['rmse_hist'][-1]))

    for lbl, p, ds, reg, rmse_last in items_for_sheet:
        ar = _align_ipd(image(p))
        sp = at.copy()
        sp[:, 256:] = ar[:, 256:]
        cv2.line(sp, (256, 0), (256, 512), (0, 255, 255), 1)
        rm = f' rm={rmse_last:.1f}' if rmse_last is not None else ''
        cols.append((f'{lbl} | E={ds["ensemble"]:.3f} A={ds["arcface"]:.3f} S={ds["sface"]:.3f} | r[{reg["eyes"]:.2f},{reg["nose"]:.2f},{reg["mouth"]:.2f}]{rm}', sp))

    sheet = Image.new('RGB', (512 * len(cols), 548), (21, 24, 29))
    dr = ImageDraw.Draw(sheet)
    for idx, (lbl, im) in enumerate(cols):
        sheet.paste(Image.fromarray(im), (idx * 512, 0))
        dr.text((idx * 512 + 8, 516), lbl, fill=(227, 232, 237))
    sheet.save(out_dir / 'cycle3_audit_sheet.png')

    # Sheet 2: cycle3_zoom_features.png (Target vs Old 65% Baseline vs Top 2 Cycle 3 Closed-Loop Winners)
    old_ov = WORK / 'v2_runs' / '20261214-025136' / 'v2_card_overlay_reload.png'
    sorted_recs = sorted(records, key=lambda r: r['ds']['ensemble'], reverse=True)
    top2 = sorted_recs[:2]
    z_srcs = [
        ('Target', at),
        ('Prev Over 65%' if old_ov.exists() else 'Cycle2 Pure 3D', _align_ipd(image(old_ov if old_ov.exists() else st2['card_a_reload_path']))),
        (top2[0]['tag'], _align_ipd(image(top2[0]['shot_path']))),
        (top2[1]['tag'], _align_ipd(image(top2[1]['shot_path']))),
    ]
    rois = [('Eyes+Brows', (115, 165, 397, 275)), ('Nose', (195, 225, 317, 345)), ('Mouth+Chin', (170, 325, 342, 465))]
    cw, ch = 360, 190
    zsheet = Image.new('RGB', (cw * len(z_srcs), 40 + ch * len(rois)), (21, 24, 29))
    zdr = ImageDraw.Draw(zsheet)
    for c_idx, (htxt, _) in enumerate(z_srcs):
        zdr.text((c_idx * cw + 14, 12), htxt, fill=(119, 228, 208))
    for r_idx, (rname, (x0, y0, x1, y1)) in enumerate(rois):
        for c_idx, (_, arr) in enumerate(z_srcs):
            crop = Image.fromarray(arr[y0:y1, x0:x1]).resize((cw - 12, ch - 24), Image.BICUBIC)
            zsheet.paste(crop, (c_idx * cw + 6, 40 + r_idx * ch))
        zdr.text((10, 40 + r_idx * ch + ch - 20), rname, fill=(200, 210, 220))
    zsheet.save(out_dir / 'cycle3_zoom_features.png')

    # Sheet 3: cycle3_uv_check.png (Clean hair-inpainted warp + UV of top over & top under)
    best_over = max([r for r in records if r['mode'] == 'over'], key=lambda r: r['ds']['ensemble'])
    best_under = max([r for r in records if r['mode'] == 'under'], key=lambda r: r['ds']['ensemble'])
    uv_tiles = [
        ('Clean Hair-Inpainted Warp', Image.fromarray(best_over['clean_warped'])),
        (f'UV {best_over["tag"]}', Image.open(best_over['ov_png']).convert('RGB').resize((512, 512), Image.BILINEAR)),
        (f'UV {best_under["tag"]}', Image.open(best_under['ov_png']).convert('RGB').resize((512, 512), Image.BILINEAR)),
    ]
    uvs = Image.new('RGB', (512 * len(uv_tiles), 548), (21, 24, 29))
    udr = ImageDraw.Draw(uvs)
    for idx, (lbl, im) in enumerate(uv_tiles):
        uvs.paste(im.resize((512, 512)), (idx * 512, 0))
        udr.text((idx * 512 + 12, 516), lbl, fill=(227, 232, 237))
    uvs.save(out_dir / 'cycle3_uv_check.png')
    print(f'[Cycle 3 Complete] Total={time.monotonic() - t0:.1f}s -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
