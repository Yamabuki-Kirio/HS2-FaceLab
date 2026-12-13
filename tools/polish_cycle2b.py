"""Cycle 2b: Targeted polish from Cycle 2 state (brows, M-lip, eye catchlight, fine geometry & long straight hair)."""
import json
import shutil
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import cv2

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


def _score_str(target_rgb, cand_rgb):
    ds = identity.detailed_similarity(target_rgb, cand_rgb) or dict(sface=0.0, arcface=0.0, ensemble=0.0)
    reg = identity.regional_scores(target_rgb, cand_rgb) or dict(eyes=0.0, nose=0.0, mouth=0.0)
    return ds, reg


def main():
    st_path = WORK / 'cycle2' / 'state.json'
    st = json.loads(st_path.read_text(encoding='utf8'))
    out_dir = WORK / 'cycle2'
    target_rgb = image(st['target_path'])
    tpl_name = st['tpl_name']
    best_s = np.array(st['sliders'], dtype=np.float32)
    s0_vec = np.array(st['s0'], dtype=np.float32)
    best_ab = {k: np.array(v, dtype=np.float32) for k, v in st['abmx'].items()}
    z_best = np.array(st['z_best'], dtype=np.float32)
    ap_open = dict(st['ap_open'])
    hair_keys = {'hairBackId', 'hairFrontId', 'hairSideId', 'hairColor'}
    emb_t = identity.dual_embedding(target_rgb)

    with maker.session(tpl_name):
        face_overlay.set_overlay(None, 'under')
        face_overlay.set_overlay(None, 'over')
        ap_clean = {k: v for k, v in ap_open.items() if k not in hair_keys}
        ap_clean['hairFrontId'] = 0
        ap_clean['hairSideId'] = 0
        ap_cur = appearance.set_appear(ap_clean)
        time.sleep(0.55)
        face_v2.apply_face_abmx(best_ab)

        def eval_now(tag, s_val, ab_val, ap_val):
            appearance.set_appear({k: v for k, v in ap_val.items() if k not in hair_keys})
            face_v2.apply_face_abmx(ab_val)
            p = maker.render(tag, s_val, 0.18)
            rr = image(p)
            ds = identity.dual_similarity(identity.dual_embedding(rr), emb_t) or dict(sface=0.0, arcface=0.0, ensemble=0.0)
            rg = identity.regional_scores(target_rgb, rr) or dict(eyes=0.0, nose=0.0, mouth=0.0)
            reg_m = (rg['eyes'] + rg['nose'] + rg['mouth']) / 3.0
            try:
                gm = dense_loss(dense_features(rr), dense_features(target_rgb))
            except ValueError:
                gm = 1.5
            obj = float(ds['ensemble']) + 0.08 * reg_m - 0.08 * gm
            return obj, ds, rg

        best_obj, best_ds, best_rg = eval_now('c2b_init', best_s, best_ab, ap_cur)
        print(f'[2b Init] ens={best_ds["ensemble"]:.4f} arc={best_ds["arcface"]:.4f} sface={best_ds["sface"]:.4f}', flush=True)

        # 1. Targeted asset polish (brows, lips, iris, catchlight)
        changes = []
        bc = list(ap_cur['eyebrowColor'])
        lc = list(ap_cur['lipColor'])
        groups = [
            ('eyebrowId', [(str(v), dict(eyebrowId=v)) for v in [9, 0, 6, 11, 17]]),
            ('browAlpha', [(f'{a:.2f}', dict(eyebrowColor=[bc[0], bc[1], bc[2], a])) for a in [0.90, 0.96, 1.0]]),
            ('lipId', [(str(v), dict(lipId=v)) for v in [1, 4, 8, 2, 0]]),
            ('lipAlpha', [(f'{a:.2f}', dict(lipColor=[lc[0], lc[1], lc[2], a], lipGloss=g)) for a, g in [(0.45, 0.22), (0.56, 0.28), (0.68, 0.36)]]),
            ('pupilId', [(str(v), dict(pupilId=v)) for v in [2, 23, 25, 0]]),
            ('hlId', [(str(v), dict(hlId=v)) for v in [6, 7, 13, 44]]),
        ]
        for gname, cands in groups:
            picked = None
            for lbl, upd in cands:
                cand = dict(ap_cur)
                cand.update(upd)
                obj, ds, rg = eval_now(f'c2b_{gname}_{lbl.replace(".", "")}', best_s, best_ab, cand)
                if obj > best_obj + 0.0012:
                    best_obj, best_ds, best_rg = obj, ds, rg
                    ap_cur = cand
                    picked = f'{gname}={lbl}'
            if picked:
                changes.append(picked)
        print(f'[2b Assets] ens={best_ds["ensemble"]:.4f} arc={best_ds["arcface"]:.4f} sface={best_ds["sface"]:.4f} changes={changes}', flush=True)

        # 2. Second pass of fine slider + ABMX coordinate optimization (delta=0.06, 65 evals)
        ap_cur = appearance.set_appear({k: v for k, v in ap_cur.items() if k not in hair_keys})
        best_s, best_ab, z_best, id2_info = face_v2.optimize_identity_deep(
            target_rgb,
            best_s,
            best_ab,
            s0_vec,
            lambda idx, s, ab: (face_v2.apply_face_abmx(ab), maker.render(f'c2b_id_{idx}', s, 0.18))[1],
            max_evals=75,
            brow_fn=lambda zc, s, ab: (
                appearance.set_appear({'eyebrowLayout': [float(v) for v in zc[:4]], 'eyebrowTilt': float(zc[4])}),
                face_v2.apply_face_abmx(ab),
                maker.render('c2b_br', s, 0.18),
            )[2],
            z_init=z_best,
        )
        ap_cur['eyebrowLayout'] = [float(v) for v in z_best[:4]]
        ap_cur['eyebrowTilt'] = float(z_best[4])
        ap_open_new = appearance.set_appear({k: v for k, v in ap_cur.items() if k not in hair_keys})
        face_v2.apply_face_abmx(best_ab)

        open_shot = maker.render('c2b_open_final', best_s, 0.35)
        shutil.copyfile(open_shot, out_dir / 'pure3d_open.png')
        request('faceuv', 'c2b_open_final', 0, 0.5, 0, 19, 9)
        shutil.copyfile(WORK / 'c2b_open_final.fuv', out_dir / 'cycle2_base.fuv')
        open_ds, open_reg = _score_str(target_rgb, image(open_shot))
        print(f'[2b Open Final] sface={open_ds["sface"]:.4f} arc={open_ds["arcface"]:.4f} ens={open_ds["ensemble"]:.4f} '
              f'reg=[e:{open_reg["eyes"]:.3f} n:{open_reg["nose"]:.3f} m:{open_reg["mouth"]:.3f}]', flush=True)

        # 3. Hair comparison including B0 F56 S2 (long straight dark hair matching reference photo)
        hair_cands = [
            ('B0_F56_S2', dict(hairBackId=0, hairFrontId=56, hairSideId=2, hairColor=[0.04, 0.032, 0.03, 1.0])),
            ('B4_F56_S2', dict(hairBackId=4, hairFrontId=56, hairSideId=2, hairColor=[0.04, 0.032, 0.03, 1.0])),
            ('B0_F7_S2', dict(hairBackId=0, hairFrontId=7, hairSideId=2, hairColor=[0.04, 0.032, 0.03, 1.0])),
            ('B4_F57_S2', dict(hairBackId=4, hairFrontId=57, hairSideId=2, hairColor=[0.04, 0.032, 0.03, 1.0])),
        ]
        best_hair = None
        best_hs = -9.9
        for htag, hd in hair_cands:
            ap_h = dict(ap_open_new)
            ap_h.update(hd)
            appearance.set_appear(ap_h)
            time.sleep(0.55)
            face_v2.apply_face_abmx(best_ab)
            hs = maker.render(f'c2b_hair_{htag}', best_s, 0.35)
            shutil.copyfile(hs, out_dir / f'hair_{htag}.png')
            h_ds, h_reg = _score_str(target_rgb, image(hs))
            obj_h = h_ds['ensemble'] + 0.05 * ((h_reg['eyes'] + h_reg['nose'] + h_reg['mouth']) / 3.0)
            print(f'[2b Hair] {htag}: sface={h_ds["sface"]:.4f} arc={h_ds["arcface"]:.4f} ens={h_ds["ensemble"]:.4f}', flush=True)
            if obj_h > best_hs:
                best_hs = obj_h
                best_hair = (htag, hd)

        ap_hair = dict(ap_open_new)
        ap_hair.update(best_hair[1])
        from tools.run_cycle2 import _save_and_verify
        card_a, rel_a, mae_a = _save_and_verify('v2_cycle2_pure', tpl_name, best_s, z_best, best_ab, ap_hair, out_dir)
        shutil.copyfile(card_a, WORK / 'v2_cycle2_pure.png')
        shutil.copyfile(rel_a, out_dir / 'pure3d_hair.png')
        hair_ds, hair_reg = _score_str(target_rgb, image(rel_a))
        print(f'[Card A Polished] hair={best_hair[0]} MAE={mae_a:.4f} sface={hair_ds["sface"]:.4f} arc={hair_ds["arcface"]:.4f} ens={hair_ds["ensemble"]:.4f}', flush=True)

    # Update state.json & audit sheets
    st['sliders'] = best_s.tolist()
    st['abmx'] = {k: v.tolist() for k, v in best_ab.items()}
    st['z_best'] = z_best.tolist()
    st['ap_open'] = ap_open_new
    st['ap_hair'] = ap_hair
    st['metrics']['open_3d'] = dict(ds=open_ds, reg=open_reg, geom=dense_loss(dense_features(image(out_dir / 'pure3d_open.png')), dense_features(target_rgb)))
    st['metrics']['hair_3d'] = dict(ds=hair_ds, reg=hair_reg, hair=best_hair[0], mae=mae_a)
    st_path.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding='utf8')

    at = _align_ipd(target_rgb)
    prev_pure = WORK / 'v2_runs' / '20261214-025136' / 'v2_card_pure_reload.png'
    cols = [('Target Photo', at)]
    for name_lbl, p in [
        ('Prev Pure 3D', prev_pure if prev_pure.exists() else out_dir / 'stage1_bone.png'),
        ('Pre-DeepOpt', out_dir / 'before_opt.png'),
        ('Cycle2b Open 3D', out_dir / 'pure3d_open.png'),
        (f'Cycle2b + {best_hair[0]}', out_dir / 'pure3d_hair.png'),
    ]:
        rgb = image(p)
        ds, reg = _score_str(target_rgb, rgb)
        ar = _align_ipd(rgb)
        sp = at.copy()
        sp[:, 256:] = ar[:, 256:]
        cv2.line(sp, (256, 0), (256, 512), (0, 255, 255), 1)
        cols.append((f'{name_lbl} | E={ds["ensemble"]:.3f} A={ds["arcface"]:.3f} S={ds["sface"]:.3f} | r[{reg["eyes"]:.2f},{reg["nose"]:.2f},{reg["mouth"]:.2f}]', sp))

    sheet = Image.new('RGB', (512 * len(cols), 548), (21, 24, 29))
    dr = ImageDraw.Draw(sheet)
    for idx, (lbl, im) in enumerate(cols):
        sheet.paste(Image.fromarray(im), (idx * 512, 0))
        dr.text((idx * 512 + 8, 516), lbl, fill=(227, 232, 237))
    sheet.save(out_dir / 'cycle2_audit_sheet.png')

    imgs_al = [at, _align_ipd(image(out_dir / 'before_opt.png')), _align_ipd(image(out_dir / 'pure3d_open.png')), _align_ipd(image(out_dir / 'pure3d_hair.png'))]
    hdrs = ['Target', 'Pre-DeepOpt', 'Cycle2b Open 3D', f'Cycle2b + {best_hair[0]}']
    rois = [('Eyes+Brows', (115, 165, 397, 275)), ('Nose', (195, 225, 317, 345)), ('Mouth+Chin', (170, 325, 342, 465))]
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


if __name__ == '__main__':
    main()
