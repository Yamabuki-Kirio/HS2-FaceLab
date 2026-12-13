"""Cycle 1 Benchmark: evaluate Head/Skin/Detail, Modded Lashes/Pupils/HL/Lips, and Hair with SFace+ArcFace+40-dim."""
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'workspace'
SWATCH = WORK / 'swatches'
SWATCH.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from tools.cards import read, face
from tools.make_head_base import make_patch_card, align_ipd
from engine import maker, identity
from engine.vision import image, analyze
from engine.fde import predict, decode_full
from engine.face_metrics import dense_features, dense_loss
from engine.face_v2 import apply_face_abmx
from engine.appearance import set_appear


def _eval_cand(label, img_rgb, target_rgb, emb_t, f_t):
    ds = identity.detailed_similarity(target_rgb, img_rgb) or dict(sface=0.0, arcface=0.0, ensemble=0.0)
    reg = identity.regional_scores(target_rgb, img_rgb) or dict(eyes=0.0, nose=0.0, mouth=0.0)
    try:
        geom = dense_loss(dense_features(img_rgb), f_t)
    except ValueError:
        geom = 9.9
    print(f'  {label:<28} ens={ds["ensemble"]:.4f} (sf={ds["sface"]:.4f} arc={ds["arcface"]:.4f}) '
          f'geom={geom:.4f} reg=[e:{reg["eyes"]:.3f} n:{reg["nose"]:.3f} m:{reg["mouth"]:.3f}]', flush=True)
    return dict(label=label, rgb=img_rgb, **ds, geom=geom, reg=reg)


def _save_split_grid(target_rgb, results, out_path, cols=4, crop_box=None):
    at = align_ipd(target_rgb)
    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        at_show = cv2.resize(at[y0:y1, x0:x1], (384, 384), interpolation=cv2.INTER_AREA)
    else:
        at_show = cv2.resize(at, (384, 384), interpolation=cv2.INTER_AREA)
    tiles = [('Target Photo', at_show)]
    for r in results:
        ar = align_ipd(r['rgb'])
        if crop_box is not None:
            x0, y0, x1, y1 = crop_box
            ar_c = cv2.resize(ar[y0:y1, x0:x1], (384, 384), interpolation=cv2.INTER_AREA)
        else:
            ar_c = cv2.resize(ar, (384, 384), interpolation=cv2.INTER_AREA)
        sp = at_show.copy()
        sp[:, 192:] = ar_c[:, 192:]
        cv2.line(sp, (192, 0), (192, 384), (0, 255, 255), 1)
        lbl = f"{r['label']} e={r['ensemble']:.3f} g={r['geom']:.2f}"
        tiles.append((lbl, sp))

    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * 384, rows * 412), (22, 26, 32))
    dr = ImageDraw.Draw(sheet)
    for idx, (lbl, im) in enumerate(tiles):
        rr, cc = divmod(idx, cols)
        sheet.paste(Image.fromarray(im), (cc * 384, rr * 412))
        dr.text((cc * 384 + 6, rr * 412 + 388), lbl[:44], fill=(230, 236, 240))
    sheet.save(out_path)
    print('Saved swatch grid:', out_path, flush=True)


def _save_full_grid(results, out_path, cols=4, crop_box=None):
    tiles = []
    for r in results:
        im = r['rgb']
        if crop_box is not None:
            x0, y0, x1, y1 = crop_box
            im = im[y0:y1, x0:x1]
        im = cv2.resize(im, (384, 384), interpolation=cv2.INTER_AREA)
        lbl = f"{r['label']} | e={r['ensemble']:.3f} a={r['arcface']:.3f}"
        tiles.append((lbl, im))
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * 384, rows * 412), (22, 26, 32))
    dr = ImageDraw.Draw(sheet)
    for idx, (lbl, im) in enumerate(tiles):
        rr, cc = divmod(idx, cols)
        sheet.paste(Image.fromarray(im), (cc * 384, rr * 412))
        dr.text((cc * 384 + 6, rr * 412 + 388), lbl[:46], fill=(230, 236, 240))
    sheet.save(out_path)
    print('Saved full grid:', out_path, flush=True)


def main():
    t0 = time.monotonic()
    target_rgb = image(WORK / 'user_target.png')
    f_t = dense_features(target_rgb)
    emb_t = identity.embedding(target_rgb)
    crop_t, _, _ = analyze(target_rgb)
    v_t = predict(crop_t)

    base_src = WORK / 'base.png'
    neutral59 = [0.5] * 54 + list(face(read(base_src)[1])['shapeValueFace'][54:])
    tmp_cards = []
    tmp_shots = []
    for hid, def_skin in [(0, 0), (1, 14), (2, 20)]:
        tc = WORK / f'tmp_c1_h{hid}.png'
        make_patch_card(base_src, tc, {
            'headId': hid, 'skinId': def_skin, 'detailId': 14, 'detailPower': 0.20,
            'moleId': 0, 'shapeValueFace': neutral59,
        })
        tmp_cards.append(tc)

    # Common clean matte open-forehead look
    clean_ap = dict(
        skinGloss=0.16, skinMetallic=0.0, moleId=0,
        eyeshadowId=0, cheekId=0,
        skinColor=[0.96, 0.87, 0.72, 1.0],
        eyebrowId=9, eyebrowColor=[0.06, 0.045, 0.04, 0.98],
        eyelashesId=0, eyelashesColor=[0.02, 0.02, 0.02, 1.0],
        pupilId=23, pupilColor=[0.22, 0.14, 0.12, 1.0],
        pupilW=0.63, pupilH=0.61, pupilY=0.50,
        blackId=0, blackColor=[0.04, 0.03, 0.03, 1.0], blackW=0.58, blackH=0.58,
        hlId=6, hlColor=[1.0, 1.0, 1.0, 1.0],
        whiteColor=[0.96, 0.96, 0.96, 1.0], whiteShadowScale=0.24,
        lipId=4, lipColor=[0.74, 0.42, 0.41, 0.56], lipGloss=0.25,
        hairBackId=4, hairFrontId=0, hairSideId=0, hairColor=[0.04, 0.032, 0.03, 1.0],
    )

    try:
        with maker.session('head1_base'):
            # 1. Head + Skin + Detail Benchmark
            print('\n=== 1. Head + Skin + Detail Benchmark ===', flush=True)
            head_combos = [
                (0, 0, 0, 0.0), (0, 0, 14, 0.20), (0, 6, 14, 0.20),
                (1, 9, 0, 0.0), (1, 10, 14, 0.20), (1, 14, 0, 0.0), (1, 14, 14, 0.20), (1, 17, 14, 0.20),
                (2, 20, 0, 0.0), (2, 20, 14, 0.20), (2, 26, 14, 0.20),
            ]
            head_res = []
            loaded_h = None
            x59 = np.array(neutral59, dtype=np.float32)
            for idx, (hid, sid, did, dp) in enumerate(head_combos):
                if loaded_h != hid:
                    maker.load(f'tmp_c1_h{hid}')
                    loaded_h = hid
                s0, ab0 = decode_full(v_t, x59, bone_strength=0.85)
                apply_face_abmx(ab0)
                set_appear(dict(clean_ap, skinId=sid, detailId=did, detailPower=dp))
                p = maker.render(f'tmp_c1_head_{idx}', s0, 0.30)
                tmp_shots.append(p)
                r = _eval_cand(f'h{hid} s{sid} d{did}', image(p), target_rgb, emb_t, f_t)
                r.update(hid=hid, sid=sid, did=did, dp=dp)
                head_res.append(r)

            _save_split_grid(target_rgb, head_res, SWATCH / 'cycle1_heads.png', cols=4)
            best_h = max(head_res, key=lambda x: x['ensemble'])
            print(f'=> Best Head/Skin: {best_h["label"]} (ens={best_h["ensemble"]:.4f})', flush=True)

            # Switch to top-scoring head
            maker.load(f'tmp_c1_h{best_h["hid"]}')
            s0, ab0 = decode_full(v_t, x59, bone_strength=0.85)
            apply_face_abmx(ab0)
            best_ap = dict(clean_ap, skinId=best_h['sid'], detailId=best_h['did'], detailPower=best_h['dp'])
            set_appear(best_ap)

            # 2. Modded + Vanilla Eyelashes / Pupil / Highlight / Lip Benchmark
            print('\n=== 2. Eye (Lash/Pupil/HL) & Lip Asset Benchmark ===', flush=True)
            eye_lip_specs = [
                ('lash=0 (default)', dict(eyelashesId=0)),
                ('lash=3 (fine)', dict(eyelashesId=3)),
                ('lash=6 (soft)', dict(eyelashesId=6)),
                ('lash=Skinny1', dict(eyelashesId=100000486)),
                ('lash=Skinny2', dict(eyelashesId=100000487)),
                ('lash=SkinnyMasc1', dict(eyelashesId=100000489)),
                ('lash=Wispies1', dict(eyelashesId=100000504)),
                ('lash=WispiesShort', dict(eyelashesId=100000510)),
                ('pupil=0 hl=100000465', dict(eyelashesId=100000486, pupilId=0, hlId=100000465)),
                ('pupil=2 hl=100000467', dict(eyelashesId=100000486, pupilId=2, hlId=100000467)),
                ('pupil=23 hl=100000470', dict(eyelashesId=100000486, pupilId=23, hlId=100000470)),
                ('lip=0 matte', dict(eyelashesId=100000486, lipId=0, lipColor=[0.74, 0.42, 0.41, 0.48], lipGloss=0.22)),
                ('lip=1 soft', dict(eyelashesId=100000486, lipId=1, lipColor=[0.74, 0.42, 0.41, 0.52], lipGloss=0.25)),
                ('lip=4 M-lip', dict(eyelashesId=100000486, lipId=4, lipColor=[0.74, 0.42, 0.41, 0.52], lipGloss=0.25)),
                ('lip=8 thin', dict(eyelashesId=100000486, lipId=8, lipColor=[0.74, 0.42, 0.41, 0.52], lipGloss=0.22)),
            ]
            # Validate IDs exist in catalogs
            cat_items = {}
            for cno in (315, 317, 319, 322):
                lines = (WORK / f'catalog_{cno}.txt').read_text(encoding='utf8').splitlines()
                cat_items[cno] = {int(l.split('\t', 1)[0]) for l in lines if '\t' in l}

            el_res = []
            for idx, (lbl, upd) in enumerate(eye_lip_specs):
                if 'eyelashesId' in upd and upd['eyelashesId'] not in cat_items[315]:
                    continue
                if 'hlId' in upd and upd['hlId'] not in cat_items[319]:
                    continue
                if 'lipId' in upd and upd['lipId'] not in cat_items[322]:
                    continue
                set_appear(dict(best_ap, **upd))
                p = maker.render(f'tmp_c1_el_{idx}', s0, 0.25)
                tmp_shots.append(p)
                r = _eval_cand(lbl, image(p), target_rgb, emb_t, f_t)
                el_res.append(r)
            _save_full_grid(el_res, SWATCH / 'cycle1_eyes_lips.png', cols=4, crop_box=(105, 165, 407, 425))

            # 3. Modded + Vanilla Dark Hair Benchmark
            print('\n=== 3. Modded + Vanilla Hair Benchmark ===', flush=True)
            # Collect k161-YS and SF_Nikki IDs from catalog_301
            cat301 = {}
            for l in (WORK / 'catalog_301.txt').read_text(encoding='utf8').splitlines():
                if '\t' in l:
                    k, v = l.split('\t', 1)
                    cat301[int(k)] = v.strip()
            mod_f = [cid for cid, nm in sorted(cat301.items()) if cid >= 100]
            hair_specs = [
                ('B4 F4 S2 (M bangs)', 4, 4, 2),
                ('B4 F5 S2 (thinned)', 4, 5, 2),
                ('B4 F7 S2 (mid-part)', 4, 7, 2),
                ('B4 F56 S2 (soft part)', 4, 56, 2),
                ('B4 F57 S2 (nat M)', 4, 57, 2),
                ('B4 F63 S3 (M+part)', 4, 63, 3),
                ('B4 F64 S2 (side rough)', 4, 64, 2),
                ('B0 F56 S2 (long str)', 0, 56, 2),
                ('B12 F56 S2 (med str)', 12, 56, 2),
            ]
            # Sample 7 modded front hairs (spread across SF_Nikki & k161-YS)
            if mod_f:
                picks = [mod_f[i] for i in np.linspace(0, len(mod_f) - 1, min(7, len(mod_f)), dtype=int)]
                for cid in picks:
                    hair_specs.append((f'B4 F{cid} ({cat301[cid][:12]})', 4, cid, 2))

            h_res = []
            for idx, (lbl, hb, hf, hs) in enumerate(hair_specs):
                set_appear(dict(best_ap, hairBackId=hb, hairFrontId=hf, hairSideId=hs))
                time.sleep(0.45)
                p = maker.render(f'tmp_c1_hair_{idx}', s0, 0.25)
                tmp_shots.append(p)
                r = _eval_cand(lbl, image(p), target_rgb, emb_t, f_t)
                h_res.append(r)
            _save_full_grid(h_res, SWATCH / 'cycle1_hairs.png', cols=4)

    finally:
        for fp in tmp_cards + tmp_shots:
            fp.unlink(missing_ok=True)

    print(f'\nCycle 1 Benchmark finished in {time.monotonic() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
