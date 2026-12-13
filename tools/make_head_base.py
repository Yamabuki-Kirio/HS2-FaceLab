"""Step 1 helper: create clean official head1_base.png and inspect head3, hair, and brow/lash swatches."""
import shutil
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'workspace'
sys.path.insert(0, str(ROOT))

from tools.cards import read, face, custom_parts, msgpack
from tools.client import request
from engine import maker
from engine.vision import image, analyze, detectors
from engine.fde import predict, decode_full, default_abmx
from engine.face_v2 import apply_face_abmx
from engine.appearance import set_appear

SCRATCH = WORK / 'swatches'
SCRATCH.mkdir(parents=True, exist_ok=True)


def make_patch_card(src_path, dst_path, updates):
    _, b = read(src_path)
    f = face(b)
    pack = lambda d: msgpack.packb(d, use_single_float=True, use_bin_type=True)
    before = pack(f)
    raw = src_path.read_bytes()
    if raw.count(before) != 1:
        raise ValueError(f'face block not unique in {src_path}')
    for k, v in updates.items():
        f[k] = v
    after = pack(f)
    if len(before) != len(after):
        raise ValueError(f'face length changed: {len(before)} -> {len(after)}')
    dst_path.write_bytes(raw.replace(before, after, 1))


def align_ipd(img, sz=512):
    lm = detectors()[1].process(img).multi_face_landmarks[0].landmark
    pts = np.array([(q.x * img.shape[1], q.y * img.shape[0]) for q in lm], dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(
        np.array([pts[468], pts[473]], np.float32),
        np.array([[196.0, 230.0], [316.0, 230.0]], np.float32),
    )
    return cv2.warpAffine(img, M, (sz, sz), flags=cv2.INTER_LINEAR, borderValue=(45, 45, 45))


def main():
    base_src = WORK / 'base.png'
    target_rgb = image(WORK / 'user_target.png')
    crop_t, _, _ = analyze(target_rgb)
    v_t = predict(crop_t)

    # Patch clean base.png -> temp head1 & head3 cards (all small ints fit 1-byte msgpack fixint)
    tmp_h1 = WORK / 'tmp_mk_h1.png'
    tmp_h3 = WORK / 'tmp_mk_h3.png'
    neutral59 = [0.5] * 54 + list(face(read(base_src)[1])['shapeValueFace'][54:])
    make_patch_card(base_src, tmp_h1, {
        'headId': 1, 'skinId': 14, 'detailId': 14, 'detailPower': 0.45,
        'moleId': 0, 'shapeValueFace': neutral59,
    })
    make_patch_card(base_src, tmp_h3, {
        'headId': 3, 'skinId': 30, 'detailId': 14, 'detailPower': 0.45,
        'moleId': 0, 'shapeValueFace': neutral59,
    })

    h1_out = WORK / 'head1_base.png'
    temp_shots = []
    try:
        with maker.session('base'):
            # Save official clean head1_base.png
            maker.load('tmp_mk_h1')
            apply_face_abmx(default_abmx())
            set_appear(dict(
                moleId=0, detailId=14, detailPower=0.45, skinId=14,
                eyeshadowId=0, cheekId=0, lipId=4, lipColor=[0.82, 0.45, 0.43, 0.45],
                pupilId=23, pupilColor=[0.20, 0.12, 0.08, 1.0],
                eyebrowId=6, eyebrowColor=[0.08, 0.06, 0.05, 0.95],
                eyelashesId=0, eyelashesColor=[0.04, 0.03, 0.03, 1.0],
                hlId=6, hlColor=[1.0, 1.0, 1.0, 0.95],
            ))
            x59 = np.array(neutral59, dtype=np.float32)
            shot = maker.render('tmp_mk_h1_cov', x59, 0.4)
            temp_shots.append(shot)
            if h1_out.exists():
                h1_out.unlink()
            request('save', 'head1_base', shot.stem)
            print('Saved clean official template:', h1_out)

            # Warm studio look common setup
            warm_ap = dict(
                moleId=0, detailId=14, detailPower=0.45,
                skinColor=[0.95, 0.84, 0.72, 1.0],
                eyeshadowId=0, cheekId=0,
                lipId=4, lipColor=[0.82, 0.46, 0.44, 0.52], lipGloss=0.45,
                pupilId=23, pupilColor=[0.20, 0.12, 0.08, 1.0],
                pupilW=0.73, pupilH=0.70, pupilY=0.50,
                blackId=0, blackColor=[0.04, 0.03, 0.03, 1.0], blackW=0.58, blackH=0.58,
                hlId=6, hlColor=[1.0, 1.0, 1.0, 0.96],
                whiteColor=[0.93, 0.93, 0.93, 1.0], whiteShadowScale=0.40,
                eyebrowId=6, eyebrowColor=[0.08, 0.06, 0.05, 0.95],
                eyelashesId=0, eyelashesColor=[0.04, 0.03, 0.03, 1.0],
                hairBackId=4, hairFrontId=4, hairSideId=2, hairColor=[0.07, 0.055, 0.05, 1.0],
            )

            # Render head1 + FDE s0, ab0
            s0_h1, ab0_h1 = decode_full(v_t, x59, bone_strength=0.85)
            apply_face_abmx(ab0_h1)
            set_appear(dict(warm_ap, skinId=14))
            p_h1 = maker.render('tmp_cmp_h1', s0_h1, 0.4)
            temp_shots.append(p_h1)
            im_h1 = image(p_h1)

            # Render head3 + FDE s0, ab0
            maker.load('tmp_mk_h3')
            s0_h3, ab0_h3 = decode_full(v_t, x59, bone_strength=0.85)
            apply_face_abmx(ab0_h3)
            set_appear(dict(warm_ap, skinId=30))
            p_h3 = maker.render('tmp_cmp_h3', s0_h3, 0.4)
            temp_shots.append(p_h3)
            im_h3 = image(p_h3)

            # Switch back to clean head1 + FDE for hair & brow swatches
            maker.load('head1_base')
            apply_face_abmx(ab0_h1)
            set_appear(dict(warm_ap, skinId=14))

            # Hair swatches: center-part / natural wispy straight front hair candidates
            hair_candidates = [
                ('B4 F4 S2 (M bangs)', 4, 4, 2),
                ('B4 F5 S2 (thinned)', 4, 5, 2),
                ('B4 F7 S2 (mid-part)', 4, 7, 2),
                ('B4 F56 S2 (soft part)', 4, 56, 2),
                ('B4 F57 S2 (nat M)', 4, 57, 2),
                ('B4 F59 S2 (part curl)', 4, 59, 2),
                ('B4 F63 S3 (M+part)', 4, 63, 3),
                ('B12 F57 S2 (med str)', 12, 57, 2),
            ]
            hair_imgs = []
            for idx, (lbl, hb, hf, hs) in enumerate(hair_candidates):
                set_appear(dict(hairBackId=hb, hairFrontId=hf, hairSideId=hs, hairColor=[0.07, 0.055, 0.05, 1.0]))
                p = maker.render(f'tmp_hair_{idx}', s0_h1, 0.35)
                temp_shots.append(p)
                hair_imgs.append((lbl, image(p)))

            # Brow & Lash swatches (front/side hair = 0 so 100% clear)
            set_appear(dict(hairBackId=4, hairFrontId=0, hairSideId=0))
            brow_candidates = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            lash_cycle = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]
            brow_imgs = []
            for idx, (bid, lid) in enumerate(zip(brow_candidates, lash_cycle)):
                set_appear(dict(eyebrowId=bid, eyelashesId=lid))
                p = maker.render(f'tmp_brow_{idx}', s0_h1, 0.3)
                temp_shots.append(p)
                brow_imgs.append((f'brow={bid} lash={lid}', image(p)))
    finally:
        for fp in [tmp_h1, tmp_h3] + temp_shots:
            fp.unlink(missing_ok=True)

    # Save head3_check.png
    at = align_ipd(target_rgb)
    a1 = align_ipd(im_h1)
    a3 = align_ipd(im_h3)
    s1 = at.copy(); s1[:, 256:] = a1[:, 256:]; cv2.line(s1, (256, 0), (256, 512), (0, 255, 255), 1)
    s3 = at.copy(); s3[:, 256:] = a3[:, 256:]; cv2.line(s3, (256, 0), (256, 512), (0, 255, 255), 1)
    grid = np.vstack([np.hstack([at, a1, a3]), np.hstack([at, s1, s3])])
    h3_out = Image.new('RGB', (3 * 512, 1024 + 34), (25, 25, 30))
    h3_out.paste(Image.fromarray(grid), (0, 0))
    d = ImageDraw.Draw(h3_out)
    for idx, lbl in enumerate(['Target Photo', 'headId=1 (s14, d14) + FDE', 'headId=3 (s30, d14) + FDE']):
        d.text((idx * 512 + 12, 1028), lbl, fill=(240, 240, 240))
    h3_out.save(SCRATCH / 'head3_check.png')

    # Save hair_swatches.png (2x4)
    hs = Image.new('RGB', (4 * 384, 2 * 412), (25, 25, 30))
    dh = ImageDraw.Draw(hs)
    for idx, (lbl, im) in enumerate(hair_imgs):
        r, c = divmod(idx, 4)
        hs.paste(Image.fromarray(im).resize((384, 384)), (c * 384, r * 412))
        dh.text((c * 384 + 8, r * 412 + 388), lbl, fill=(240, 240, 240))
    hs.save(SCRATCH / 'hair_swatches.png')

    # Save brow_lash_swatches.png (3x4 zoomed upper face!)
    bs = Image.new('RGB', (4 * 384, 3 * 340), (25, 25, 30))
    db = ImageDraw.Draw(bs)
    for idx, (lbl, im) in enumerate(brow_imgs):
        r, c = divmod(idx, 4)
        crop = Image.fromarray(im[130:400, 95:415]).resize((384, 312))
        bs.paste(crop, (c * 384, r * 340))
        db.text((c * 384 + 8, r * 340 + 316), lbl, fill=(240, 240, 240))
    bs.save(SCRATCH / 'brow_lash_swatches.png')
    print('All swatches saved cleanly to', SCRATCH)


if __name__ == '__main__':
    main()
