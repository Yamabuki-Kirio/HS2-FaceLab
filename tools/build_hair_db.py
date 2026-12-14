"""V3 Stage B1: Scan all 252 local HS2 hair parts (300/301/302), filter broken/duplicates & extract geometry."""
import json
import math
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
from engine import maker, face_v2, appearance


def _parse_catalog(cat_no):
    path = WORK / f'catalog_{cat_no}.txt'
    items = []
    for line in path.read_text(encoding='utf8').splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split('\t', 1)
        items.append((int(parts[0]), parts[1] if len(parts) > 1 else ''))
    return items


def _make_contact_sheet(entries, out_path, cols=10, thumb_sz=140):
    if not entries:
        return
    rows = math.ceil(len(entries) / cols)
    sheet = Image.new('RGB', (cols * thumb_sz, rows * (thumb_sz + 20)), (20, 22, 26))
    dr = ImageDraw.Draw(sheet)
    for idx, ent in enumerate(entries):
        r, c = divmod(idx, cols)
        x0, y0 = c * thumb_sz, r * (thumb_sz + 20)
        tp = Path(ent['thumb'])
        if tp.exists():
            im = Image.open(tp).convert('RGB').resize((thumb_sz - 4, thumb_sz - 4), Image.BILINEAR)
            sheet.paste(im, (x0 + 2, y0 + 2))
        dr.text((x0 + 4, y0 + thumb_sz), f"{ent['id']} {ent['name'][:12]}", fill=(215, 222, 230))
    sheet.save(out_path, quality=88)


def _analyze_part(part_key, hid, name, img_path, base_rgb, canonical_refs):
    im = np.asarray(Image.open(img_path).convert('RGB'), dtype=np.float32)
    diff = np.abs(im - base_rgb).max(axis=2)
    mask = diff > 14.0
    area_ratio = float(mask.mean())

    # Check dark solid clipping/exploding block covering center eyes+nose box
    center_occ = float(mask[225:325, 210:302].mean())
    dark_ratio = float((im.mean(axis=2) < 12.0).mean())

    reason = None
    if hid == 0 and part_key in ('front', 'side'):
        reason = None  # ID 0 ("なし" / none) kept explicitly as bald/clean option
    elif hid == 22 and part_key == 'back':
        reason = None  # ID 22 ("ボウズ" / buzzcut) baseline kept explicitly
    else:
        if area_ratio < 0.0025:
            reason = f'empty(area={area_ratio:.4f})'
        elif center_occ > 0.58 or dark_ratio > 0.72:
            reason = f'broken(center={center_occ:.2f},dark={dark_ratio:.2f})'
        else:
            # Sideloader fallback / exact duplicate detector (ignore small 1px antialias noise)
            small = cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA)
            for prev_id, prev_small in canonical_refs:
                rmse = float(np.sqrt(np.mean((small - prev_small) ** 2)))
                if rmse < 1.85:
                    reason = f'dup_of_{prev_id}(rmse={rmse:.2f})'
                    break

    # Features on 512x512 face-aligned render
    forehead_l = float(mask[130:215, 175:229].mean())
    forehead_m = float(mask[130:215, 229:283].mean())
    forehead_r = float(mask[130:215, 283:337].mean())
    cheek_l = float(mask[215:355, 130:190].mean())
    cheek_r = float(mask[215:355, 322:382].mean())

    ys, xs = np.where(mask)
    crown_top_y = int(ys.min()) if len(ys) else 256
    bottom_y = int(ys.max()) if len(ys) else 256
    max_width = int(xs.max() - xs.min()) if len(xs) else 0
    sil32 = cv2.resize(mask.astype(np.uint8) * 255, (32, 32), interpolation=cv2.INTER_AREA)
    sil32_bin = (sil32 > 64).astype(np.uint8).tolist()

    return reason, dict(
        id=hid,
        part=part_key,
        name=name,
        area_ratio=round(area_ratio, 4),
        center_occ=round(center_occ, 4),
        forehead_occ=[round(forehead_l, 4), round(forehead_m, 4), round(forehead_r, 4)],
        cheek_wrap=[round(cheek_l, 4), round(cheek_r, 4)],
        crown_top_y=crown_top_y,
        bottom_y=bottom_y,
        max_width=max_width,
        silhouette_32=sil32_bin,
    )


def main():
    t0 = time.monotonic()
    st_a_path = WORK / 'v3' / 'stage_a_state.json'
    if st_a_path.exists():
        st = json.loads(st_a_path.read_text(encoding='utf8'))
    else:
        st = json.loads((WORK / 'cycle2' / 'state.json').read_text(encoding='utf8'))

    tpl_name = st['tpl_name']
    sliders = np.array(st['sliders'], dtype=np.float32)
    abmx = {k: np.array(v, dtype=np.float32) for k, v in st['abmx'].items()}
    ap_base = dict(st['ap_open'])
    ap_base.update(dict(
        hairBackId=22,
        hairFrontId=0,
        hairSideId=0,
        hairColor=[0.05, 0.04, 0.04, 1.0],
        hairSmoothness=0.35,
        hairMetallic=0.05,
        hairSpecular=[0.18, 0.16, 0.15, 1.0],
    ))

    db_dir = WORK / 'v3' / 'hair_db'
    db_dir.mkdir(parents=True, exist_ok=True)
    db_out = ROOT / 'models' / 'hair_db.json'
    db_out.parent.mkdir(parents=True, exist_ok=True)

    raw_cache_path = db_dir / 'raw_cache.json'
    raw_cache = json.loads(raw_cache_path.read_text(encoding='utf8')) if raw_cache_path.exists() else {}

    cats = [
        ('back', 300, 'hairBackId', dict(hairFrontId=0, hairSideId=0)),
        ('front', 301, 'hairFrontId', dict(hairBackId=22, hairSideId=0)),
        ('side', 302, 'hairSideId', dict(hairBackId=22, hairFrontId=0)),
    ]

    # Step 1: Live HS2 render scan of any missing baseline/items
    base_thumb = db_dir / 'base_bald.jpg'
    need_scan = not base_thumb.exists()
    catalogs = {}
    for pkey, cat_no, _, _ in cats:
        catalogs[pkey] = _parse_catalog(cat_no)
        for hid, _ in catalogs[pkey]:
            if f'{pkey}_{hid}' not in raw_cache or not (db_dir / f'{pkey}_{hid}.jpg').exists():
                need_scan = True

    if need_scan:
        with maker.session(tpl_name):
            request('faceoverlay', 'clearall')
            appearance.set_appear(ap_base)
            time.sleep(0.55)
            face_v2.apply_face_abmx(abmx)
            maker.apply(sliders)
            if not base_thumb.exists():
                bshot = maker.render('hdb_base_bald', sliders, 0.25)
                Image.open(bshot).convert('RGB').save(base_thumb, quality=95)

            scanned = 0
            for pkey, cat_no, ap_field, fixed_others in cats:
                for hid, name in catalogs[pkey]:
                    ckey = f'{pkey}_{hid}'
                    tpath = db_dir / f'{ckey}.jpg'
                    if ckey in raw_cache and tpath.exists():
                        continue
                    ap_try = dict(ap_base)
                    ap_try.update(fixed_others)
                    ap_try[ap_field] = hid
                    try:
                        appearance.set_appear(ap_try)
                        time.sleep(0.45)
                        face_v2.apply_face_abmx(abmx)
                        shot = maker.render(f'hdb_{ckey}', sliders, 0.16)
                        Image.open(shot).convert('RGB').save(tpath, quality=92)
                        raw_cache[ckey] = dict(id=hid, part=pkey, name=name, thumb=str(tpath), ok=True)
                    except Exception as e:
                        raw_cache[ckey] = dict(id=hid, part=pkey, name=name, thumb=str(tpath), ok=False, err=str(e))
                    scanned += 1
                    if scanned % 15 == 0:
                        raw_cache_path.write_text(json.dumps(raw_cache, ensure_ascii=False, indent=2), encoding='utf8')
                        print(f'[HairDB] scanned={scanned} latest={ckey} elapsed={time.monotonic()-t0:.1f}s', flush=True)
            raw_cache_path.write_text(json.dumps(raw_cache, ensure_ascii=False, indent=2), encoding='utf8')

    # Step 2: Offline filtering & geometric feature extraction
    base_rgb = np.asarray(Image.open(base_thumb).convert('RGB'), dtype=np.float32)
    db = dict(
        version='v3.0',
        base_thumb=str(base_thumb),
        parts={'back': [], 'front': [], 'side': []},
        rejected={'back': [], 'front': [], 'side': []},
        counts={},
    )
    for pkey, cat_no, _, _ in cats:
        canonical_refs = []
        for hid, name in catalogs[pkey]:
            ckey = f'{pkey}_{hid}'
            rec = raw_cache.get(ckey, {})
            tpath = Path(rec.get('thumb', db_dir / f'{ckey}.jpg'))
            if not rec.get('ok') or not tpath.exists():
                db['rejected'][pkey].append(dict(id=hid, name=name, reason=rec.get('err', 'missing_render')))
                continue
            reason, feat = _analyze_part(pkey, hid, name, tpath, base_rgb, canonical_refs)
            feat['thumb'] = str(tpath)
            if reason is not None:
                feat['reason'] = reason
                db['rejected'][pkey].append(feat)
            else:
                db['parts'][pkey].append(feat)
                # Reference small image for duplicate filtering (don't match id=0/22 blank against real items)
                if not ((pkey == 'back' and hid == 22) or (pkey in ('front', 'side') and hid == 0)):
                    im_s = cv2.resize(np.asarray(Image.open(tpath).convert('RGB'), dtype=np.float32), (64, 64), interpolation=cv2.INTER_AREA)
                    canonical_refs.append((hid, im_s))
        db['counts'][pkey] = dict(total=len(catalogs[pkey]), kept=len(db['parts'][pkey]), rejected=len(db['rejected'][pkey]))
        _make_contact_sheet(db['parts'][pkey], db_dir / f'sheet_{pkey}.jpg', cols=10, thumb_sz=140)
        print(f"[HairDB] {pkey}: total={len(catalogs[pkey])} kept={len(db['parts'][pkey])} rejected={len(db['rejected'][pkey])}", flush=True)

    db_out.write_text(json.dumps(db, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'[HairDB Done] saved -> {db_out} in {time.monotonic()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
