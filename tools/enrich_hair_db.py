"""V3.6 Stage B1b: Enrich models/hair_db.json with chest-up hair length, ear exposure, front forehead geometry & style tags."""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.client import WORK, request
from engine import appearance, maker
from engine.hair_head import align_to_hs2_frame, _face_anatomy_masks
from engine.vision import detectors, image

COSTUME_OR_TWIN_BACK = {3, 10, 16, 17, 21, 22, 23, 29, 51, 57, 59, 62, 100000775}
BRAID_OR_DRILL_BACK = {6, 15, 28, 53, 60}
CURL_OR_BRAID_SIDE = {4, 6, 7, 100000833}


def _clean_inner_skin_lab(lab, pts_w, valid_mask):
    h, w = lab.shape[:2]
    vals = []
    for idx in (6, 197, 195, 50, 280, 205, 425, 101, 330):
        x, y = int(round(pts_w[idx, 0])), int(round(pts_w[idx, 1]))
        if 4 <= x < w - 4 and 4 <= y < h - 4 and valid_mask[y, x]:
            vals.append(lab[y - 3:y + 4, x - 3:x + 4].reshape(-1, 3))
    if not vals:
        return np.array([205.0, 134.0, 142.0], np.float32)
    arr = np.vstack(vals)
    hi = arr[arr[:, 0] >= np.percentile(arr[:, 0], 55)]
    return np.median(hi, axis=0).astype(np.float32)


def _measure_front_geometry(img_path):
    rgb = image(img_path)
    warped, pts_w, valid_mask = align_to_hs2_frame(rgb, size=512)
    h, w = warped.shape[:2]
    lab = cv2.cvtColor(warped, cv2.COLOR_RGB2LAB).astype(np.float32)
    skin_lab = _clean_inner_skin_lab(lab, pts_w, valid_mask)
    oval_mask, _, _ = _face_anatomy_masks(pts_w, h=h, w=w)

    ipd = max(20.0, float(np.linalg.norm(pts_w[473] - pts_w[468])))
    eye_y = 0.5 * (float(pts_w[468, 1]) + float(pts_w[473, 1]))
    mid_x = 0.5 * (float(pts_w[468, 0]) + float(pts_w[473, 0]))
    brow_y = float(np.mean(pts_w[[105, 66, 334, 296], 1]))

    v_rows = np.where(valid_mask.any(axis=1))[0]
    v_top = int(v_rows.min()) if len(v_rows) else 0

    l_diff = np.abs(lab[..., 0] - float(skin_lab[0]))
    ab_diff = np.hypot(lab[..., 1] - float(skin_lab[1]), lab[..., 2] - float(skin_lab[2]))
    fh_skin = valid_mask & (l_diff < 42.0) & (ab_diff < 24.0) & (lab[..., 0] > float(skin_lab[0]) - 28.0)

    bx0 = max(0, int(round(mid_x - 0.35 * ipd)))
    bx1 = min(w, int(round(mid_x + 0.35 * ipd)) + 1)
    band_frac = fh_skin[:, bx0:bx1].mean(axis=1)
    y_start = max(v_top, int(round(brow_y)) - 4)
    y_min = max(v_top, int(round(eye_y - 1.75 * ipd)))

    best_y = y_start
    gap = 0
    for yy in range(y_start, y_min - 1, -1):
        if band_frac[yy] >= 0.16:
            best_y = yy
            gap = 0
        else:
            gap += 1
            if gap >= 10:
                break
    vis_upper = max(0.05, (brow_y - float(best_y)) / ipd)

    x_lo = max(0, int(round(mid_x - 1.15 * ipd)))
    x_hi = min(w, int(round(mid_x + 1.15 * ipd)) + 1)
    cx = int(round(mid_x))

    def _span(yy):
        row = fh_skin[yy]
        seed_xs = np.where(row[max(x_lo, cx - 18):min(x_hi, cx + 19)])[0]
        if len(seed_xs) == 0:
            return 0.0
        sx = int(max(x_lo, cx - 18) + seed_xs[np.argmin(np.abs((max(x_lo, cx - 18) + seed_xs) - cx))])
        le = sx
        miss = 0
        for x in range(sx, x_lo - 1, -1):
            if row[x]:
                le = x
                miss = 0
            else:
                miss += 1
                if miss >= 5:
                    break
        re = sx
        miss = 0
        for x in range(sx, x_hi):
            if row[x]:
                re = x
                miss = 0
            else:
                miss += 1
                if miss >= 5:
                    break
        return float(row[le:re + 1].sum()) / ipd

    widths = []
    for frac in (0.55, 0.70, 0.85):
        yc = int(np.clip(round(eye_y - frac * ipd), v_top, h - 1))
        vals = [_span(yy) for yy in range(max(v_top, yc - 3), min(h, yc + 4))]
        widths.append(float(np.mean(vals)) if vals else 0.0)

    fy0 = max(v_top, int(round(brow_y - 1.20 * ipd)))
    fy1 = max(fy0 + 1, int(round(brow_y)))
    fx0 = max(0, int(round(mid_x - 0.75 * ipd)))
    fx1 = min(w, int(round(mid_x + 0.75 * ipd)))
    fh_area = float(fh_skin[fy0:fy1, fx0:fx1].mean()) if (fy1 > fy0 and fx1 > fx0) else 0.0
    fh_taper = (widths[1] + widths[2]) / max(2.0 * widths[0], 0.30)

    gray = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY).astype(np.float32)
    dx_hf = np.abs(gray[:, 1:] - gray[:, :-1])
    dark_fh = (lab[:, :-1, 0] < float(skin_lab[0]) - 28.0) & (np.arange(h)[:, None] >= 90) & (np.arange(h)[:, None] < int(eye_y + 120))
    dither = float(dx_hf[dark_fh].mean()) if np.any(dark_fh) else 0.0

    return dict(
        visible_upper_third=round(vis_upper, 4),
        fh_widths=[round(x, 4) for x in widths],
        fh_area=round(fh_area, 4),
        fh_taper=round(fh_taper, 4),
        dither_noise=round(dither, 2),
    )


def _measure_back_ear_and_dither(img_path):
    rgb = image(img_path)
    warped, pts_w, valid_mask = align_to_hs2_frame(rgb, size=512)
    lab = cv2.cvtColor(warped, cv2.COLOR_RGB2LAB).astype(np.float32)
    skin_lab = _clean_inner_skin_lab(lab, pts_w, valid_mask)
    oval_mask, _, _ = _face_anatomy_masks(pts_w, 512, 512)

    eye_y = 0.5 * (float(pts_w[468, 1]) + float(pts_w[473, 1]))
    nose_y = float(pts_w[2, 1])
    ey0, ey1 = max(0, int(eye_y - 5)), min(512, int(nose_y + 18))
    lx = int(round(pts_w[234, 0]))
    rx = int(round(pts_w[454, 0]))
    ear_vals = []
    for x0, x1 in ((max(0, lx - 32), max(1, lx - 2)), (min(511, rx + 2), min(512, rx + 32))):
        patch = lab[ey0:ey1, x0:x1]
        if patch.size:
            is_sk = (
                (np.abs(patch[..., 0] - float(skin_lab[0])) < 50.0)
                & (np.hypot(patch[..., 1] - float(skin_lab[1]), patch[..., 2] - float(skin_lab[2])) < 24.0)
                & (patch[..., 0] > 95.0)
            )
            ear_vals.append(float(is_sk.mean()))
    ear_vis = float(np.mean(ear_vals)) if ear_vals else 0.0

    gray = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY).astype(np.float32)
    dx_hf = np.abs(gray[:, 1:] - gray[:, :-1])
    hair_m = (oval_mask[:, :-1] == 0) & (lab[:, :-1, 0] < float(skin_lab[0]) - 28.0) & (np.arange(512)[:, None] >= 120)
    dither = float(dx_hf[hair_m].mean()) if np.any(hair_m) else 0.0
    return round(ear_vis, 4), round(dither, 2)


def main():
    t0 = time.monotonic()
    db_path = ROOT / 'models' / 'hair_db.json'
    db = json.loads(db_path.read_text(encoding='utf8'))
    db_dir = WORK / 'v3' / 'hair_db'

    # 1. Enrich clean front entries offline from existing thumbs
    for ent in db['parts'].get('front', []):
        tpath = Path(ent.get('thumb', db_dir / f"front_{ent['id']}.jpg"))
        if tpath.exists():
            fg = _measure_front_geometry(tpath)
            ent.update(fg)
    print(f"[Enrich] Front geometry computed for {len(db['parts'].get('front', []))} entries", flush=True)

    # 2. Enrich clean side entries with style tag
    for ent in db['parts'].get('side', []):
        hid = int(ent['id'])
        ent['side_style'] = 'curl_or_braid' if hid in CURL_OR_BRAID_SIDE else 'straight'

    # 3. Capture chest-up renders for clean back hairs in HS2 & compute len_profile + ear_vis + dither
    with maker.session('head1_base'):
        request('faceoverlay', 'clearall')
        appearance.set_appear(dict(
            hairBackId=22,
            hairFrontId=0,
            hairSideId=0,
            hairColor=[0.06, 0.05, 0.05, 1.0],
            hairSmoothness=0.28,
            hairMetallic=0.02,
            hairSpecular=[0.12, 0.11, 0.11, 1.0],
        ))
        time.sleep(0.45)
        request('capture', 'hdb_chest_bald', 0, 0.35, 0, 22, 15.5, 0, 0)
        bald_rgb = image(WORK / 'hdb_chest_bald.png')
        (WORK / 'hdb_chest_bald.png').unlink(missing_ok=True)
        request('capture', 'hdb_chest_bald_r', 0, 0.35, 0, 22, 15.5, 180, 0)
        bald_rear = image(WORK / 'hdb_chest_bald_r.png').astype(np.float32)
        (WORK / 'hdb_chest_bald_r.png').unlink(missing_ok=True)

        res = detectors()[1].process(bald_rgb).multi_face_landmarks or []
        if not res:
            raise RuntimeError('MediaPipe failed on chest-up bald reference')
        pts = np.array([(lm.x * 512.0, lm.y * 512.0) for lm in res[0].landmark], dtype=np.float32)
        ipd_c = float(np.linalg.norm(pts[473] - pts[468]))
        chin_y = float(pts[152, 1])
        mid_x = 0.5 * (float(pts[468, 0]) + float(pts[473, 0]))
        bald_f = bald_rgb.astype(np.float32)

        def _measure_chest_bands(cur_f, ref_f, full_width=False):
            diff = np.abs(cur_f - ref_f).max(axis=2)
            luma = cur_f[..., 0] * 0.299 + cur_f[..., 1] * 0.587 + cur_f[..., 2] * 0.114
            is_h = (diff > 20.0) & (luma < 115.0)
            prof = []
            xl0, xl1 = max(0, int(round(mid_x - 2.10 * ipd_c))), max(0, int(round(mid_x - 0.30 * ipd_c)))
            xr0, xr1 = min(512, int(round(mid_x + 0.30 * ipd_c))), min(512, int(round(mid_x + 2.10 * ipd_c)))
            xf0, xf1 = max(0, int(round(mid_x - 1.80 * ipd_c))), min(512, int(round(mid_x + 1.80 * ipd_c)))
            for d_ipd in (0.6, 1.0, 1.4, 1.8):
                yy = int(np.clip(round(chin_y + d_ipd * ipd_c), 3, 508))
                if full_width:
                    band = is_h[yy - 3:yy + 4, xf0:xf1].reshape(-1)
                else:
                    band = np.concatenate([
                        is_h[yy - 3:yy + 4, xl0:xl1].reshape(-1),
                        is_h[yy - 3:yy + 4, xr0:xr1].reshape(-1),
                    ])
                prof.append(round(float(band.mean()), 4) if len(band) else 0.0)
            return prof

        for idx, ent in enumerate(db['parts'].get('back', [])):
            hid = int(ent['id'])
            tpath = Path(ent.get('thumb', db_dir / f'back_{hid}.jpg'))
            if tpath.exists():
                ear_vis, dither = _measure_back_ear_and_dither(tpath)
                ent['ear_vis'] = ear_vis
                ent['dither_noise'] = dither

            if hid in COSTUME_OR_TWIN_BACK:
                ent['portrait_style'] = 'costume_or_twin'
            elif hid in BRAID_OR_DRILL_BACK:
                ent['portrait_style'] = 'braid_or_drill'
            else:
                ent['portrait_style'] = 'portrait'
            appearance.set_appear(dict(hairBackId=hid, hairFrontId=0, hairSideId=0))
            time.sleep(0.28)
            cname = f'hdb_chest_b_{hid}'
            request('capture', cname, 0, 0.35, 0, 22, 15.5, 0, 0)
            cpath = WORK / f'{cname}.png'
            cur = image(cpath).astype(np.float32)
            cpath.unlink(missing_ok=True)
            cname_r = f'hdb_chest_br_{hid}'
            request('capture', cname_r, 0, 0.35, 0, 22, 15.5, 180, 0)
            cpath_r = WORK / f'{cname_r}.png'
            cur_r = image(cpath_r).astype(np.float32)
            cpath_r.unlink(missing_ok=True)

            len_prof = _measure_chest_bands(cur, bald_f, full_width=False)
            rear_prof = _measure_chest_bands(cur_r, bald_rear, full_width=True)
            true_prof = [round(max(f, r), 4) for f, r in zip(len_prof, rear_prof)]
            ent['len_profile'] = len_prof
            ent['rear_len_profile'] = rear_prof
            ent['true_len_profile'] = true_prof
            print(f"  [{idx+1:2d}/{len(db['parts']['back'])}] B={hid:9d} ({ent['name']}): front={len_prof} rear={rear_prof} true={true_prof} ear={ent.get('ear_vis', 0)} style={ent['portrait_style']}", flush=True)

    db['version'] = 2
    db_path.write_text(json.dumps(db, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'[Enrich] Done in {time.monotonic() - t0:.1f}s -> {db_path}', flush=True)


if __name__ == '__main__':
    main()
