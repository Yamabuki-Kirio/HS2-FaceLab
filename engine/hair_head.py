"""V3 Stage B2: Head Proportion (headscale), Hair Segmentation, Local DB Ranking & Live Hair Framing."""
import json
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from . import identity, appearance, face_overlay
from .vision import detectors, image

# HS2 512x512 camera iris coordinates calibrated directly from live Maker captures
HS2_EYE_L = (206.5, 240.4)
HS2_EYE_R = (306.0, 240.4)

_FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
    148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]
_LEFT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
_RIGHT_BROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]


def align_to_hs2_frame(rgb, size=512):
    """Warp portrait into exact HS2 512x512 eye frame while masking letterbox & out-of-frame borders."""
    res = detectors()[1].process(rgb).multi_face_landmarks or []
    if not res:
        raise ValueError('无法对齐头部：未检测到人脸')
    h, w = rgb.shape[:2]
    # Detect solid black/white letterbox bars on raw image so they never masquerade as hair/bg
    row_std = rgb.astype(np.float32).std(axis=(1, 2))
    col_std = rgb.astype(np.float32).std(axis=(0, 2))
    valid_src = np.ones((h, w), dtype=np.uint8)
    valid_src[row_std < 3.5, :] = 0
    valid_src[:, col_std < 3.5] = 0

    pts = np.array([(lm.x * w, lm.y * h) for lm in res[0].landmark], dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(
        np.array([pts[468], pts[473]], dtype=np.float32),
        np.array([HS2_EYE_L, HS2_EYE_R], dtype=np.float32),
    )
    warped = cv2.warpAffine(rgb, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128, 128))
    valid_mask = cv2.warpAffine(valid_src, M, (size, size), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    pts_w = cv2.transform(pts.reshape(1, -1, 2), M).reshape(-1, 2)
    return warped, pts_w, valid_mask


def _segment_hair_mask(warped_rgb, pts_w, valid_mask):
    """Segment photo hair mask cleanly across arbitrary backgrounds while isolating wispy bangs."""
    h, w = warped_rgb.shape[:2]
    lab = cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # 1. Sample skin LAB median inside clean lower cheeks & nasal bridge
    skin_pts = np.array([pts_w[116], pts_w[117], pts_w[118], pts_w[345], pts_w[346], pts_w[347], pts_w[6]], dtype=np.int32)
    skin_vals = []
    for sx, sy in skin_pts:
        if 4 <= sx < w - 4 and 4 <= sy < h - 4 and valid_mask[sy, sx]:
            skin_vals.append(lab[sy - 3:sy + 4, sx - 3:sx + 4].reshape(-1, 3))
    skin_lab = np.median(np.vstack(skin_vals), axis=0) if skin_vals else np.array([180.0, 134.0, 142.0], np.float32)

    # 2. Sample true background strictly from upper-left & upper-right valid corners (avoid hair at cheek height!)
    v_rows = np.where(valid_mask.any(axis=1))[0]
    v_cols = np.where(valid_mask.any(axis=0))[0]
    y_top = int(v_rows.min()) if len(v_rows) else 0
    xl_v = int(v_cols.min()) if len(v_cols) else 0
    xr_v = int(v_cols.max()) if len(v_cols) else w - 1
    bg_roi = np.zeros((h, w), dtype=bool)
    bg_roi[y_top:min(h, y_top + 55), xl_v:min(w, xl_v + 42)] = True
    bg_roi[y_top:min(h, y_top + 55), max(0, xr_v - 42):xr_v + 1] = True
    bg_roi &= valid_mask
    bg_px = lab[bg_roi]
    if len(bg_px) < 20:
        bg_px = lab[valid_mask & ((np.arange(w)[None, :] < xl_v + 24) | (np.arange(w)[None, :] > xr_v - 24))]
    bg_med = np.median(bg_px, axis=0) if len(bg_px) else np.array([130.0, 128.0, 128.0], np.float32)
    diff_bg = np.linalg.norm(lab - bg_med[None, None, :], axis=2)

    oval_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(oval_mask, [np.round(pts_w[_FACE_OVAL]).astype(np.int32)], 1)
    brow_exclude = np.zeros((h, w), dtype=np.uint8)
    for b_idx in (_LEFT_BROW, _RIGHT_BROW):
        bpoly = np.round(pts_w[b_idx]).astype(np.int32)
        cv2.fillPoly(brow_exclude, [bpoly], 1)
    brow_exclude = cv2.dilate(brow_exclude, np.ones((7, 7), np.uint8)) > 0

    chin_y = float(pts_w[152, 1])
    diff_skin = np.linalg.norm(lab - skin_lab[None, None, :], axis=2)

    outside_face = (oval_mask == 0) & valid_mask
    upper_bg_not_cloth = np.zeros((h, w), dtype=bool)
    upper_bg_not_cloth[:min(h, int(chin_y + 42)), :] = True
    neck_box = (np.arange(h)[:, None] > chin_y - 22) & (np.arange(w)[None, :] > pts_w[172, 0] - 8) & (np.arange(w)[None, :] < pts_w[397, 0] + 8)
    hair_outer = outside_face & upper_bg_not_cloth & (~neck_box) & (diff_bg > 18.0) & (diff_skin > 18.0)

    # Inside forehead: true dark hair strands (exclude soft facial shading)
    forehead_zone = valid_mask & (oval_mask > 0) & (np.arange(h)[:, None] < HS2_EYE_L[1] - 16) & (~brow_exclude)
    bangs_mask = forehead_zone & (lab[..., 0] < skin_lab[0] - 32.0)

    mask = hair_outer | bangs_mask
    u8 = cv2.morphologyEx((mask.astype(np.uint8) * 255), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
    clean = np.zeros((h, w), dtype=bool)
    for lbl in range(1, num):
        area = stats[lbl, cv2.CC_STAT_AREA]
        y0_c = stats[lbl, cv2.CC_STAT_TOP]
        x0_c = stats[lbl, cv2.CC_STAT_LEFT]
        x1_c = x0_c + stats[lbl, cv2.CC_STAT_WIDTH]
        if area >= 220 and y0_c < 295 and x1_c > 110 and x0_c < 402:
            clean |= (labels == lbl)
    return clean & valid_mask


def extract_head_hair_profile(target_rgb):
    """Extract target hair contour, cranium ratio, cheek wrap, forehead exposure, color & gloss."""
    warped, pts_w, valid_mask = align_to_hs2_frame(target_rgb, size=512)
    hair_mask = _segment_hair_mask(warped, pts_w, valid_mask)

    chin_y = float(pts_w[152, 1])
    forehead_y = float(pts_w[10, 1])
    eye_y = 0.5 * (float(pts_w[468, 1]) + float(pts_w[473, 1]))
    face_h = max(40.0, chin_y - forehead_y)
    jaw_w = max(40.0, float(pts_w[454, 0] - pts_w[234, 0]))

    ys, xs = np.where(hair_mask)
    crown_top_y = int(ys.min()) if len(ys) else int(forehead_y - 35)
    cranium_ratio = (eye_y - crown_top_y) / face_h

    row_band = hair_mask[int(eye_y - 35):int(eye_y + 45), :]
    _, rx = np.where(row_band)
    hair_w = float(rx.max() - rx.min()) if len(rx) > 10 else jaw_w * 1.15
    head_face_width_ratio = hair_w / jaw_w

    forehead_occ = [
        round(float(hair_mask[130:215, 175:229].mean()), 4),
        round(float(hair_mask[130:215, 229:283].mean()), 4),
        round(float(hair_mask[130:215, 283:337].mean()), 4),
    ]
    cheek_wrap = [
        round(float(hair_mask[215:355, 130:190].mean()), 4),
        round(float(hair_mask[215:355, 322:382].mean()), 4),
    ]

    # Sample hair RGB & specular sheen estimate from crown band
    crown_px = warped[hair_mask & (np.arange(512)[:, None] < eye_y + 30)]
    if len(crown_px) < 40:
        crown_px = warped[hair_mask]
    if len(crown_px) >= 16:
        luma = crown_px @ np.array([0.299, 0.587, 0.114], np.float32)
        mid_px = crown_px[(luma >= np.percentile(luma, 25)) & (luma <= np.percentile(luma, 72))]
        if len(mid_px) < 8:
            mid_px = crown_px
        hair_rgb = np.median(mid_px, axis=0).astype(np.float32)
        gloss_est = float(np.clip((np.percentile(luma, 92) - np.percentile(luma, 45)) / 180.0, 0.15, 0.58))
    else:
        hair_rgb = np.array([28.0, 24.0, 22.0], np.float32)
        gloss_est = 0.30

    sil32 = (cv2.resize(hair_mask.astype(np.uint8) * 255, (32, 32), interpolation=cv2.INTER_AREA) > 64).astype(np.uint8)
    return dict(
        warped_rgb=warped,
        hair_mask=hair_mask,
        silhouette_32=sil32,
        cranium_ratio=round(float(cranium_ratio), 4),
        head_face_width_ratio=round(float(head_face_width_ratio), 4),
        crown_top_y=crown_top_y,
        forehead_occ=forehead_occ,
        cheek_wrap=cheek_wrap,
        hair_rgb=[round(float(x), 1) for x in hair_rgb],
        hair_color_01=[round(float(np.clip(x / 255.0 * 0.65, 0.02, 0.90)), 4) for x in hair_rgb] + [1.0],
        hair_smoothness_init=round(gloss_est, 3),
    )


def rank_hair_parts(profile, db_path, top_back=6, top_front=8, top_side=6):
    """Rank clean HairDB back/front/side items against extracted target profile."""
    db = json.loads(Path(db_path).read_text(encoding='utf8'))
    t_sil = profile['silhouette_32'].astype(bool)
    t_fh = np.array(profile['forehead_occ'], dtype=np.float32)
    t_cw = np.array(profile['cheek_wrap'], dtype=np.float32)
    t_crown = float(profile['crown_top_y'])

    def _iou(a, b):
        inter = float(np.logical_and(a, b).sum())
        uni = float(np.logical_or(a, b).sum())
        return inter / max(uni, 1.0)

    ranked = {}
    for slot, top_k in (('front', top_front), ('back', top_back), ('side', top_side)):
        scored = []
        for ent in db['parts'].get(slot, []):
            sil = np.array(ent['silhouette_32'], dtype=bool)
            if slot == 'front':
                # Bangs ROI (rows 6..15 in 32x32 grid) + forehead L/M/R exposure match
                iou_bangs = _iou(t_sil[6:16, 8:24], sil[6:16, 8:24])
                fh_dist = float(np.mean(np.abs(np.array(ent['forehead_occ'], np.float32) - t_fh)))
                score = 0.55 * iou_bangs + 0.45 * (1.0 - min(fh_dist * 2.0, 1.0))
            elif slot == 'side':
                iou_side = _iou(t_sil[12:26, :], sil[12:26, :])
                cw_dist = float(np.mean(np.abs(np.array(ent['cheek_wrap'], np.float32) - t_cw)))
                score = 0.60 * iou_side + 0.40 * (1.0 - min(cw_dist * 2.2, 1.0))
            else:
                iou_back = _iou(t_sil[2:28, :], sil[2:28, :])
                cr_pen = abs(float(ent['crown_top_y']) - t_crown) / 80.0
                score = 0.78 * iou_back + 0.22 * (1.0 - min(cr_pen, 1.0))
            scored.append((float(score), ent['id'], ent['name']))
        scored.sort(reverse=True)
        ranked[slot] = scored[:top_k]
    return ranked


def _hair_combo_score(target_prof, cand_rgb, emb_t):
    """Score hair + head proportion match combining identity ensemble with hair contour IoU & forehead wrap."""
    emb_c = identity.dual_embedding(cand_rgb)
    ds = identity.dual_similarity(emb_c, emb_t)
    if ds is None:
        return -10.0, dict(ensemble=0.0, arcface=0.0, sface=0.0), 0.0, 0.0
    try:
        cp = extract_head_hair_profile(cand_rgb)
        t_s = target_prof['silhouette_32'].astype(bool)
        c_s = cp['silhouette_32'].astype(bool)
        iou = float(np.logical_and(t_s, c_s).sum() / max(np.logical_or(t_s, c_s).sum(), 1))
        fh_err = float(np.mean(np.abs(np.array(cp['forehead_occ']) - np.array(target_prof['forehead_occ']))))
        cw_err = float(np.mean(np.abs(np.array(cp['cheek_wrap']) - np.array(target_prof['cheek_wrap']))))
        fh_match = 1.0 - min(1.0, 0.6 * fh_err + 0.4 * cw_err)
    except ValueError:
        iou, fh_match = 0.0, 0.0
    obj = 0.62 * float(ds['ensemble']) + 0.24 * iou + 0.14 * fh_match
    return obj, ds, iou, fh_match


def optimize_head_hair_live(
    target_rgb,
    init_sliders,
    init_abmx,
    init_ap,
    eye_under_path,
    db_path,
    render_fn,
    apply_abmx_fn,
    request_fn,
    out_dir,
):
    """Search top DB hair parts, optimize headscale, bangs/side framing, & hair shader live."""
    import shutil

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prof = extract_head_hair_profile(target_rgb)
    emb_t = identity.dual_embedding(target_rgb)
    ranked = rank_hair_parts(prof, db_path, top_back=6, top_front=8, top_side=6)

    best_s = init_sliders.copy()
    best_ab = {k: v.copy() for k, v in init_abmx.items()}
    best_ap = dict(init_ap)
    best_headscale = [1.0, 1.0, 1.0]

    # Seed photo hair tone & smoothness without overwriting if init_ap was better later
    history = []
    eval_idx = [0]
    hair_id_keys = ('hairBackId', 'hairFrontId', 'hairSideId')
    last_hair_ids = [tuple(best_ap.get(k) for k in hair_id_keys)]

    def eval_hair(tag, ap_val, headscale_val, s_val=None):
        eval_idx[0] += 1
        sv = best_s if s_val is None else s_val
        cur_ids = tuple(ap_val.get(k) for k in hair_id_keys)
        hair_changed = cur_ids != last_hair_ids[0]
        appearance.set_appear(ap_val)
        if hair_changed:
            time.sleep(0.50)
            apply_abmx_fn(best_ab)
            if eye_under_path is not None:
                face_overlay.set_overlay(eye_under_path, mode='eyeunder')
            last_hair_ids[0] = cur_ids
        request_fn('headscale', f'{headscale_val[0]:.4f},{headscale_val[1]:.4f},{headscale_val[2]:.4f}')
        p = render_fn(f'v3h_{eval_idx[0]}_{tag}', sv, 0.22 if hair_changed else 0.16)
        rr = image(p)
        obj, ds, iou, fh = _hair_combo_score(prof, rr, emb_t)
        history.append(dict(
            tag=tag, path=str(p), obj=float(obj), ens=float(ds['ensemble']),
            arc=float(ds['arcface']), hair_iou=float(iou), fh_match=float(fh),
            hairBackId=ap_val.get('hairBackId'), hairFrontId=ap_val.get('hairFrontId'),
            hairSideId=ap_val.get('hairSideId'),
            ap=dict(ap_val), headscale=list(headscale_val),
        ))
        return obj, ds, iou, fh

    # Baseline (Stage A hair)
    request_fn('headscale', 'reset')
    init_obj, init_ds, init_iou, init_fh = eval_hair('init_stageA', best_ap, best_headscale)
    best_obj, best_ds = init_obj, dict(init_ds)
    changes = []

    # 1. Seed initial photo color + smoothness cleanly before scanning hair parts
    seed_ap = dict(best_ap)
    seed_ap['hairColor'] = prof['hair_color_01']
    seed_ap['hairSmoothness'] = prof['hair_smoothness_init']
    seed_ap['hairMetallic'] = 0.05
    seed_ap['hairSpecular'] = [0.20, 0.18, 0.17, 1.0]
    o, ds, _, _ = eval_hair('photo_col', seed_ap, best_headscale)
    if o > best_obj and ds['ensemble'] >= best_ds['ensemble'] - 0.002:
        best_obj, best_ds, best_ap = o, ds, seed_ap
        changes.append('hairColor_init')

    # Coordinate search Top Front -> Top Back -> Top Side (ensure current init IDs included)
    front_cands = [hid for _, hid, _ in ranked['front']]
    if best_ap['hairFrontId'] not in front_cands:
        front_cands.insert(0, best_ap['hairFrontId'])
    for hid in front_cands:
        if hid == best_ap['hairFrontId']:
            continue
        cand = dict(best_ap, hairFrontId=int(hid))
        o, ds, _, _ = eval_hair(f'front_{hid}', cand, best_headscale)
        if o > best_obj + 0.0015 and ds['ensemble'] >= best_ds['ensemble'] - 0.005:
            best_obj, best_ds, best_ap = o, ds, cand
            changes.append(f'front={hid}')

    back_cands = [hid for _, hid, _ in ranked['back']]
    if best_ap['hairBackId'] not in back_cands:
        back_cands.insert(0, best_ap['hairBackId'])
    for hid in back_cands:
        if hid == best_ap['hairBackId']:
            continue
        cand = dict(best_ap, hairBackId=int(hid))
        o, ds, _, _ = eval_hair(f'back_{hid}', cand, best_headscale)
        if o > best_obj + 0.0015 and ds['ensemble'] >= best_ds['ensemble'] - 0.005:
            best_obj, best_ds, best_ap = o, ds, cand
            changes.append(f'back={hid}')

    side_cands = [hid for _, hid, _ in ranked['side']]
    if best_ap['hairSideId'] not in side_cands:
        side_cands.insert(0, best_ap['hairSideId'])
    for hid in side_cands:
        if hid == best_ap['hairSideId']:
            continue
        cand = dict(best_ap, hairSideId=int(hid))
        o, ds, _, _ = eval_hair(f'side_{hid}', cand, best_headscale)
        if o > best_obj + 0.0015 and ds['ensemble'] >= best_ds['ensemble'] - 0.005:
            best_obj, best_ds, best_ap = o, ds, cand
            changes.append(f'side={hid}')

    # Save Top-9 distinct hair combos for UI Hair 9-Grid
    grid_dir = out_dir / 'hair_grid'
    grid_dir.mkdir(parents=True, exist_ok=True)
    seen_combos = set()
    top9 = []
    for item in sorted(history, key=lambda x: x['obj'], reverse=True):
        combo = (item['hairBackId'], item['hairFrontId'], item['hairSideId'])
        if combo in seen_combos:
            continue
        seen_combos.add(combo)
        g_idx = len(top9)
        dst = grid_dir / f'{g_idx}.png'
        shutil.copyfile(item['path'], dst)
        rec = dict(item)
        rec['path'] = str(dst)
        rec['rank'] = g_idx
        top9.append(rec)
        if len(top9) >= 9:
            break
    (grid_dir / 'grid.json').write_text(json.dumps(top9, ensure_ascii=False, indent=2), encoding='utf8')

    # 2. Fast headscale + bangs/side framing + hair sheen refinement (NO Reload!)
    for sy in (0.96, 1.00, 1.04, 1.07):
        for sx in (0.97, 1.00, 1.04):
            hs = [sx, sy, 1.0]
            if hs == best_headscale:
                continue
            o, ds, _, _ = eval_hair(f'hs_{int(sx*100)}_{int(sy*100)}', best_ap, hs)
            if o > best_obj + 0.0008 and ds['ensemble'] >= best_ds['ensemble'] - 0.0015:
                best_obj, best_ds, best_headscale = o, ds, hs
                changes.append(f'headscale={sx:.2f},{sy:.2f}')

    for fy in (-0.025, -0.012, 0.0, 0.012, 0.025):
        for fz in (-0.015, 0.0, 0.015):
            cand = dict(best_ap, hairFrontPos=[0.0, fy, fz])
            o, ds, _, _ = eval_hair(f'fpos_{int(fy*1000)}_{int(fz*1000)}', cand, best_headscale)
            if o > best_obj + 0.0008 and ds['ensemble'] >= best_ds['ensemble'] - 0.0015:
                best_obj, best_ds, best_ap = o, ds, cand
                changes.append(f'frontPos={fy:.3f},{fz:.3f}')

    for sx_p in (-0.022, -0.010, 0.0, 0.010, 0.022):
        for sz_p in (-0.012, 0.0, 0.012):
            cand = dict(best_ap, hairSidePos=[sx_p, 0.0, sz_p])
            o, ds, _, _ = eval_hair(f'spos_{int(sx_p*1000)}_{int(sz_p*1000)}', cand, best_headscale)
            if o > best_obj + 0.0008 and ds['ensemble'] >= best_ds['ensemble'] - 0.0015:
                best_obj, best_ds, best_ap = o, ds, cand
                changes.append(f'sidePos={sx_p:.3f},{sz_p:.3f}')

    for sm in (0.18, 0.28, 0.40, 0.52):
        for mt in (0.02, 0.07):
            cand = dict(best_ap, hairSmoothness=sm, hairMetallic=mt)
            o, ds, _, _ = eval_hair(f'mat_{int(sm*100)}_{int(mt*100)}', cand, best_headscale)
            if o > best_obj + 0.0006 and ds['ensemble'] >= best_ds['ensemble'] - 0.001:
                best_obj, best_ds, best_ap = o, ds, cand
                changes.append(f'smooth={sm:.2f},met={mt:.2f}')

    base_hc = np.array(best_ap['hairColor'][:3], dtype=np.float32)
    for mult in (0.75, 1.0, 1.30):
        nhc = [round(float(np.clip(x * mult, 0.015, 0.92)), 4) for x in base_hc] + [1.0]
        cand = dict(best_ap, hairColor=nhc)
        o, ds, _, _ = eval_hair(f'hcol_{int(mult*100)}', cand, best_headscale)
        if o > best_obj + 0.0006 and ds['ensemble'] >= best_ds['ensemble'] - 0.001:
            best_obj, best_ds, best_ap = o, ds, cand
            changes.append(f'hairCol*{mult:.2f}')

    return best_s, best_ab, best_ap, best_headscale, dict(
        profile={k: v for k, v in prof.items() if k not in ('warped_rgb', 'hair_mask', 'silhouette_32')},
        init_obj=float(init_obj),
        best_obj=float(best_obj),
        init_ds=init_ds,
        best_ds=best_ds,
        init_iou=float(init_iou),
        evals=eval_idx[0],
        changes=changes,
        ranked={k: [(round(s, 3), i, n) for s, i, n in v] for k, v in ranked.items()},
        grid_count=len(top9),
    )
