"""Stage 1.5: Live HS2 appearance/makeup API, photo color sampling, closed-loop color calibration, & whitelist."""
import json
from pathlib import Path
import cv2
import numpy as np
from tools.client import ROOT, WORK, request
from .vision import detectors, image

WHITELIST_PATH = ROOT / 'models' / 'realistic_assets.json'

DEFAULT_WHITELIST = {
    'eyebrowId': [9, 0, 6, 11, 16, 17, 5, 8, 10, 15, 18],
    'eyelashesId': [6, 3, 0, 5, 7, 2, 1, 4],
    'pupilId': [2, 23, 0, 7, 8, 25, 3, 5],
    'hlId': [6, 7, 13, 44, 0, 20, 4],
    'lipId': [1, 4, 8, 3, 0, 2, 6],
    'cheekId': [0, 1, 2, 3, 4],
    'eyeshadowId': [0, 24, 1, 2, 5],
}


def load_whitelist():
    if WHITELIST_PATH.exists():
        raw = json.loads(WHITELIST_PATH.read_text(encoding='utf8'))
        return {k: [x['id'] for x in v] for k, v in raw.items() if v}
    return dict(DEFAULT_WHITELIST)


def _parse_kv(text):
    out = {}
    for line in text.splitlines():
        if '=' in line:
            k, v = line.split('=', 1)
            out[k.strip()] = v.strip()
    return out


def _fmt_val(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return ','.join(f'{float(x):.6g}' for x in v)
    if isinstance(v, float):
        return f'{v:.6g}'
    return str(v)


def read_appear():
    fn = request('appearread')
    raw = _parse_kv((WORK / fn).read_text(encoding='utf8'))
    out = {}
    for k, v in raw.items():
        if ',' in v:
            out[k] = [float(x) for x in v.split(',')]
        elif k.endswith('Id'):
            out[k] = int(float(v))
        else:
            out[k] = float(v)
    return out


def set_appear(updates):
    lines = [f'{k}={_fmt_val(v)}' for k, v in updates.items()]
    (WORK / 'appear_req.txt').write_text('\n'.join(lines), encoding='utf8')
    fn = request('appearset', 'appear_req')
    raw = _parse_kv((WORK / fn).read_text(encoding='utf8'))
    out = {}
    for k, v in raw.items():
        if ',' in v:
            out[k] = [float(x) for x in v.split(',')]
        elif k.endswith('Id'):
            out[k] = int(float(v))
        else:
            out[k] = float(v)
    return out


def _poly_pixels(rgb, pts, indices, min_luma=0.0, max_luma=255.0):
    poly = np.round(pts[indices]).astype(np.int32)
    x0, y0 = max(0, int(poly[:, 0].min())), max(0, int(poly[:, 1].min()))
    x1, y1 = min(rgb.shape[1], int(poly[:, 0].max()) + 1), min(rgb.shape[0], int(poly[:, 1].max()) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(mask, [poly - np.array([x0, y0])], 1)
    patch = rgb[y0:y1, x0:x1][mask > 0]
    if len(patch) == 0:
        return None
    luma = patch @ np.array([0.299, 0.587, 0.114])
    keep = patch[(luma >= min_luma) & (luma <= max_luma)]
    return keep if len(keep) >= 8 else patch


def sample_photo_colors(rgb):
    """Sample robust median RGB for cheek skin, lips, eyebrows, and iris ring."""
    res = detectors()[1].process(rgb).multi_face_landmarks or []
    if len(res) != 1:
        raise ValueError('无法采样五官肤色')
    pts = np.array([(pt.x * rgb.shape[1], pt.y * rgb.shape[0]) for pt in res[0].landmark], dtype=np.float32)

    # Cheek skin (both sides, exclude dark hair strands)
    c_l = _poly_pixels(rgb, pts, [117, 118, 101, 205, 187, 123], min_luma=70.0, max_luma=248.0)
    c_r = _poly_pixels(rgb, pts, [346, 347, 330, 425, 411, 352], min_luma=70.0, max_luma=248.0)
    cheeks = np.vstack([x for x in (c_l, c_r) if x is not None])
    cheek_rgb = np.median(cheeks, axis=0)

    # Lip color
    lip_px = _poly_pixels(rgb, pts, [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146], min_luma=45.0, max_luma=242.0)
    lip_rgb = np.median(lip_px, axis=0) if lip_px is not None else cheek_rgb * np.array([0.92, 0.72, 0.72])

    # Eyebrow color (darkest 35% of brow region to avoid skin bleed)
    b_l = _poly_pixels(rgb, pts, [55, 65, 52, 53, 46, 70, 63, 105, 66, 107])
    b_r = _poly_pixels(rgb, pts, [285, 295, 282, 283, 276, 300, 293, 334, 296, 336])
    brows = np.vstack([x for x in (b_l, b_r) if x is not None])
    bluma = brows @ np.array([0.299, 0.587, 0.114])
    brow_dark = brows[bluma <= np.percentile(bluma, 35)]
    brow_rgb = np.median(brow_dark, axis=0)

    # Iris ring (exclude pupil center & specular highlight)
    iris_px = []
    for c_idx, e1, e2 in ((468, 469, 471), (473, 474, 476)):
        cx, cy = pts[c_idx]
        rad = max(3.0, 0.5 * float(np.linalg.norm(pts[e1] - pts[e2])))
        x0, x1 = max(0, int(cx - rad)), min(rgb.shape[1], int(cx + rad) + 1)
        y0, y1 = max(0, int(cy - rad)), min(rgb.shape[0], int(cy + rad) + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.hypot(xx - cx, yy - cy)
        ring = rgb[y0:y1, x0:x1][(rr >= 0.35 * rad) & (rr <= 0.82 * rad)]
        if len(ring):
            iris_px.append(ring)
    iris_all = np.vstack(iris_px)
    iluma = iris_all @ np.array([0.299, 0.587, 0.114])
    lo_t, hi_t = np.percentile(iluma, 25), np.percentile(iluma, 82)
    iris_mid = iris_all[(iluma >= lo_t) & (iluma <= hi_t)]
    iris_rgb = np.median(iris_mid if len(iris_mid) else iris_all, axis=0)

    return dict(
        cheek=cheek_rgb.astype(np.float32),
        lip=lip_rgb.astype(np.float32),
        brow=brow_rgb.astype(np.float32),
        iris=iris_rgb.astype(np.float32),
    )


def calibrate_appearance(target_rgb, render_fn, apply_hair=None):
    """Clean artifacts (mole/heavy shadow) and run 3 closed-loop HS2 appearance color iterations."""
    tcol = sample_photo_colors(target_rgb)
    # Match target photo's real warm golden-ivory skin brightness (without blowing out highlights)
    t_cheek_luma = float(tcol['cheek'] @ np.array([0.299, 0.587, 0.114]))
    goal_cheek = tcol['cheek'] * min(1.0, 200.0 / max(t_cheek_luma, 1.0))
    # Compute target lip-to-cheek and brow-to-cheek ratios (invariant across exposure)
    lip_ratio = tcol['lip'] / np.maximum(tcol['cheek'], 20.0)
    brow_ratio = tcol['brow'] / np.maximum(tcol['cheek'], 20.0)

    cur = read_appear()
    # True warm East Asian ivory-golden skin (allow scaling down to 0.38 under bright Maker lights)
    cheek_warm = np.clip(goal_cheek / 255.0, 0.38, 1.0)
    cw_mean = float(cheek_warm.mean())
    cheek_warm = np.clip(cheek_warm, max(0.38, cw_mean - 0.18), min(1.0, cw_mean + 0.18))

    iris_norm = np.clip(tcol['iris'] / 255.0, 0.04, 0.65)
    pupil_init = np.clip(iris_norm * 0.90 + np.array([0.04, 0.02, 0.01]), 0.14, 0.32)
    lip_init = np.clip(cheek_warm * lip_ratio * 1.02, 0.25, 0.95)
    brow_init = np.clip(brow_ratio * 0.18, 0.03, 0.14)

    init_upd = dict(
        moleId=0,
        detailId=0,
        detailPower=0.0,
        skinGloss=0.16,
        skinMetallic=0.0,
        eyeshadowId=0,
        eyeshadowColor=[0.48, 0.35, 0.34, 0.0],
        eyeshadowGloss=0.0,
        cheekId=0,
        cheekColor=[0.88, 0.55, 0.52, 0.0],
        cheekGloss=0.0,
        skinColor=[float(cheek_warm[0]), float(cheek_warm[1]), float(cheek_warm[2]), 1.0],
        lipId=1,
        lipColor=[float(lip_init[0]), float(lip_init[1]), float(lip_init[2]), 0.56],
        lipGloss=0.28,
        eyebrowId=9,
        eyebrowColor=[float(brow_init[0]), float(brow_init[1]), float(brow_init[2]), 0.90],
        eyelashesId=6,
        eyelashesColor=[0.02, 0.02, 0.02, 1.0],
        pupilId=2,
        pupilColor=[float(pupil_init[0]), float(pupil_init[1]), float(pupil_init[2]), 1.0],
        blackId=0,
        blackColor=[0.04, 0.03, 0.03, 1.0],
        blackW=0.58,
        blackH=0.58,
        hlId=6,
        hlColor=[1.0, 1.0, 1.0, 1.0],
        whiteColor=[0.96, 0.96, 0.96, 1.0],
        whiteShadowScale=0.24,
    )
    try:
        from .face_metrics import dense_features
        df = dense_features(target_rgb)
        iris_ratio = float(df[9])  # iris_diam / eye_width (~0.45 in target)
        pw = float(np.clip(0.62 + (iris_ratio - 0.45) * 0.70, 0.56, 0.68))
        init_upd['pupilW'] = pw
        init_upd['pupilH'] = pw * 0.96
    except Exception:
        pass
    if apply_hair:
        init_upd.update(apply_hair)
    cur = set_appear(init_upd)

    # 3 closed-loop in-game color feedback iterations
    for _ in range(3):
        p = render_fn()
        r_rgb = image(p)
        try:
            rcol = sample_photo_colors(r_rgb)
        except ValueError:
            break

        upd = {}
        # 1. Skin color feedback (wide natural warm spread so golden-ivory skin never washes pale or clips)
        sc = np.array(cur['skinColor'][:3], dtype=np.float32)
        gain_skin = np.clip(goal_cheek / np.maximum(rcol['cheek'], 20.0), 0.72, 1.25)
        sc_new = np.clip(sc * (0.62 * gain_skin + 0.38), 0.38, 1.0)
        sc_mean = float(sc_new.mean())
        sc_new = np.clip(sc_new, max(0.38, sc_mean - 0.18), min(1.0, sc_mean + 0.18))
        upd['skinColor'] = [float(sc_new[0]), float(sc_new[1]), float(sc_new[2]), 1.0]

        # 2. Lip color feedback relative to rendered cheek
        desired_lip = rcol['cheek'] * lip_ratio
        lc = np.array(cur['lipColor'][:3], dtype=np.float32)
        gain_lip = np.clip(desired_lip / np.maximum(rcol['lip'], 20.0), 0.75, 1.32)
        lc_new = np.clip(lc * (0.62 * gain_lip + 0.38), 0.18, 0.95)
        upd['lipColor'] = [float(lc_new[0]), float(lc_new[1]), float(lc_new[2]), float(cur['lipColor'][3])]

        # 3. Iris color feedback (rich dark chocolate-brown iris)
        ic = np.array(cur['pupilColor'][:3], dtype=np.float32)
        goal_iris = np.clip(tcol['iris'] * 0.82, 22.0, 74.0)
        gain_iris = np.clip(goal_iris / np.maximum(rcol['iris'], 12.0), 0.72, 1.35)
        ic_new = np.clip(ic * (0.58 * gain_iris + 0.42), 0.14, 0.32)
        upd['pupilColor'] = [float(ic_new[0]), float(ic_new[1]), float(ic_new[2]), 1.0]

        # 4. Eyebrow color feedback (rich dark charcoal-brown matching East Asian black hair)
        bc = np.array(cur['eyebrowColor'][:3], dtype=np.float32)
        desired_brow = np.clip(rcol['cheek'] * brow_ratio * 0.65, 14.0, 56.0)
        gain_brow = np.clip(desired_brow / np.maximum(rcol['brow'], 15.0), 0.70, 1.25)
        bc_new = np.clip(bc * (0.55 * gain_brow + 0.45), 0.03, 0.10)
        upd['eyebrowColor'] = [float(bc_new[0]), float(bc_new[1]), float(bc_new[2]), 0.90]

        cur = set_appear(upd)
    return cur, tcol


_HAIR_RELOAD_KEYS = {
    'hairBackId', 'hairFrontId', 'hairSideId', 'hairColor',
    'hairSmoothness', 'hairMetallic', 'hairSpecular',
    'hairFrontPos', 'hairFrontRot', 'hairSidePos', 'hairSideRot',
}


def face_clip_pct(rgb):
    """Measure % of pixels inside the facial skin oval with any RGB channel >= 250."""
    h, w = rgb.shape[:2]
    res = detectors()[1].process(rgb).multi_face_landmarks or []
    if res:
        pts = np.array([(lm.x * w, lm.y * h) for lm in res[0].landmark], dtype=np.int32)
        oval = pts[[
            10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
            148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
        ]]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [oval], 1)
        roi = rgb[mask > 0]
    else:
        roi = rgb[int(h * 0.34):int(h * 0.70), int(w * 0.34):int(w * 0.66)].reshape(-1, 3)
    if len(roi) == 0:
        return 0.0
    return float((roi >= 250).any(axis=1).mean() * 100.0)


def calibrate_skin_exposure(target_rgb, cur_ap, render_fn, target_max_luma=194.0, max_iters=3):
    """Closed-loop exposure & highlight-clipping guard so bare HS2 skin sits in rich non-clipped [208..232] range."""
    tcol = sample_photo_colors(target_rgb)
    t_cheek_luma = float(tcol['cheek'] @ np.array([0.299, 0.587, 0.114], dtype=np.float32))
    goal_cheek = tcol['cheek'] * min(1.0, float(target_max_luma) / max(t_cheek_luma, 1.0))
    peak_c = float(goal_cheek.max())
    if peak_c > 228.0:
        goal_cheek = goal_cheek * (228.0 / peak_c)
    lip_ratio = tcol['lip'] / np.maximum(tcol['cheek'], 20.0)

    out_ap = dict(cur_ap)
    base_skin_upd = {
        'skinGloss': min(float(out_ap.get('skinGloss', 0.16)), 0.16),
        'skinMetallic': 0.0,
        'detailId': int(out_ap.get('detailId', 0)),
        'detailPower': float(out_ap.get('detailPower', 0.0)),
    }
    out_ap.update(base_skin_upd)
    set_appear(base_skin_upd)

    last_cheek = goal_cheek.tolist()
    last_clip = 0.0
    for it in range(max(1, int(max_iters))):
        p = render_fn(f'v3_exp_{it}')
        r_rgb = image(p)
        last_clip = face_clip_pct(r_rgb)
        try:
            rcol = sample_photo_colors(r_rgb)
        except ValueError:
            break
        last_cheek = [round(float(x), 1) for x in rcol['cheek']]
        max_diff = float(np.max(np.abs(rcol['cheek'] - goal_cheek)))
        if last_clip <= 1.2 and max_diff <= 6.5:
            break

        sc = np.array(out_ap.get('skinColor', [0.85, 0.76, 0.65, 1.0])[:3], dtype=np.float32)
        gain = np.clip(goal_cheek / np.maximum(rcol['cheek'], 20.0), 0.70, 1.22)
        if last_clip > 4.0:
            gain = gain * 0.90
        sc_new = np.clip(sc * (0.65 * gain + 0.35), 0.38, 1.0)
        sc_mean = float(sc_new.mean())
        sc_new = np.clip(sc_new, max(0.38, sc_mean - 0.18), min(1.0, sc_mean + 0.18))

        desired_lip = rcol['cheek'] * lip_ratio
        lc = np.array(out_ap.get('lipColor', [0.75, 0.52, 0.50, 0.56]), dtype=np.float32)
        gain_l = np.clip(desired_lip / np.maximum(rcol['lip'], 20.0), 0.75, 1.28)
        lc_rgb = np.clip(lc[:3] * (0.62 * gain_l + 0.38), 0.18, 0.95)
        lc_alpha = float(lc[3]) if len(lc) > 3 else 0.56

        upd = {
            'skinColor': [round(float(x), 4) for x in sc_new] + [1.0],
            'lipColor': [round(float(x), 4) for x in lc_rgb] + [lc_alpha],
        }
        out_ap.update(upd)
        set_appear(upd)
    else:
        p = render_fn(f'v3_exp_{max_iters}')
        r_rgb = image(p)
        last_clip = face_clip_pct(r_rgb)
        try:
            last_cheek = [round(float(x), 1) for x in sample_photo_colors(r_rgb)['cheek']]
        except ValueError:
            pass

    return out_ap, dict(
        goal_cheek=[round(float(x), 1) for x in goal_cheek],
        cheek_rgb=last_cheek,
        clip_pct=round(float(last_clip), 2),
        skin_color=out_ap.get('skinColor'),
    )


def optimize_appearance_assets(target_rgb, cur_ap, render_ap_fn, fast=False):
    """Coordinate search over verified vanilla brows/lashes/pupils/lips maximizing Dual-Identity."""
    from . import identity
    emb_t = identity.dual_embedding(target_rgb)
    if emb_t is None:
        return dict(cur_ap), {}

    hair_keys = {'hairBackId', 'hairFrontId', 'hairSideId', 'hairColor'}
    best_ap = dict(cur_ap)
    evals = 0
    changes = []

    def _nohair(ap):
        return {k: v for k, v in ap.items() if k not in hair_keys}

    def evaluate(ap_dict):
        nonlocal evals
        idx = evals
        evals += 1
        p = render_ap_fn(idx, _nohair(ap_dict))
        r_rgb = image(p)
        emb_r = identity.dual_embedding(r_rgb)
        sim = identity.dual_similarity(emb_r, emb_t)
        if sim is None:
            return -10.0, dict(sface=0.0, arcface=0.0, ensemble=0.0), 0.0
        reg = identity.regional_scores(target_rgb, r_rgb)
        reg_mean = (reg['eyes'] + reg['nose'] + reg['mouth']) / 3.0 if reg else 0.0
        obj = float(sim['ensemble']) + 0.08 * reg_mean
        return obj, sim, reg_mean

    best_obj, init_sim, init_reg = evaluate(best_ap)
    best_sim = dict(init_sim)
    best_reg = init_reg

    def sweep(group_name, cands):
        nonlocal best_ap, best_obj, best_sim, best_reg
        picked = None
        for tag, upd in cands:
            cand = dict(best_ap)
            cand.update(upd)
            if all(cand.get(k) == best_ap.get(k) for k in upd):
                continue
            obj, sim, reg_m = evaluate(cand)
            if obj > best_obj + 0.0020:
                best_obj, best_sim, best_reg = obj, sim, reg_m
                best_ap = cand
                picked = f'{group_name}={tag}'
        if picked:
            changes.append(picked)

    detail_vals = [(0, 0.0), (14, 0.12)] if fast else [(0, 0.0), (14, 0.12), (14, 0.22), (6, 0.14)]
    sweep('detail', [(f'{d}/{p:.2f}', dict(detailId=d, detailPower=p)) for d, p in detail_vals])

    lash_vals = [6, 3, 0] if fast else [6, 3, 0, 5, 7]
    sweep('eyelashesId', [(str(v), dict(eyelashesId=v)) for v in lash_vals])

    brow_vals = [9, 0, 6, 11] if fast else [9, 0, 6, 11, 16, 17, 5, 8]
    sweep('eyebrowId', [(str(v), dict(eyebrowId=v)) for v in brow_vals])

    bc = list(best_ap.get('eyebrowColor', [0.06, 0.05, 0.05, 0.90]))
    b_alphas = [0.78, 0.92] if fast else [0.72, 0.86, 0.96]
    sweep('browAlpha', [(f'{a:.2f}', dict(eyebrowColor=[bc[0], bc[1], bc[2], a])) for a in b_alphas])

    pupil_vals = [2, 23, 0] if fast else [2, 23, 0, 7, 8, 25]
    sweep('pupilId', [(str(v), dict(pupilId=v)) for v in pupil_vals])

    hl_vals = [6, 7, 44] if fast else [6, 7, 13, 44, 0]
    sweep('hlId', [(str(v), dict(hlId=v)) for v in hl_vals])

    pw_vals = [0.59, 0.64, 0.69] if fast else [0.56, 0.61, 0.66, 0.71]
    sweep('pupilW', [(f'{pw:.2f}', dict(pupilW=pw, pupilH=round(pw * 0.96, 4))) for pw in pw_vals])

    py_vals = [0.45, 0.50, 0.55] if fast else [0.42, 0.47, 0.52, 0.57]
    sweep('pupilY', [(f'{py:.2f}', dict(pupilY=py)) for py in py_vals])

    lip_vals = [1, 4, 8] if fast else [1, 4, 8, 3, 0, 2]
    sweep('lipId', [(str(v), dict(lipId=v)) for v in lip_vals])

    lc = list(best_ap.get('lipColor', [0.75, 0.52, 0.50, 0.56]))
    lip_styles = [(0.45, 0.22), (0.60, 0.32)] if fast else [(0.42, 0.20), (0.55, 0.28), (0.68, 0.42)]
    sweep('lipStyle', [(f'{a:.2f}/{g:.2f}', dict(lipColor=[lc[0], lc[1], lc[2], a], lipGloss=g)) for a, g in lip_styles])

    if not fast:
        sweep('eyeshadow', [
            (f'{sid}/{a:.2f}', dict(eyeshadowId=sid, eyeshadowColor=[0.36, 0.25, 0.22, a]))
            for sid, a in [(0, 0.0), (24, 0.15), (1, 0.14)]
        ])

    render_ap_fn(evals, _nohair(best_ap))
    return best_ap, dict(
        before_sim=float(init_sim['ensemble']),
        after_sim=float(best_sim['ensemble']),
        before_sface=float(init_sim['sface']),
        after_sface=float(best_sim['sface']),
        before_arcface=float(init_sim['arcface']),
        after_arcface=float(best_sim['arcface']),
        before_reg=float(init_reg),
        after_reg=float(best_reg),
        evals=evals,
        changes=changes,
    )


def makeup_proposals(cur, whitelist=None, rng=None):
    """Generate 8 realistic makeup/iris/brow/lash combinations for the 9-grid."""
    wl = whitelist or load_whitelist()
    rng = rng or np.random.default_rng()

    def pick(key, cur_val):
        pool = [x for x in wl.get(key, [cur_val])[:12] if x != cur_val]
        return int(rng.choice(pool)) if pool else int(cur_val)

    lc = list(cur['lipColor'])
    pc = list(cur['pupilColor'])
    bc = list(cur['eyebrowColor'])

    variants = [
        ('自然眉睫', dict(eyebrowId=pick('eyebrowId', cur['eyebrowId']), eyelashesId=pick('eyelashesId', cur['eyelashesId']))),
        ('清透瞳孔', dict(pupilId=pick('pupilId', cur['pupilId']), blackW=0.52, blackH=0.52, hlColor=[1.0, 1.0, 1.0, 0.96])),
        ('暖棕瞳韵', dict(pupilId=pick('pupilId', cur['pupilId']), pupilColor=[min(0.68, pc[0] * 1.25), min(0.55, pc[1] * 1.2), min(0.48, pc[2] * 1.15), 1.0], blackW=0.56, blackH=0.56)),
        ('水润唇彩', dict(lipId=pick('lipId', cur['lipId']), lipGloss=0.85, lipColor=[lc[0], lc[1], lc[2], min(0.85, lc[3] + 0.12)])),
        ('雾面柔唇', dict(lipId=pick('lipId', cur['lipId']), lipGloss=0.25, lipColor=[lc[0], lc[1] * 0.96, lc[2] * 0.96, max(0.38, lc[3] - 0.12)])),
        ('明眸高光', dict(hlId=pick('hlId', cur['hlId']), hlColor=[1.0, 1.0, 1.0, 0.98], whiteShadowScale=0.35)),
        ('柔眉淡妆', dict(eyebrowId=pick('eyebrowId', cur['eyebrowId']), eyebrowColor=[min(0.38, bc[0] * 1.25), min(0.35, bc[1] * 1.25), min(0.32, bc[2] * 1.25), 1.0], cheekColor=[0.90, 0.56, 0.54, 0.30])),
        ('综合妆容', dict(eyebrowId=pick('eyebrowId', cur['eyebrowId']), eyelashesId=pick('eyelashesId', cur['eyelashesId']), pupilId=pick('pupilId', cur['pupilId']), hlId=pick('hlId', cur['hlId']), lipId=pick('lipId', cur['lipId']))),
    ]
    return variants
