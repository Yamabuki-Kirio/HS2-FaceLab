"""V3 Project Orchestration: Stage Checkpoints, Specialized Stages, Rollback, Multi-Angle & BodyLab Merger."""
import json
import shutil
import time
import uuid
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from tools.client import WORK, request
from . import maker, appearance, face_v2, face_overlay, eye_studio, hair_head, brow_studio, v3_scoring, regions, identity
from .vision import detectors, image, analyze

HAIR_DB_PATH = Path(__file__).resolve().parents[1] / 'models' / 'hair_db.json'
ANGLES = [('0° 正脸', 0.0, 0.0), ('+25° 右侧', 25.0, 0.0), ('-25° 左侧', -25.0, 0.0), ('+58° 大侧', 58.0, -3.0)]


def default_v3_state():
    return dict(
        version=3,
        toggles=dict(bones_locked=True, eyes=True, hair=True, brows=True, soft_tissue=True, overlay=True, v4_materials=True),
        weights=dict(skin=0.80, eye=0.88, lip=0.80, shadow_lift=0.14, brow=0.82),
        checkpoints=[],
        user_picks=[],
        angles={},
    )


def load_v3_state(folder):
    p = Path(folder) / 'v3_state.json'
    if not p.exists():
        st = default_v3_state()
        save_v3_state(folder, st)
        return st
    st = json.loads(p.read_text(encoding='utf8'))
    d = default_v3_state()
    for k, v in d.items():
        if k not in st:
            st[k] = v
    return st


def save_v3_state(folder, state):
    p = Path(folder) / 'v3_state.json'
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(p)


def record_checkpoint(proj, stage, cid, round_idx, meta=None):
    st = load_v3_state(proj.folder)
    cps = [c for c in st['checkpoints'] if c.get('stage') != stage]
    cps.append(dict(stage=stage, cid=cid, round_idx=int(round_idx), ts=round(time.time(), 1), meta=meta or {}))
    st['checkpoints'] = cps
    save_v3_state(proj.folder, st)
    return st


def rollback_stage(proj, stage_name=None):
    st = load_v3_state(proj.folder)
    cps = st.get('checkpoints', [])
    if not cps:
        if proj.data['cursor'] > 0:
            proj.back()
        return None
    if stage_name is None:
        # Roll back to the stage immediately before the latest checkpoint
        idx = max(0, len(cps) - 2)
    else:
        matches = [k for k, c in enumerate(cps) if c.get('stage') == stage_name]
        if not matches:
            return None
        idx = matches[-1]
    target = cps[idx]
    st['checkpoints'] = cps[:idx + 1]
    save_v3_state(proj.folder, st)
    r_idx = max(0, min(len(proj.data['rounds']) - 1, int(target['round_idx'])))
    proj.data['cursor'] = r_idx
    if target.get('cid') and target['cid'] in proj.current['ids']:
        proj.current['selected'] = [target['cid']]
    proj.save()
    return target


def _active_seed(proj):
    """Return active candidate (x, z, ab30, ap, eye_u, brow_u, hs, ov, parent_id) or initialize bone+appear."""
    if not proj.current:
        proj.advance(explore=False, locks=(), abmx=False)
        if proj.data.get('head_id') in (1, 2):
            proj.advance_deep_refine()
    r = proj.current
    cid = (r['selected'][0] if r.get('selected') else r.get('best')) or r['ids'][0]
    src = proj.item(cid)
    x = np.array(src['values'], dtype=np.float32)
    z = np.array(src.get('extras', np.zeros(11, np.float32)), dtype=np.float32)
    ab30 = {k: np.array(v, dtype=np.float32) for k, v in src['abmx30'].items()} if src.get('abmx30') else {}
    ap = dict(src.get('appear') or {})
    eye_u = (proj.folder / src['eye_under']['file']) if src.get('eye_under') else None
    brow_u = (proj.folder / src['brow_under']['file']) if src.get('brow_under') else None
    hs = list(src.get('headscale') or [1.0, 1.0, 1.0])
    ov = src.get('overlay')
    h_ab = src.get('hair_abmx') or {}
    return cid, x, z, ab30, ap, eye_u, brow_u, hs, ov, h_ab


def _copy_asset(src_path, folder, prefix):
    if src_path is None:
        return None
    src_path = Path(src_path)
    if not src_path.exists():
        return None
    name = f'{prefix}_{uuid.uuid4().hex[:12]}.png'
    dst = Path(folder) / name
    shutil.copyfile(src_path, dst)
    from .project import digest
    return dict(file=name, hash=digest(dst))


def _active_eye_over(proj, cid):
    src = proj.item(cid)
    return (proj.folder / src['eye_over']['file']) if src.get('eye_over') else None


def _ensure_abmx_init(ab30):
    if ab30:
        return ab30
    return face_v2.read_face_abmx()


def _sync_appear_session(proj, cid, x, z, ab30, ap, eye_u=None, brow_u=None, hs=None, ov=None, hair_abmx=None, eye_o=None):
    request('faceoverlay', 'clearall')
    request('headscale', 'reset')
    hair_head.reset_hair_abmx(request_fn=request)
    if ap:
        ap_eff = dict(ap)
        ap_eff['eyebrowLayout'] = [float(v) for v in z[:4]]
        ap_eff['eyebrowTilt'] = float(z[4])
        appearance.set_appear(ap_eff)
        time.sleep(0.50)
    else:
        maker.extras(z)
    if ab30:
        face_v2.apply_face_abmx(ab30)
    if hs and hs != [1.0, 1.0, 1.0]:
        request('headscale', f'{hs[0]:.4f},{hs[1]:.4f},{hs[2]:.4f}')
    if hair_abmx and (not ap or int(ap.get('hairFrontId', 0)) != 0):
        hair_head.apply_hair_abmx(hair_abmx, request_fn=request)
    if eye_u:
        face_overlay.set_overlay(Path(eye_u), mode='eyeunder')
    if eye_o:
        face_overlay.set_overlay(Path(eye_o), mode='eyeover')
    if brow_u:
        face_overlay.set_overlay(Path(brow_u), mode='eyebrow')
    if ov:
        face_overlay.set_overlay(proj.folder / ov['file'], mode=ov['mode'])


def _append_round(proj, parent, ids, seed, focus_name, t0, peak):
    prev = proj.current
    first = prev['first'] if prev and prev['depth'] > 1 else parent
    proj.data['rounds'].append(dict(
        ids=ids,
        selected=[ids[0]],
        best=ids[0],
        first=first,
        previous=proj.data['cursor'],
        depth=(prev['depth'] + 1) if prev else 1,
        seed=seed,
        locks=list(regions.GROUPS),
        abmx=False,
        focus=focus_name,
        seconds=round(time.monotonic() - t0, 2),
        peakMiB=max(peak or [0]),
        explore=False,
    ))
    proj.data['cursor'] = len(proj.data['rounds']) - 1
    proj.save()


def run_eyes_stage(proj, freeze_bones=True, auto_single=False):
    from .project import digest, memory, uid
    t0 = time.monotonic()
    parent, x, z, ab30, ap, _, brow_u, hs, ov, h_ab = _active_seed(proj)
    target_rgb = image(proj.folder / 'target.png')
    stage_dir = proj.folder / 'v3_eyes_tmp'
    stage_dir.mkdir(exist_ok=True)
    seed = uuid.uuid4().int >> 96
    s0_vec = np.array(proj.data.get('s0_init', x.tolist()), dtype=np.float32)

    with maker.session(proj.iris_template(proj.iris(parent))):
        ab_use = _ensure_abmx_init(ab30)
        ap_use = ap if ap else appearance.read_appear()
        _sync_appear_session(proj, parent, x, z, ab_use, ap_use, eye_u=None, brow_u=brow_u, hs=hs, ov=None, hair_abmx=h_ab)
        ap_use, _exp_diag = appearance.calibrate_skin_exposure(
            target_rgb,
            ap_use,
            lambda tag: maker.render(f'v3p_exp_{uid()}', x, 0.16),
        )
        proj.report('V3 眼神专调 · 正在匹配虹膜质感与视线')
        best_s, best_ab, best_ap, eye_u_p, eye_o_p, info = eye_studio.optimize_eyes_live(
            target_rgb,
            x,
            ab_use,
            ap_use,
            s0_vec,
            lambda tag, s, delay: maker.render(f'v3p_e_{uid()}', s, delay),
            face_v2.apply_face_abmx,
            stage_dir,
            eval_hair_ap=ap_use,
            freeze_bones=freeze_bones,
        )
        grid = json.loads((stage_dir / 'eye_grid' / 'grid.json').read_text(encoding='utf8'))
        ids, peak = [], []
        u_cache = {}
        o_cache = {}
        hair_keys = {'hairBackId', 'hairFrontId', 'hairSideId', 'hairColor', 'hairSmoothness', 'hairMetallic', 'hairSpecular',
                     'hairFrontPos', 'hairFrontRot', 'hairFrontSpread', 'hairSidePos', 'hairSideRot'}
        hair_part = {hk: ap_use[hk] for hk in hair_keys if hk in ap_use}
        entries = grid[:1] if auto_single else grid[:9]
        for k, ent in enumerate(entries):
            proj.check()
            ap_item = {**ent['ap'], **hair_part}
            u_str = ent.get('u_png')
            if u_str and u_str not in u_cache:
                u_cache[u_str] = _copy_asset(u_str, proj.folder, 'eye_u')
            eu_rec = u_cache.get(u_str)
            o_str = ent.get('o_png')
            if o_str and o_str not in o_cache:
                o_cache[o_str] = _copy_asset(o_str, proj.folder, 'eye_o')
            eo_rec = o_cache.get(o_str)
            cid = proj.capture(
                np.array(ent['sliders'], dtype=np.float32),
                [parent],
                seed,
                '眼神首选' if k == 0 else ent['tag'][:12],
                z,
                abmx30=best_ab,
                appear=ap_item,
                overlay=ov,
                eye_under=eu_rec,
                eye_over=eo_rec,
                brow_under=_copy_asset(brow_u, proj.folder, 'brow_u') if brow_u else None,
                headscale=hs,
                hair_abmx=h_ab if h_ab else None,
            )
            ids.append(cid)
            peak.append(memory() or 0)
        hair_head.reset_hair_abmx(request_fn=request)
        request('faceoverlay', 'clearall')
        request('headscale', 'reset')

    _append_round(proj, parent, ids, seed, '眼神专调', t0, peak)
    record_checkpoint(proj, 'eyes', ids[0], proj.data['cursor'], meta={'changes': info.get('changes', [])})
    return ids[0], info


def run_hair_stage(proj, auto_single=False):
    from .project import memory, uid
    if not HAIR_DB_PATH.exists():
        raise FileNotFoundError(f'请先构建本地发型库: {HAIR_DB_PATH}')
    t0 = time.monotonic()
    parent, x, z, ab30, ap, eye_u, brow_u, _, ov, _ = _active_seed(proj)
    eye_o = _active_eye_over(proj, parent)
    target_rgb = image(proj.folder / 'target.png')
    stage_dir = proj.folder / 'v3_hair_tmp'
    stage_dir.mkdir(exist_ok=True)
    seed = uuid.uuid4().int >> 96

    with maker.session(proj.iris_template(proj.iris(parent))):
        ab_use = _ensure_abmx_init(ab30)
        ap_use = ap if ap else appearance.read_appear()
        _sync_appear_session(proj, parent, x, z, ab_use, ap_use, eye_u=eye_u, brow_u=brow_u, hs=[1.0, 1.0, 1.0], ov=ov, hair_abmx=None, eye_o=eye_o)
        proj.report('V3 发型头型 · 正在检索本机发型库与头包脸比例')
        best_s, best_ab, best_ap, best_hs, info = hair_head.optimize_head_hair_live(
            target_rgb,
            x,
            ab_use,
            ap_use,
            eye_u,
            HAIR_DB_PATH,
            lambda tag, s, delay: maker.render(f'v3p_h_{uid()}', s, delay),
            face_v2.apply_face_abmx,
            request,
            stage_dir,
        )
        grid = json.loads((stage_dir / 'hair_grid' / 'grid.json').read_text(encoding='utf8'))
        ids, peak = [], []
        eu_rec = _copy_asset(eye_u, proj.folder, 'eye_u') if eye_u else None
        eo_rec = _copy_asset(eye_o, proj.folder, 'eye_o') if eye_o else None
        bu_rec = _copy_asset(brow_u, proj.folder, 'brow_u') if brow_u else None
        best_hair_abmx = info.get('hair_abmx') or {}
        # Ensure index 0 uses best hair + refined headscale/framing + hairline ABMX!
        cands = [dict(tag='头型发型首选', ap=best_ap, hs=best_hs, hab=best_hair_abmx)]
        for ent in grid:
            if len(cands) >= 9:
                break
            if (ent['hairBackId'], ent['hairFrontId'], ent['hairSideId']) == (best_ap['hairBackId'], best_ap['hairFrontId'], best_ap['hairSideId']) and len(cands) == 1:
                continue
            cands.append(dict(tag=f"B{ent['hairBackId']} F{ent['hairFrontId']} S{ent['hairSideId']}", ap=ent['ap'], hs=ent.get('headscale', best_hs), hab={}))

        entries_h = cands[:1] if auto_single else cands[:9]
        for k, ent in enumerate(entries_h):
            proj.check()
            cid = proj.capture(
                best_s,
                [parent],
                seed,
                ent['tag'][:14],
                z,
                abmx30=best_ab,
                appear=ent['ap'],
                overlay=ov,
                eye_under=eu_rec,
                eye_over=eo_rec,
                brow_under=bu_rec,
                headscale=ent['hs'],
                hair_abmx=ent['hab'],
            )
            ids.append(cid)
            peak.append(memory() or 0)
        hair_head.reset_hair_abmx(list(best_hair_abmx.keys()), request_fn=request)
        request('faceoverlay', 'clearall')
        request('headscale', 'reset')

    _append_round(proj, parent, ids, seed, '头型与发型', t0, peak)
    record_checkpoint(proj, 'hair', ids[0], proj.data['cursor'], meta={'headscale': best_hs, 'hair_abmx': best_hair_abmx, 'changes': info.get('changes', [])})
    return ids[0], info


def run_brows_stage(proj, auto_single=False):
    from .project import memory, uid
    t0 = time.monotonic()
    parent, x, z, ab30, ap, eye_u, _, hs, ov, h_ab = _active_seed(proj)
    eye_o = _active_eye_over(proj, parent)
    target_rgb = image(proj.folder / 'target.png')
    stage_dir = proj.folder / 'v3_brow_tmp'
    stage_dir.mkdir(exist_ok=True)
    seed = uuid.uuid4().int >> 96

    with maker.session(proj.iris_template(proj.iris(parent))):
        ab_use = _ensure_abmx_init(ab30)
        ap_use = ap if ap else appearance.read_appear()
        _sync_appear_session(proj, parent, x, z, ab_use, dict(ap_use, hairFrontId=0, hairSideId=0), eye_u=eye_u, brow_u=None, hs=hs, ov=ov, hair_abmx=None, eye_o=eye_o)
        proj.report('V3 眉毛专调 · 正在解耦眉形并优选写实眉型')
        best_ap_open, best_z, best_brow_p, info = brow_studio.optimize_eyebrows_live(
            target_rgb, dict(ap_use, hairFrontId=0, hairSideId=0), z, ab_use, x,
            lambda tag, s, delay: maker.render(f'v3p_b_{uid()}', s, delay),
            face_v2.apply_face_abmx, stage_dir,
        )
        hair_keys = {'hairBackId', 'hairFrontId', 'hairSideId', 'hairColor', 'hairSmoothness', 'hairMetallic', 'hairSpecular',
                     'hairFrontPos', 'hairFrontRot', 'hairFrontSpread', 'hairSidePos', 'hairSideRot'}
        hair_part = {hk: ap_use[hk] for hk in hair_keys if hk in ap_use}
        ap_win = {**best_ap_open, **hair_part}
        eu_rec = _copy_asset(eye_u, proj.folder, 'eye_u') if eye_u else None
        eo_rec = _copy_asset(eye_o, proj.folder, 'eye_o') if eye_o else None
        bu_synth = _copy_asset(stage_dir / 'v3_eyebrow_under.png', proj.folder, 'brow_u')
        bu_win = bu_synth if best_brow_p is not None else None

        bcol = np.array(ap_win.get('eyebrowColor', [0.35, 0.28, 0.24, 1.0])[:3], np.float32)
        variants = [
            ('最佳眉形', ap_win, best_z, bu_win),
            ('原生柔和眉', dict(ap_use, eyebrowId=ap_use.get('eyebrowId', 2)), z, None),
            ('独立描眉 · 浅灰棕', dict(ap_win, eyebrowId=0, eyebrowColor=[round(float(np.clip(c * 1.45, 0.08, 0.72)), 3) for c in bcol] + [1.0]), best_z, bu_synth),
            ('独立描眉 · 自然深棕', dict(ap_win, eyebrowId=0, eyebrowColor=[round(float(np.clip(c * 1.15, 0.06, 0.70)), 3) for c in bcol] + [1.0]), best_z, bu_synth),
            ('原生眉上移', dict(ap_use), np.clip(best_z + np.array([0, 0.06, 0, 0, 0, 0, 0, 0, 0, 0, 0], np.float32), 0, 1.15), None),
            ('原生眉下移', dict(ap_use), np.clip(best_z + np.array([0, -0.06, 0, 0, 0, 0, 0, 0, 0, 0, 0], np.float32), 0, 1.15), None),
            ('原生眉细长', dict(ap_use), np.clip(best_z + np.array([0, 0, 0.06, -0.06, 0, 0, 0, 0, 0, 0, 0], np.float32), 0, 1.15), None),
            ('原生眉减浓', dict(ap_use, eyebrowColor=[round(float(np.clip(c * 1.18, 0.08, 0.75)), 3) for c in bcol] + [1.0]), best_z, None),
            ('原生眉加深', dict(ap_use, eyebrowColor=[round(float(np.clip(c * 0.78, 0.04, 0.65)), 3) for c in bcol] + [1.0]), best_z, None),
        ]
        ids, peak = [], []
        entries_b = variants[:1] if auto_single else variants
        for lbl, ap_v, z_v, bu_v in entries_b:
            proj.check()
            cid = proj.capture(x, [parent], seed, lbl, z_v, abmx30=ab_use, appear=ap_v, overlay=ov, eye_under=eu_rec, eye_over=eo_rec, brow_under=bu_v, headscale=hs, hair_abmx=h_ab if h_ab else None)
            ids.append(cid)
            peak.append(memory() or 0)
        hair_head.reset_hair_abmx(request_fn=request)
        request('faceoverlay', 'clearall')
        request('headscale', 'reset')

    _append_round(proj, parent, ids, seed, '眉毛专调', t0, peak)
    record_checkpoint(proj, 'brows', ids[0], proj.data['cursor'], meta={'changes': info.get('changes', [])})
    return ids[0], info


def _estimate_lip_gloss(target_rgb):
    """Estimate natural lip specular gloss in [0.06, 0.28] directly from target portrait lips."""
    res = detectors()[1].process(target_rgb).multi_face_landmarks or []
    if not res:
        return 0.16
    h, w = target_rgb.shape[:2]
    pts = np.array([(lm.x * w, lm.y * h) for lm in res[0].landmark], dtype=np.float32)
    lip_pts = np.round(pts[[61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]]).astype(np.int32)
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m, [lip_pts], 1)
    if not np.any(m > 0):
        return 0.16
    l_cie = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) / 2.55
    vals = l_cie[m > 0]
    spec = float(np.percentile(vals, 95) - np.percentile(vals, 50))
    return round(float(np.clip(0.05 + (spec - 6.0) / 110.0, 0.06, 0.28)), 3)


def run_proportion_guard_fix(proj):
    """Targeted single-axis guard fix ONLY if 3-thirds / 5-eyes proportion_guard_ok is False."""
    from . import visual_audit
    from .project import memory, uid
    parent, x, z, ab30, ap, eye_u, brow_u, hs, ov, h_ab = _active_seed(proj)
    eye_o = _active_eye_over(proj, parent)
    target_rgb = image(proj.folder / 'target.png')
    t_vp = visual_audit.extract_visual_profile(target_rgb)

    with maker.session(proj.iris_template(proj.iris(parent))):
        ab_use = _ensure_abmx_init(ab30)
        ap_use = ap if ap else appearance.read_appear()
        _sync_appear_session(proj, parent, x, z, ab_use, ap_use, eye_u=eye_u, brow_u=brow_u, hs=hs, ov=ov, hair_abmx=h_ab, eye_o=eye_o)
        p_base = maker.render(f'v3p_pg_base_{uid()}', x, 0.18)
        c_vp = visual_audit.extract_visual_profile(image(p_base))
        cmp0 = visual_audit.compare_visual_profiles(t_vp, c_vp)
        near_border = bool(
            abs(float(cmp0['deltas'].get('eye_to_chin', 0.0))) > 0.048
            or abs(float(cmp0['deltas'].get('mid_third', 0.0))) > 0.040
            or abs(float(cmp0['deltas'].get('lower_third', 0.0))) > 0.040
        )
        if cmp0['proportion_guard_ok'] and (not near_border):
            request('faceoverlay', 'clearall')
            request('headscale', 'reset')
            return parent, dict(skipped=True, guard_ok=True)

        emb_t = identity.dual_embedding(target_rgb)
        base_ens = float((identity.dual_similarity(identity.dual_embedding(image(p_base)), emb_t) or {'ensemble': 0.0})['ensemble'])
        best_x = x.copy()
        best_cmp = cmp0
        best_gscore = float(cmp0['scores']['proportion_guard_score'])
        changes = []

        # Ordered targeted axes paired with the exact guard delta they govern (Assembly-CSharp indices)
        axes = [
            ('intercanthal', 0.032, 20, -1.0, (0.08, 0.16)),  # ssEyeX
            ('eye_width', 0.028, 22, 1.0, (0.08, 0.16)),     # ssEyeW
            ('mid_third', 0.040, 19, -1.0, (0.08, 0.16)),    # ssEyeY
            ('mid_third', 0.040, 32, 1.0, (0.08, 0.16)),     # ssNoseAllY
            ('lower_third', 0.040, 6, 1.0, (0.08, 0.16)),    # ssChinY
            ('lower_third', 0.040, 9, -1.0, (0.08, 0.16)),   # ssChinLowY
            ('eye_to_chin', 0.048, 11, 1.0, (0.10, 0.20)),   # ssChinTipY
            ('eye_to_chin', 0.048, 6, 1.0, (0.10, 0.20)),    # ssChinY
        ]
        for key, tol, s_idx, _, steps in axes:
            cur_d = float(best_cmp['deltas'].get(key, 0.0))
            if abs(cur_d) <= tol:
                continue
            for sgn in (-1.0, 1.0):
                for st in steps:
                    cand_x = best_x.copy()
                    cand_x[s_idx] = float(np.clip(best_x[s_idx] + sgn * st, 0.04, 0.96))
                    if abs(cand_x[s_idx] - best_x[s_idx]) < 1e-4:
                        continue
                    pr_p = maker.render(f'v3p_pg_{s_idx}_{uid()}', cand_x, 0.16)
                    rr = image(pr_p)
                    ens = float((identity.dual_similarity(identity.dual_embedding(rr), emb_t) or {'ensemble': 0.0})['ensemble'])
                    c_r = visual_audit.compare_visual_profiles(t_vp, visual_audit.extract_visual_profile(rr))
                    ens_min = base_ens - (0.025 if ((not best_cmp['proportion_guard_ok']) and c_r['proportion_guard_ok']) else 0.015)
                    if ens < ens_min:
                        continue
                    new_d = abs(float(c_r['deltas'].get(key, 0.0)))
                    if new_d < abs(float(best_cmp['deltas'].get(key, 0.0))) - 0.004 and float(c_r['scores']['proportion_guard_score']) >= best_gscore - 0.005:
                        best_x, best_cmp, best_gscore = cand_x, c_r, float(c_r['scores']['proportion_guard_score'])
                        changes.append(f's{s_idx}={cand_x[s_idx]:.2f}')
            if best_cmp['proportion_guard_ok'] and abs(float(best_cmp['deltas'].get('eye_to_chin', 0.0))) <= 0.048:
                break

        if not changes:
            hair_head.reset_hair_abmx(request_fn=request)
            request('faceoverlay', 'clearall')
            request('headscale', 'reset')
            return parent, dict(skipped=True, guard_ok=best_cmp['proportion_guard_ok'])

        seed = uuid.uuid4().int >> 96
        eu_rec = _copy_asset(eye_u, proj.folder, 'eye_u') if eye_u else None
        eo_rec = _copy_asset(eye_o, proj.folder, 'eye_o') if eye_o else None
        bu_rec = _copy_asset(brow_u, proj.folder, 'brow_u') if brow_u else None
        cid = proj.capture(
            best_x, [parent], seed, '比例护栏校正', z,
            abmx30=ab_use, appear=ap_use, overlay=ov, eye_under=eu_rec, eye_over=eo_rec, brow_under=bu_rec, headscale=hs,
            hair_abmx=h_ab if h_ab else None,
        )
        peak = [memory() or 0]
        hair_head.reset_hair_abmx(request_fn=request)
        request('faceoverlay', 'clearall')
        request('headscale', 'reset')

    _append_round(proj, parent, [cid], seed, '比例护栏校正', time.monotonic(), peak)
    record_checkpoint(proj, 'proportion_guard', cid, proj.data['cursor'], meta={'changes': changes, 'guard_ok': best_cmp['proportion_guard_ok']})
    return cid, dict(changes=changes, guard_ok=best_cmp['proportion_guard_ok'])


def run_overlay_stage(proj, weights=None, auto_mode=False):
    from .project import digest, memory, uid
    t0 = time.monotonic()
    st = load_v3_state(proj.folder)
    w = dict(st['weights'])
    if weights:
        w.update(weights)
    st['weights'] = w
    save_v3_state(proj.folder, st)

    parent, x, z, ab30, ap, eye_u, brow_u, hs, _, h_ab = _active_seed(proj)
    eye_o = _active_eye_over(proj, parent)
    target_rgb = image(proj.folder / 'target.png')
    hair_prof = hair_head.extract_head_hair_profile(target_rgb)
    seed = uuid.uuid4().int >> 96

    sk, ey, lp, sh = float(w['skin']), float(w['eye']), float(w['lip']), float(w['shadow_lift'])
    br = float(w.get('brow', 0.75))
    if auto_mode:
        presets = [
            ('当前配置', sk, ey, lp, sh, br),
            ('柔光清透', max(0.58, sk - 0.08), ey, lp, min(0.62, max(sh + 0.25, 0.48)), br),
            ('纯粹眉眼解耦', sk, ey, lp, sh, 0.0),
        ]
    else:
        presets = [
            ('当前配置', sk, ey, lp, sh, br),
            ('轻透自然', max(0.45, sk - 0.14), max(0.72, ey - 0.08), max(0.54, lp - 0.10), min(0.65, sh + 0.08), br),
            ('高保真平衡', min(0.84, sk + 0.06), min(0.92, ey + 0.04), min(0.82, lp + 0.04), sh, min(0.85, br + 0.05)),
            ('柔光清透', max(0.58, sk - 0.08), ey, lp, min(0.62, max(sh + 0.25, 0.48)), br),
            ('眼唇强化', max(0.55, sk - 0.06), min(0.94, ey + 0.06), min(0.85, lp + 0.08), sh, br),
            ('浅阴影减龄', sk, ey, lp, min(0.75, sh + 0.22), br),
            ('纯粹眉眼解耦', sk, ey, lp, sh, 0.0),
            ('全脸高融合', min(0.86, sk + 0.10), min(0.94, ey + 0.05), min(0.84, lp + 0.06), max(0.28, sh - 0.08), 0.82),
        ]

    with maker.session(proj.iris_template(proj.iris(parent))):
        ab_use = _ensure_abmx_init(ab30)
        ap_use = ap if ap else appearance.read_appear()
        hair_keys = {'hairBackId', 'hairFrontId', 'hairSideId', 'hairColor', 'hairSmoothness', 'hairMetallic', 'hairSpecular',
                     'hairFrontPos', 'hairFrontRot', 'hairFrontSpread', 'hairSidePos', 'hairSideRot'}
        ap_open = {**ap_use, 'hairFrontId': 0, 'hairSideId': 0}
        # Always bake FaceUv at headscale=reset & clean hair_abmx so st.lossyScale never double-scales UV coordinates
        _sync_appear_session(proj, parent, x, z, ab_use, ap_open, eye_u=eye_u, brow_u=brow_u, hs=None, ov=None, hair_abmx=None, eye_o=eye_o)
        open_shot = maker.render('v3p_ov_base_' + uid(), x, 0.25)
        open_rgb = image(open_shot)
        request('faceuv', open_shot.stem, 0, 0.5, 0, 19, 9)
        fuv_path = WORK / (open_shot.stem + '.fuv')
        lut = face_overlay.build_uv_remap(fuv_path, h=1024, w=1024, tex_size=2048)

        def _render_uv(ov_p, mode):
            face_overlay.set_overlay(ov_p, mode=mode)
            return maker.render('v3p_uv_' + uid(), x, 0.16)

        ov_recs = []
        for idx_p, (lbl, s_o, e_o, l_o, sh_l, b_o) in enumerate(presets):
            proj.check()
            proj.report(f'V3 分区贴图 · 正在烘培 {idx_p + 1} / {len(presets)} ({lbl})')
            face_overlay.set_overlay(None, mode='over')
            ov_name = f'uv3_{uid()}.png'
            ov_path = proj.folder / ov_name
            face_overlay.build_regional_face_overlay(
                target_rgb, open_rgb, fuv_path, ov_path, _render_uv,
                skin_opacity=s_o, eye_opacity=e_o, lip_opacity=l_o, shadow_lift=sh_l,
                exclude_brows=(b_o <= 0.15), brow_opacity=b_o, de_bang=True, iters=5, lut=lut,
            )
            ov_recs.append((lbl, dict(mode='over', file=ov_name, hash=digest(ov_path), skin=s_o, eye=e_o, lip=l_o, shadow_lift=sh_l, brow=b_o)))

        if hs and hs != [1.0, 1.0, 1.0]:
            request('headscale', f'{hs[0]:.4f},{hs[1]:.4f},{hs[2]:.4f}')

        # Render all 9 candidates cleanly with full hair, target-estimated lipGloss & non-doubling brow/lip alpha
        eu_rec = _copy_asset(eye_u, proj.folder, 'eye_u') if eye_u else None
        eo_rec = _copy_asset(eye_o, proj.folder, 'eye_o') if eye_o else None
        bu_rec = _copy_asset(brow_u, proj.folder, 'brow_u') if brow_u else None
        est_gloss = _estimate_lip_gloss(target_rgb)
        ids, peak = [], []
        face_overlay.set_overlay(None, mode='over')
        c0 = proj.capture(x, [parent], seed, '0% 无贴图', z, abmx30=ab_use, appear=ap_use, overlay=None, eye_under=eu_rec, eye_over=eo_rec, brow_under=bu_rec, headscale=hs, hair_abmx=h_ab if h_ab else None)
        sc0 = v3_scoring.decomposed_scores(target_rgb, image(proj.folder / f'{c0}.png'), hair_prof)
        proj.item(c0)['v3Scores'] = sc0
        ids.append(c0)
        peak.append(memory() or 0)

        best_ov_cid = c0
        best_overall = -1.0
        for idx_p, (lbl, ov_rec) in enumerate(ov_recs):
            proj.check()
            proj.report(f'V3 分区贴图 · 正在带发实拍 {idx_p + 1} / {len(ov_recs)}')
            ap_ov = dict(ap_use, lipGloss=est_gloss)
            if float(ov_rec.get('lip', 0.0)) > 0.20 and 'lipColor' in ap_ov:
                lc = list(ap_ov['lipColor'])
                lc[3] = round(float(np.clip(lc[3] * 0.35, 0.10, 0.32)), 3)
                ap_ov['lipColor'] = lc
            if float(ov_rec.get('brow', 0.0)) > 0.15 and 'eyebrowColor' in ap_ov:
                # Suppress blurred native brows cleanly under 2K photo brows (when brow <= 0.15, keep EyebrowUnder untouched)
                bc = list(ap_ov['eyebrowColor'])
                bc[3] = 0.08
                ap_ov['eyebrowColor'] = bc
            cid = proj.capture(x, [parent], seed, lbl, z, abmx30=ab_use, appear=ap_ov, overlay=ov_rec, eye_under=eu_rec, eye_over=eo_rec, brow_under=bu_rec, headscale=hs, hair_abmx=h_ab if h_ab else None, render_delay=0.20)
            sc = v3_scoring.decomposed_scores(target_rgb, image(proj.folder / f'{cid}.png'), hair_prof)
            ok, why = v3_scoring.guardrail_accept(sc0, sc, freeze_bones=True)
            proj.item(cid)['v3Scores'] = sc
            proj.item(cid)['guardrail'] = why
            if ok and sc['overall'] > best_overall:
                best_overall = sc['overall']
                best_ov_cid = cid
            ids.append(cid)
            peak.append(memory() or 0)
        hair_head.reset_hair_abmx(request_fn=request)
        request('faceoverlay', 'clearall')
        request('headscale', 'reset')

    _append_round(proj, parent, ids, seed, '分区贴图', t0, peak)
    proj.current['selected'] = [best_ov_cid if best_overall > 0 else ids[1]]
    proj.current['best'] = proj.current['selected'][0]
    proj.save()
    record_checkpoint(proj, 'overlay', proj.current['best'], proj.data['cursor'], meta={'weights': w})
    return proj.current['best'], ids[0]


def run_soft_tissue_stage(proj):
    from . import visual_audit
    from .project import memory, uid
    t0 = time.monotonic()
    parent, x, z, ab30, ap, eye_u, brow_u, hs, ov, h_ab = _active_seed(proj)
    eye_o = _active_eye_over(proj, parent)
    target_rgb = image(proj.folder / 'target.png')
    seed = uuid.uuid4().int >> 96

    with maker.session(proj.iris_template(proj.iris(parent))):
        ab_use = _ensure_abmx_init(ab30)
        ap_use = ap if ap else appearance.read_appear()
        _sync_appear_session(proj, parent, x, z, ab_use, ap_use, eye_u=eye_u, brow_u=brow_u, hs=hs, ov=ov, hair_abmx=h_ab, eye_o=eye_o)
        proj.report('V3 软组织轮廓 · 正在按原照曲率双向精修下巴与面颊')
        best_s, best_ab, info = visual_audit.refine_soft_tissue_live(
            target_rgb,
            x,
            ab_use,
            ap_use,
            lambda tag, s, delay: maker.render(f'v3p_st_{uid()}', s, delay),
            face_v2.apply_face_abmx,
            headscale=hs,
        )
        if info.get('skipped') or not info.get('changes'):
            hair_head.reset_hair_abmx(request_fn=request)
            request('faceoverlay', 'clearall')
            request('headscale', 'reset')
            record_checkpoint(proj, 'soft_tissue', parent, proj.data['cursor'], meta={'skipped': True})
            return parent, info
        eu_rec = _copy_asset(eye_u, proj.folder, 'eye_u') if eye_u else None
        eo_rec = _copy_asset(eye_o, proj.folder, 'eye_o') if eye_o else None
        bu_rec = _copy_asset(brow_u, proj.folder, 'brow_u') if brow_u else None
        cid = proj.capture(
            best_s,
            [parent],
            seed,
            '轮廓曲率精修',
            z,
            abmx30=best_ab,
            appear=ap_use,
            overlay=ov,
            eye_under=eu_rec,
            eye_over=eo_rec,
            brow_under=bu_rec,
            headscale=hs,
            hair_abmx=h_ab if h_ab else None,
        )
        peak = [memory() or 0]
        hair_head.reset_hair_abmx(request_fn=request)
        request('faceoverlay', 'clearall')
        request('headscale', 'reset')

    # Identity & proportion-guard auto-rollback check
    old_rgb = image(proj.folder / f'{parent}.png')
    new_rgb = image(proj.folder / f'{cid}.png')
    t_vp_st = visual_audit.extract_visual_profile(target_rgb)
    emb_t_st = identity.dual_embedding(target_rgb)
    old_cmp_st = visual_audit.compare_visual_profiles(t_vp_st, visual_audit.extract_visual_profile(old_rgb))
    new_cmp_st = visual_audit.compare_visual_profiles(t_vp_st, visual_audit.extract_visual_profile(new_rgb))
    old_ens_st = float((identity.dual_similarity(identity.dual_embedding(old_rgb), emb_t_st) or {'ensemble': 0.0})['ensemble'])
    new_ens_st = float((identity.dual_similarity(identity.dual_embedding(new_rgb), emb_t_st) or {'ensemble': 0.0})['ensemble'])
    old_sc_st, new_sc_st = old_cmp_st['scores'], new_cmp_st['scores']
    soft_gain = float(new_sc_st['soft_tissue_score']) - float(old_sc_st['soft_tissue_score'])
    prom_gain = float(new_sc_st.get('feature_prominence_score', 0.0)) - float(old_sc_st.get('feature_prominence_score', 0.0))
    ens_tol = 0.030 if (soft_gain >= 0.06 or (soft_gain + prom_gain) >= 0.10) else 0.018
    has_s17 = any(str(ch).startswith('s17=') for ch in info.get('changes', []))
    if (
        new_ens_st < old_ens_st - ens_tol
        or (old_cmp_st['proportion_guard_ok'] and not new_cmp_st['proportion_guard_ok'])
        or (soft_gain <= 0.002 and prom_gain <= 0.002 and not has_s17)
    ):
        reason = (
            f"ens:{old_ens_st:.4f}->{new_ens_st:.4f},"
            f"guard:{old_cmp_st['proportion_guard_ok']}->{new_cmp_st['proportion_guard_ok']},"
            f"soft:{old_sc_st['soft_tissue_score']:.4f}->{new_sc_st['soft_tissue_score']:.4f}"
        )
        record_checkpoint(proj, 'soft_tissue', parent, proj.data['cursor'], meta={'rolled_back': True, 'reason': reason, 'candidate_changes': info.get('changes', [])})
        return parent, dict(rolled_back=True, reason=reason, candidate_changes=info.get('changes', []))

    _append_round(proj, parent, [cid], seed, '轮廓软组织', t0, peak)
    record_checkpoint(proj, 'soft_tissue', cid, proj.data['cursor'], meta={'changes': info.get('changes', [])})
    return cid, info


def run_auto_pipeline(proj, toggles=None, weights=None):
    st = load_v3_state(proj.folder)
    tg = dict(st['toggles'])
    if toggles:
        tg.update(toggles)
    st['toggles'] = tg
    if weights:
        st['weights'].update(weights)
    save_v3_state(proj.folder, st)

    done_stages = {c['stage'] for c in st.get('checkpoints', [])}
    active_cid = (
        proj.current['selected'][0] if (proj.current and proj.current.get('selected'))
        else (proj.current['ids'][0] if proj.current else None)
    )
    with maker.session(proj.iris_template(proj.iris(active_cid))):
        if not proj.current:
            proj.report('V3 自动流程 · 第 1 步 骨相与基础妆容')
            proj.advance(explore=False, locks=(), abmx=False, auto_single=True)
            if not proj.current.get('selected'):
                best_seed = max(
                    proj.current['ids'][:4],
                    key=lambda ci: (proj.item(ci).get('idSim') or 0.0) - 0.15 * (proj.item(ci).get('error') or 1.0),
                )
                proj.select([best_seed])
            if proj.data.get('head_id') in (1, 2):
                proj.advance_deep_refine(auto_single=True)
            record_checkpoint(proj, 'bones', proj.current['selected'][0], proj.data['cursor'])
        if proj.current and not proj.current.get('selected'):
            best_seed = max(
                proj.current['ids'][:4],
                key=lambda ci: (proj.item(ci).get('idSim') or 0.0) - 0.15 * (proj.item(ci).get('error') or 1.0),
            )
            proj.select([best_seed])

        if tg.get('eyes', True) and 'eyes' not in done_stages:
            run_eyes_stage(proj, freeze_bones=bool(tg.get('bones_locked', True)), auto_single=True)
        if tg.get('hair', True) and 'hair' not in done_stages:
            run_hair_stage(proj, auto_single=True)
        if tg.get('brows', True) and 'brows' not in done_stages:
            run_brows_stage(proj, auto_single=True)
        if 'proportion_guard' not in done_stages:
            run_proportion_guard_fix(proj)
        if tg.get('soft_tissue', True) and 'soft_tissue' not in done_stages:
            run_soft_tissue_stage(proj)
        pure_cid = proj.current['selected'][0]
        ov_cid = pure_cid
        if tg.get('overlay', True) and 'overlay' not in done_stages:
            ov_cid, pure_cid = run_overlay_stage(proj, weights=st['weights'], auto_mode=True)
    return pure_cid, ov_cid


def capture_angles(proj, cid):
    src = proj.item(cid)
    x = np.array(src['values'], dtype=np.float32)
    z = np.array(src.get('extras', np.zeros(11, np.float32)), dtype=np.float32)
    ab30 = {k: np.array(v, dtype=np.float32) for k, v in src['abmx30'].items()} if src.get('abmx30') else None
    ap = src.get('appear')
    eye_u = (proj.folder / src['eye_under']['file']) if src.get('eye_under') else None
    eye_o = _active_eye_over(proj, cid)
    brow_u = (proj.folder / src['brow_under']['file']) if src.get('brow_under') else None
    hs = src.get('headscale')
    ov = src.get('overlay')
    h_ab = src.get('hair_abmx') or {}

    ang_dir = proj.folder / f'angles_{cid}'
    ang_dir.mkdir(exist_ok=True)
    res = {}
    with maker.session(proj.iris_template(proj.iris(cid))):
        _sync_appear_session(proj, cid, x, z, ab30, ap, eye_u=eye_u, brow_u=brow_u, hs=hs, ov=ov, hair_abmx=h_ab, eye_o=eye_o)
        maker.apply(x)
        time.sleep(0.35)
        for idx, (lbl, yaw, pitch) in enumerate(ANGLES):
            p = maker.capture_angle(f'v3ang_{cid}_{idx}', yaw=yaw, pitch=pitch)
            dst = ang_dir / f'{idx}.png'
            shutil.copyfile(p, dst)
            res[lbl] = str(dst.relative_to(proj.folder))
        hair_head.reset_hair_abmx(request_fn=request)
        request('faceoverlay', 'clearall')
        request('headscale', 'reset')

    st = load_v3_state(proj.folder)
    st['angles'][cid] = res
    save_v3_state(proj.folder, st)
    return res


def merge_body(proj, cid, body_photo, height_cm, side_photo=None, abmx=False, calibrate_proportions=True):
    from .body_project import BodyProject
    from . import body_fit, body_maker
    proj.report('身材融合 · 正在导出当前 V3 脸部人物卡')
    face_card = proj.export(cid)
    proj.report('身材融合 · 正在创建身材拟合项目')
    bp = BodyProject.create(face_card, body_photo, height_cm, side_photo=side_photo, manual=False)
    bp.report = proj.report
    bp.cancel = proj.cancel
    bp.advance(locks=('头身比',), abmx=abmx)
    best_b = bp.current['ids'][0]
    if calibrate_proportions:
        proj.report('全身视觉比例校正 · 正在联调头肩比、肩颈过渡与四肢协调性')
        cand = bp.item(best_b)
        b_raw = np.array(cand['body'], dtype=np.float32)
        a_raw = np.array(cand['abmx'], dtype=np.float32)
        t_body_rgb = image(bp.folder / 'target.png')
        with body_maker.body_session(bp.template(), hide_clothes=True):
            def _rb(tag, bc, ac):
                return body_maker.body_render(tag, bc, ac, yaw=0.0, delay=0.22)

            def _rc(tag, bc, ac):
                body_maker.body_clothes(False)
                time.sleep(0.25)
                p = body_maker.body_render(tag, bc, ac, yaw=0.0, delay=0.25)
                body_maker.body_clothes(True)
                time.sleep(0.22)
                return p

            b_cal, meas_cal, cal_diag = body_fit.calibrate_merged_proportions(
                t_body_rgb, b_raw, a_raw, float(height_cm),
                _rb, _rc, body_maker.solve_height, use_abmx=True,
            )
        cand['body'] = b_cal.tolist()
        if cal_diag.get('abmx'):
            cand['abmx'] = list(cal_diag['abmx'])
        if cal_diag.get('ext_abmx'):
            cand['ext_abmx'] = dict(cal_diag['ext_abmx'])
        cand['measure'] = meas_cal
        bp.data['post_merge_cal'] = cal_diag
        bp.save()
    unified_card = bp.export(best_b)
    dst = proj.folder / 'exports' / f'unified_{unified_card.name}'
    dst.parent.mkdir(exist_ok=True)
    shutil.copyfile(unified_card, dst)
    return dst, bp
