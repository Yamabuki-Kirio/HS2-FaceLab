"""V4.0 Engine: Geometry-Frozen Photorealistic Facial Textures & Native PBR Material Calibration."""
import shutil
import time
import uuid
from pathlib import Path
import cv2
import numpy as np
from tools.client import WORK, request
from tools.cards import face, read
from . import (
    appearance,
    brow_studio,
    eye_studio,
    face_overlay,
    face_v2,
    hair_head,
    identity,
    maker,
    v3_scoring,
)
from .vision import detectors, image

HAIR_KEYS = {
    'hairBackId', 'hairFrontId', 'hairSideId', 'hairColor',
    'hairSmoothness', 'hairMetallic', 'hairSpecular',
    'hairFrontPos', 'hairFrontRot', 'hairFrontSpread',
    'hairSidePos', 'hairSideRot',
}


def _read_active_hair_abmx():
    txt = request('hairtree')
    pt = hair_head.parse_hairtree_text(txt)
    cand = (
        list(pt.get('front_abmx_bones') or ())
        + list(pt.get('back_abmx_bones') or ())
        + list(hair_head.DEFAULT_HAIR_ABMX_BONES)
    )
    for b_opt in (pt.get('front_root'), pt.get('back_root'), pt.get('left_part_bone'), pt.get('right_part_bone')):
        if b_opt:
            cand.append(b_opt)
    bones = sorted({b for b in cand if b})
    raw = hair_head.read_hair_abmx(bones, request_fn=request)
    active = {}
    for b, cfg in raw.items():
        if (
            max(abs(v) for v in cfg['pos']) > 1e-4
            or max(abs(v - 1.0) for v in cfg['scl']) > 1e-4
            or max(abs(v) for v in cfg['rot']) > 1e-2
            or abs(cfg['len'] - 1.0) > 1e-4
        ):
            active[b] = cfg
    return active


def _read_body_sliders():
    return np.fromstring(request('bodyread'), dtype=np.float32, sep=',')


def _estimate_skin_and_lip_gloss(target_rgb):
    """Estimate natural cheek skinGloss [0.08..0.24] & lipGloss [0.06..0.28] from target specular percentiles."""
    res = detectors()[1].process(target_rgb).multi_face_landmarks or []
    if not res:
        return 0.14, 0.16
    h, w = target_rgb.shape[:2]
    pts = np.array([(lm.x * w, lm.y * h) for lm in res[0].landmark], dtype=np.float32)
    l_cie = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) / 2.55

    ck_m = np.zeros((h, w), dtype=np.uint8)
    for c_idx in ([101, 50, 205, 187, 123], [330, 280, 425, 411, 352]):
        cv2.fillPoly(ck_m, [np.round(pts[c_idx]).astype(np.int32)], 1)
    skin_gloss = 0.14
    if np.any(ck_m > 0):
        ck_v = l_cie[ck_m > 0]
        ck_spec = float(np.percentile(ck_v, 96) - np.percentile(ck_v, 50))
        skin_gloss = float(np.clip(0.06 + (ck_spec - 3.5) / 85.0, 0.08, 0.24))

    lip_m = np.zeros((h, w), dtype=np.uint8)
    lip_pts = pts[[61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]]
    cv2.fillPoly(lip_m, [np.round(lip_pts).astype(np.int32)], 1)
    lip_gloss = 0.16
    if np.any(lip_m > 0):
        lv = l_cie[lip_m > 0]
        l_spec = float(np.percentile(lv, 95) - np.percentile(lv, 50))
        lip_gloss = float(np.clip(0.05 + (l_spec - 6.0) / 110.0, 0.06, 0.28))

    return round(skin_gloss, 3), round(lip_gloss, 3)


def _restore_head_and_hair_locks(ap_hair, hs_lock, hair_abmx_lock, ab30_lock):
    appearance.set_appear(ap_hair)
    time.sleep(0.65)
    face_v2.apply_face_abmx(ab30_lock)
    if hs_lock != [1.0, 1.0, 1.0]:
        request('headscale', f'{hs_lock[0]:.4f},{hs_lock[1]:.4f},{hs_lock[2]:.4f}')
    else:
        request('headscale', 'reset')
    if hair_abmx_lock:
        hair_head.apply_hair_abmx(hair_abmx_lock, request_fn=request)
    else:
        hair_head.reset_hair_abmx(request_fn=request)


def _score_render(target_rgb, cand_path, hair_prof, emb_t):
    rgb = image(cand_path)
    sc = v3_scoring.decomposed_scores(target_rgb, rgb, hair_prof)
    reg = identity.regional_scores(target_rgb, rgb) or dict(eyes=0.0, nose=0.0, mouth=0.0)
    ds = identity.dual_similarity(identity.dual_embedding(rgb), emb_t) or dict(ensemble=0.0, arcface=0.0, sface=0.0)
    return rgb, sc, reg, ds


def refine_v4_materials_on_card(
    card_path,
    target_rgb,
    out_card_path,
    work_dir=None,
    report_fn=None,
):
    """V4.0 Strict Geometry-Frozen Material & Texture Pipeline on an exported V3.8/Maker card."""
    card_path = Path(card_path).resolve()
    out_card_path = Path(out_card_path).resolve()
    work_dir = Path(work_dir) if work_dir is not None else (WORK / ('v4_mat_' + uuid.uuid4().hex[:8]))
    work_dir.mkdir(parents=True, exist_ok=True)
    rep = report_fn or (lambda s: None)

    emb_t = identity.dual_embedding(target_rgb)
    hair_prof = hair_head.extract_head_hair_profile(target_rgb)

    orig_name = 'v4m_orig_' + uuid.uuid4().hex[:10]
    shutil.copyfile(card_path, WORK / (orig_name + '.png'))
    x_lock = maker.load(orig_name)
    time.sleep(0.55)

    # Record immutable geometry & hair state directly from the loaded character
    body_lock = _read_body_sliders()
    ab30_lock = face_v2.read_face_abmx()
    hs_lock = [float(v) for v in request('headscale').split(',')]
    hair_abmx_lock = _read_active_hair_abmx()
    ap_lock = appearance.read_appear()
    ap_hair = {k: ap_lock[k] for k in HAIR_KEYS if k in ap_lock}

    # Ensure PupilTex UV reference template exists cleanly
    tpl_live = WORK / 'v3_tpl_pupil_live.png'
    if not tpl_live.exists():
        request('overlaytpl')

    # Baseline capture & scoring
    base_shot = maker.capture('v4m_base_' + uuid.uuid4().hex[:8])
    _, base_sc, base_reg, _ = _score_render(target_rgb, base_shot, hair_prof, emb_t)
    rep(f"V4.0 基线: Ens={base_sc['ensemble']:.4f}, Tex={base_sc['overall_texture_score']:.4f}")

    # =========================================================================
    # Phase 4A: Photorealistic Iris & Eye Materials (EyeUnder + RGBA EyeOver)
    # =========================================================================
    rep('V4.0 阶段 4A · 正在合成与优选多层虹膜 (EyeUnder + EyeOver)')
    eye_prof = eye_studio.extract_eye_profile(target_rgb)
    eye_u_rich = work_dir / 'v4_eye_under_rich.png'
    eye_u_crisp = work_dir / 'v4_eye_under_crisp.png'
    eye_o_a170 = work_dir / 'v4_eye_over_a170.png'
    eye_o_a215 = work_dir / 'v4_eye_over_a215.png'
    eye_o_a238 = work_dir / 'v4_eye_over_a238.png'

    eye_studio.synthesize_eye_textures(
        eye_prof, eye_u_rich, eye_o_a170, tpl_live_path=tpl_live, size=512,
        over_alpha=185, bake_catchlight=False, iris_gain=0.72,
    )
    eye_studio.synthesize_eye_textures(
        eye_prof, eye_u_rich, eye_o_a215, tpl_live_path=tpl_live, size=512,
        over_alpha=215, bake_catchlight=False, iris_gain=0.92,
    )
    eye_studio.synthesize_eye_textures(
        eye_prof, eye_u_rich, eye_o_a238, tpl_live_path=tpl_live, size=512,
        over_alpha=235, bake_catchlight=False, iris_gain=1.12,
    )
    eye_studio.synthesize_eye_under(eye_prof, eye_u_crisp, tpl_live_path=tpl_live, size=512, g_max=0.10)

    sclera_tint = float(np.clip(0.96 + (eye_prof['sclera_luma'] - 180.0) / 1000.0, 0.96, 1.00))
    base_mid = np.array(eye_prof['iris_mid_rgb'], dtype=np.float32) / 255.0

    def _eye_obj(sc, reg):
        return (
            0.35 * sc['iris_color_match']
            + 0.25 * sc['eye_clarity_score']
            + 0.20 * float(reg.get('eyes', 0.0))
            + 0.20 * sc['ensemble']
        )

    best_eye_obj = _eye_obj(base_sc, base_reg)
    best_eye_ap = dict(ap_lock)
    best_eu = None
    best_eo = None
    best_eye_tag = 'baseline_v38'
    best_eye_ens = float(base_sc['ensemble'])

    eye_cands = []
    for g in (1.40, 1.75):
        pc = [round(float(x), 4) for x in np.clip(base_mid * g, 0.20, 0.94)] + [1.0]
        eye_cands.append((f'eu_only_g{int(g*100)}', eye_u_rich, None, dict(
            pupilId=2, pupilColor=pc, pupilEmission=0.0,
            whiteColor=[sclera_tint, sclera_tint, sclera_tint, 1.0],
        )))
    for tag_eo, op_eo, pe_eo in (
        ('eo_g72_a185', eye_o_a170, 0.01),
        ('eo_g92_a215', eye_o_a215, 0.02),
        ('eo_g112_a235', eye_o_a238, 0.03),
    ):
        pc_hi = [round(float(x), 4) for x in np.clip(base_mid * 1.45, 0.22, 0.90)] + [1.0]
        eye_cands.append((tag_eo, eye_u_rich, op_eo, dict(
            pupilId=2, pupilColor=pc_hi, pupilEmission=pe_eo,
            whiteColor=[sclera_tint, sclera_tint, sclera_tint, 1.0],
        )))

    for etag, eu_p, eo_p, ap_upd in eye_cands:
        face_overlay.set_overlay(eu_p, mode='eyeunder')
        face_overlay.set_overlay(eo_p, mode='eyeover')
        cand_ap = {k: v for k, v in best_eye_ap.items() if k not in HAIR_KEYS}
        cand_ap.update(ap_upd)
        appearance.set_appear(cand_ap)
        p_e = maker.render('v4m_eye_' + uuid.uuid4().hex[:8], x_lock, 0.22)
        _, sc_e, reg_e, _ = _score_render(target_rgb, p_e, hair_prof, emb_t)
        obj_e = _eye_obj(sc_e, reg_e)
        if obj_e > best_eye_obj + 0.002 and sc_e['ensemble'] >= float(base_sc['ensemble']) - 0.012:
            best_eye_obj = obj_e
            best_eye_ap.update(ap_upd)
            best_eu = eu_p
            best_eo = eo_p
            best_eye_tag = etag
            best_eye_ens = float(sc_e['ensemble'])

    # Refine sclera shadow contrast gently around winner
    if best_eu is not None:
        face_overlay.set_overlay(best_eu, mode='eyeunder')
        face_overlay.set_overlay(best_eo, mode='eyeover')
        for ws in (0.06, 0.10, 0.16):
            cand_ap = {k: v for k, v in best_eye_ap.items() if k not in HAIR_KEYS}
            cand_ap['whiteShadowScale'] = ws
            appearance.set_appear(cand_ap)
            p_e = maker.render('v4m_ws_' + uuid.uuid4().hex[:8], x_lock, 0.18)
            _, sc_e, reg_e, _ = _score_render(target_rgb, p_e, hair_prof, emb_t)
            obj_e = _eye_obj(sc_e, reg_e)
            if obj_e > best_eye_obj + 0.0015 and sc_e['ensemble'] >= best_eye_ens - 0.006:
                best_eye_obj = obj_e
                best_eye_ap['whiteShadowScale'] = ws
                best_eye_ens = float(sc_e['ensemble'])
    else:
        # Keep baseline EyeUnder if none beat baseline safely -> reload original overlays before brow/skin
        maker.load(orig_name)
        time.sleep(0.45)
        face_v2.apply_face_abmx(ab30_lock)
        if hs_lock != [1.0, 1.0, 1.0]:
            request('headscale', f'{hs_lock[0]:.4f},{hs_lock[1]:.4f},{hs_lock[2]:.4f}')
        if hair_abmx_lock:
            hair_head.apply_hair_abmx(hair_abmx_lock, request_fn=request)

    # =========================================================================
    # Phase 4B & 4C: Open-Face 2K Regional UV Bake + HD EyebrowUnder vs Photo-Brow A/B
    # =========================================================================
    rep('V4.0 阶段 4B/4C · 正在 2K (1024->2048) UV 烘焙分区贴图与独立高清眉型')
    skin_gloss_est, lip_gloss_est = _estimate_skin_and_lip_gloss(target_rgb)
    brow_prof = brow_studio.extract_brow_profile(target_rgb)
    brow_u_path = work_dir / 'v4_eyebrow_under_1k.png'
    brow_studio.synthesize_eyebrow_under(brow_prof, brow_u_path, size=1024)

    # Open front/side hair at neutral headscale & clean hair_abmx for exact FaceUv coordinates
    hair_head.reset_hair_abmx(list(hair_abmx_lock.keys()), request_fn=request)
    request('headscale', 'reset')
    ap_open = {k: v for k, v in best_eye_ap.items() if k not in HAIR_KEYS}
    ap_open['hairFrontId'] = 0
    ap_open['hairSideId'] = 0
    ap_open['lipGloss'] = lip_gloss_est
    ap_open['skinGloss'] = skin_gloss_est
    if 'lipColor' in ap_open:
        lc = list(ap_open['lipColor'])
        lc[3] = round(float(np.clip(lc[3] * 0.35, 0.08, 0.30)), 3)
        ap_open['lipColor'] = lc
    appearance.set_appear(ap_open)
    time.sleep(0.50)
    face_v2.apply_face_abmx(ab30_lock)

    face_overlay.set_overlay(None, mode='over')
    open_shot = maker.render('v4m_open_' + uuid.uuid4().hex[:8], x_lock, 0.25)
    open_rgb = image(open_shot)
    request('faceuv', open_shot.stem, 0, 0.5, 0, 19, 9)
    fuv_path = WORK / (open_shot.stem + '.fuv')
    lut_2k = face_overlay.build_uv_remap(fuv_path, h=1024, w=1024, tex_size=2048)

    def _render_open_uv(ov_p, mode):
        face_overlay.set_overlay(ov_p, mode=mode)
        return maker.render('v4m_uv_' + uuid.uuid4().hex[:8], x_lock, 0.16)

    # Candidate A: Crisp 1024px 9-knot EyebrowUnder + brow-excluded 2K FaceOver (using active solid brow slot)
    bid_a = int(best_eye_ap.get('eyebrowId', 9)) or 9
    bcol_a = [round(float(np.clip(x * 0.38, 0.03, 0.28)), 4) for x in brow_prof['brow_color_01'][:3]] + [1.0]
    appearance.set_appear(dict(eyebrowId=bid_a, eyebrowColor=bcol_a))
    face_overlay.set_overlay(brow_u_path, mode='eyebrow')
    face_overlay.set_overlay(None, mode='over')
    ov_a_path = work_dir / 'v4_faceover_2k_a_eyebrowunder.png'
    _, diag_a = face_overlay.build_regional_face_overlay(
        target_rgb, open_rgb, fuv_path, ov_a_path, _render_open_uv,
        skin_opacity=0.80, eye_opacity=0.88, lip_opacity=0.84, shadow_lift=0.14,
        exclude_brows=True, brow_opacity=0.0, de_bang=True, iters=6,
        tex_size=2048, work_size=1024, lip_chroma_decouple=True,
        preserve_micro_detail=True, regional_feedback=True, lut=lut_2k,
    )

    # Candidate B: Zero-flattening 2K Photo-Brows FaceOver + subtle native brow anchor
    bcol_b = list(best_eye_ap.get('eyebrowColor', [0.25, 0.20, 0.18, 1.0]))
    bcol_b[3] = 0.16
    appearance.set_appear(dict(eyebrowId=best_eye_ap.get('eyebrowId', 0), eyebrowColor=bcol_b))
    face_overlay.set_overlay(None, mode='eyebrow')
    face_overlay.set_overlay(None, mode='over')
    ov_b_path = work_dir / 'v4_faceover_2k_b_photobrow.png'
    _, diag_b = face_overlay.build_regional_face_overlay(
        target_rgb, open_rgb, fuv_path, ov_b_path, _render_open_uv,
        skin_opacity=0.80, eye_opacity=0.88, lip_opacity=0.84, shadow_lift=0.14,
        exclude_brows=False, brow_opacity=0.92, de_bang=True, iters=6,
        tex_size=2048, work_size=1024, lip_chroma_decouple=True,
        preserve_micro_detail=True, regional_feedback=True, lut=lut_2k,
    )

    # Restore EXACT frozen V3.8 hair, headscale, & hair_abmx BEFORE full A/B evaluation!
    _restore_head_and_hair_locks(ap_hair, hs_lock, hair_abmx_lock, ab30_lock)

    def _ab_score(sc):
        return 0.40 * sc['overall_texture_score'] + 0.30 * sc['brow_detail_score'] + 0.30 * sc['ensemble']

    ab_candidates = [
        ('hd_eyebrowunder_2k', bcol_a, bid_a, brow_u_path, ov_a_path, diag_a),
        ('photo_brow_2k', bcol_b, int(best_eye_ap.get('eyebrowId', 0)), None, ov_b_path, diag_b),
    ]
    best_ab_val = -1.0
    best_cfg = None
    ab_diags = {}
    ap_nohair_base = {k: v for k, v in ap_open.items() if k not in HAIR_KEYS}
    for cname, bcol_c, bid_c, bu_c, ov_c, d_uv in ab_candidates:
        ap_c = dict(ap_nohair_base)
        ap_c['eyebrowId'] = bid_c
        ap_c['eyebrowColor'] = bcol_c
        appearance.set_appear(ap_c)
        face_overlay.set_overlay(bu_c, mode='eyebrow')
        face_overlay.set_overlay(ov_c, mode='over')
        p_c = maker.render(f'v4m_ab_{cname}_{uuid.uuid4().hex[:6]}', x_lock, 0.25)
        _, sc_c, reg_c, _ = _score_render(target_rgb, p_c, hair_prof, emb_t)
        ok_c, why_c = v3_scoring.guardrail_accept(base_sc, sc_c, freeze_bones=False)
        val_c = _ab_score(sc_c)
        ab_diags[cname] = dict(scores=sc_c, guardrail=why_c, ok=ok_c, obj=round(val_c, 4), uv_diag=d_uv)
        if ok_c and sc_c['ensemble'] >= float(base_sc['ensemble']) - 0.025:
            if best_cfg is None or val_c > best_ab_val:
                best_ab_val = val_c
                best_cfg = (cname, ap_c, bu_c, ov_c, sc_c)

    if best_cfg is None:
        # Fallback if strict guardrail tripped slightly; pick highest overall_texture + ensemble
        cname, bcol_c, bid_c, bu_c, ov_c, _ = ab_candidates[1]
        ap_c = dict(ap_nohair_base, eyebrowId=bid_c, eyebrowColor=bcol_c)
        best_cfg = (cname, ap_c, bu_c, ov_c, None)

    chosen_brow_mode, best_ap_final, final_bu, final_ov, cur_sc = best_cfg
    appearance.set_appear({k: v for k, v in best_ap_final.items() if k not in HAIR_KEYS})
    face_overlay.set_overlay(final_bu, mode='eyebrow')
    face_overlay.set_overlay(final_ov, mode='over')
    if cur_sc is None:
        p_cur = maker.render('v4m_cur_' + uuid.uuid4().hex[:8], x_lock, 0.22)
        _, cur_sc, _, _ = _score_render(target_rgb, p_cur, hair_prof, emb_t)

    # =========================================================================
    # Phase 4D: Native Gloss / Micro-Relief Calibration (bounded & photo-driven)
    # =========================================================================
    rep('V4.0 阶段 4D · 正在微调肤质高光与唇部光泽材质')
    def _mat_obj(sc):
        return 0.48 * sc['overall_texture_score'] + 0.34 * sc['ensemble'] + 0.18 * sc['skin_naturalness_score']

    best_mat_obj = _mat_obj(cur_sc)
    cur_did = int(best_ap_final.get('detailId', 0))
    cur_dpw = float(best_ap_final.get('detailPower', 0.0))

    mat_sweeps = [
        ('skinGloss', [round(float(v), 3) for v in (0.08, skin_gloss_est, 0.20)]),
        ('lipGloss', [round(float(np.clip(lip_gloss_est + d, 0.06, 0.28)), 3) for d in (-0.05, 0.0, 0.06)]),
    ]
    if cur_did > 0:
        mat_sweeps.append((
            'detailPower',
            [round(float(np.clip(cur_dpw + d, 0.0, 0.45)), 3) for d in (-0.06, 0.0, 0.06)],
        ))

    for mkey, vals_m in mat_sweeps:
        seen = set()
        for mv in vals_m:
            if mv in seen:
                continue
            seen.add(mv)
            cand_m = dict(best_ap_final)
            cand_m[mkey] = mv
            appearance.set_appear({mkey: mv})
            p_m = maker.render(f'v4m_{mkey}_{uuid.uuid4().hex[:6]}', x_lock, 0.20)
            _, sc_m, _, _ = _score_render(target_rgb, p_m, hair_prof, emb_t)
            ok_m, _ = v3_scoring.guardrail_accept(base_sc, sc_m, freeze_bones=False)
            obj_m = _mat_obj(sc_m)
            if ok_m and obj_m > best_mat_obj + 0.0015 and sc_m['ensemble'] >= float(cur_sc['ensemble']) - 0.005:
                best_mat_obj = obj_m
                best_ap_final = cand_m
                cur_sc = sc_m
        appearance.set_appear({mkey: best_ap_final[mkey]})

    # =========================================================================
    # Phase 4E: Strict Guardrail Verification, Card Save, Wipe & Fresh Reload
    # =========================================================================
    rep('V4.0 阶段 4E · 正在导出人物卡并执行清空重载一致性核验')
    appearance.set_appear({k: v for k, v in best_ap_final.items() if k not in HAIR_KEYS})
    time.sleep(0.35)
    pre_shot = maker.capture('v4m_pre_' + uuid.uuid4().hex[:8])
    _, pre_sc, _, _ = _score_render(target_rgb, pre_shot, hair_prof, emb_t)

    # Guard against accidental regression relative to V3.8 baseline
    rolled_back_to_v38 = False
    ok_fin, why_fin = v3_scoring.guardrail_accept(base_sc, pre_sc, freeze_bones=False)
    if (not ok_fin) or (float(pre_sc['ensemble']) < float(base_sc['ensemble']) - 0.025):
        rolled_back_to_v38 = True
        maker.load(orig_name)
        time.sleep(0.55)
        face_v2.apply_face_abmx(ab30_lock)
        if hs_lock != [1.0, 1.0, 1.0]:
            request('headscale', f'{hs_lock[0]:.4f},{hs_lock[1]:.4f},{hs_lock[2]:.4f}')
        else:
            request('headscale', 'reset')
        if hair_abmx_lock:
            hair_head.apply_hair_abmx(hair_abmx_lock, request_fn=request)
        pre_shot = maker.capture('v4m_pre_rb_' + uuid.uuid4().hex[:8])
        _, pre_sc, _, _ = _score_render(target_rgb, pre_shot, hair_prof, emb_t)

    save_name = 'v4m_out_' + uuid.uuid4().hex[:10]
    request('save', save_name, pre_shot.stem)
    saved_card = WORK / (save_name + '.png')
    out_card_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(saved_card, out_card_path)

    # Wipe Maker cleanly with head1_base & reload saved card from scratch!
    hair_head.reset_hair_abmx(list(hair_abmx_lock.keys()), request_fn=request)
    request('faceoverlay', 'clearall')
    request('headscale', 'reset')
    wipe_card = 'head1_base' if (WORK / 'head1_base.png').exists() else 'base'
    maker.load(wipe_card)
    time.sleep(0.45)

    x_reload = maker.load(save_name)
    time.sleep(0.55)
    body_reload = _read_body_sliders()
    face_max_diff = float(np.max(np.abs(x_lock - x_reload)))
    body_max_diff = float(np.max(np.abs(body_lock - body_reload)))

    rel_shot = maker.capture('v4m_rel_' + uuid.uuid4().hex[:8])
    pre_rgb = image(pre_shot)
    rel_rgb = image(rel_shot)
    reload_mae = float(np.abs(pre_rgb[115:415, 115:397].astype(np.float32) - rel_rgb[115:415, 115:397].astype(np.float32)).mean())
    _, rel_sc, _, _ = _score_render(target_rgb, rel_shot, hair_prof, emb_t)

    if face_max_diff > 1e-5:
        raise ValueError(f'V4.0 几何冻结被破坏! face_max_diff={face_max_diff:.6f}')
    if body_max_diff > 1e-5:
        raise ValueError(f'V4.0 身材冻结被破坏! body_max_diff={body_max_diff:.6f}')
    if reload_mae > 3.2:
        raise ValueError(f'V4.0 重载贴图偏差过大 reload_mae={reload_mae:.2f}')

    return dict(
        out_card=str(out_card_path),
        baseline_shot=str(base_shot),
        reload_shot=str(rel_shot),
        baseline=base_sc,
        v4=rel_sc,
        reload_mae=round(reload_mae, 3),
        face_max_diff=round(face_max_diff, 6),
        body_max_diff=round(body_max_diff, 6),
        chosen_eye_mode=best_eye_tag,
        chosen_brow_mode=chosen_brow_mode,
        rolled_back=rolled_back_to_v38,
        guardrail_ok=bool(ok_fin),
        guardrail_reason=why_fin,
        skin_gloss=float(best_ap_final.get('skinGloss', 0.14)),
        lip_gloss=float(best_ap_final.get('lipGloss', 0.16)),
        ab_diags=ab_diags,
        assets=dict(
            eye_under=str(best_eu) if best_eu else None,
            eye_over=str(best_eo) if best_eo else None,
            brow_under=str(final_bu) if final_bu else None,
            face_over=str(final_ov) if final_ov else None,
        ),
    )


def run_v4_materials_stage(proj):
    """Project-integrated V4.0 Material & Texture stage wrapping refine_v4_materials_on_card cleanly."""
    from . import v3_project
    from .project import digest, memory, uid

    t0 = time.monotonic()
    parent, x, z, ab30, ap, eye_u, brow_u, hs, ov, h_ab = v3_project._active_seed(proj)
    target_rgb = image(proj.folder / 'target.png')
    seed = uuid.uuid4().int >> 96

    exported_parent = proj.export(parent)
    stage_dir = proj.folder / 'v4_mat_tmp'
    stage_dir.mkdir(exist_ok=True)
    out_card = stage_dir / f'v4_{uid()}.png'

    diag = refine_v4_materials_on_card(exported_parent, target_rgb, out_card, work_dir=stage_dir, report_fn=proj.report)
    if diag.get('rolled_back'):
        v3_project.record_checkpoint(proj, 'v4_materials', parent, proj.data['cursor'], meta=dict(rolled_back=True))
        return parent, diag

    # Persist refined card back into a new project candidate node for seamless UI/export flow
    eu_rec = v3_project._copy_asset(diag['assets']['eye_under'], proj.folder, 'eye_u') if diag['assets']['eye_under'] else None
    eo_rec = v3_project._copy_asset(diag['assets']['eye_over'], proj.folder, 'eye_o') if diag['assets']['eye_over'] else None
    bu_rec = v3_project._copy_asset(diag['assets']['brow_under'], proj.folder, 'brow_u') if diag['assets']['brow_under'] else None
    ov_path = diag['assets']['face_over']
    ov_rec = None
    if ov_path and Path(ov_path).exists():
        ov_name = f'uv4_{uid()}.png'
        dst_ov = proj.folder / ov_name
        shutil.copyfile(ov_path, dst_ov)
        ov_rec = dict(mode='over', file=ov_name, hash=digest(dst_ov), brow_mode=diag['chosen_brow_mode'])

    with maker.session(proj.iris_template(proj.iris(parent))):
        tmp_name = 'v4m_sync_' + uid()
        shutil.copyfile(out_card, WORK / (tmp_name + '.png'))
        maker.load(tmp_name)
        time.sleep(0.45)
        ap_new = appearance.read_appear()
        cid = proj.capture(
            x, [parent], seed, 'V4 写实贴图材质', z,
            abmx30=ab30 if ab30 else None,
            appear=ap_new,
            overlay=ov_rec,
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

    proj.item(cid)['v3Scores'] = diag['v4']
    v3_project._append_round(proj, parent, [cid], seed, 'V4 贴图材质', t0, peak)
    v3_project.record_checkpoint(proj, 'v4_materials', cid, proj.data['cursor'], meta=dict(
        eye_mode=diag['chosen_eye_mode'],
        brow_mode=diag['chosen_brow_mode'],
        overall_tex=diag['v4']['overall_texture_score'],
    ))
    return cid, diag
