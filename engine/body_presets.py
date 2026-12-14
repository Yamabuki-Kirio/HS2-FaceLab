"""Curated realistic HS2 female body presets + local presets/body/ card scanner."""
import hashlib
import json
from pathlib import Path
import numpy as np
from tools.cards import read, body, msgpack
from tools.client import ROOT
from . import body_fit, body_maker
from .body_vision import analyze_front
from .vision import image

BUILTIN_PRESETS_PATH = ROOT / 'models' / 'body_presets.json'
LOCAL_PRESETS_PATH = ROOT / 'models' / 'body_presets_local.json'
LOCAL_PRESET_DIR = ROOT / 'presets' / 'body'


def _archetype_vector(overrides):
    v = np.full(33, 0.50, dtype=np.float32)
    v[1] = 0.42
    v[2] = 0.46
    v[6] = 0.50
    for idx, val in overrides.items():
        if idx not in (7, 8, 32):
            v[int(idx)] = float(np.clip(val, 0.18, 0.78))
    return v


# 5 vanilla+ABMX realistic female archetypes (nominal_cm, body[33] overrides, abmx[5])
ARCHETYPES = {
    'petite_slender': dict(
        label='娇小纤瘦（约154-160cm）',
        nominal_cm=157.0,
        body=_archetype_vector({
            0: 0.30, 1: 0.36, 6: 0.48, 9: 0.62,
            10: 0.42, 11: 0.46, 12: 0.48, 13: 0.48,
            14: 0.42, 15: 0.44, 16: 0.40, 17: 0.42,
            18: 0.46, 19: 0.38, 20: 0.42, 21: 0.40, 22: 0.44,
            23: 0.48, 24: 0.48, 25: 0.38, 26: 0.40, 27: 0.40, 28: 0.44,
            29: 0.42, 30: 0.38, 31: 0.40,
        }),
        abmx=[0.95, 0.96, 1.01, 0.96, 0.98],
    ),
    'average_balanced': dict(
        label='标准匀称（约158-165cm）',
        nominal_cm=161.5,
        body=_archetype_vector({
            0: 0.45, 1: 0.44, 6: 0.50, 9: 0.58,
            10: 0.45, 11: 0.48, 12: 0.51, 13: 0.49,
            14: 0.46, 15: 0.47, 16: 0.45, 17: 0.46,
            18: 0.48, 19: 0.44, 20: 0.46, 21: 0.46, 22: 0.47,
            23: 0.52, 24: 0.51, 25: 0.45, 26: 0.46, 27: 0.45, 28: 0.47,
            29: 0.46, 30: 0.44, 31: 0.45,
        }),
        abmx=[0.97, 0.98, 1.00, 0.98, 1.00],
    ),
    'tall_lean': dict(
        label='高挑纤细（约166-175cm）',
        nominal_cm=170.0,
        body=_archetype_vector({
            0: 0.65, 1: 0.40, 6: 0.50, 9: 0.52,
            10: 0.44, 11: 0.47, 12: 0.53, 13: 0.49,
            14: 0.44, 15: 0.45, 16: 0.42, 17: 0.44,
            18: 0.50, 19: 0.40, 20: 0.43, 21: 0.42, 22: 0.45,
            23: 0.50, 24: 0.49, 25: 0.42, 26: 0.43, 27: 0.42, 28: 0.46,
            29: 0.45, 30: 0.41, 31: 0.43,
        }),
        abmx=[1.02, 1.03, 1.02, 1.01, 1.01],
    ),
    'soft_curvy': dict(
        label='柔和丰润（梨形/微肉感）',
        nominal_cm=160.0,
        body=_archetype_vector({
            0: 0.42, 1: 0.52, 6: 0.52, 9: 0.58,
            10: 0.46, 11: 0.48, 12: 0.49, 13: 0.49,
            14: 0.48, 15: 0.50, 16: 0.47, 17: 0.49,
            18: 0.48, 19: 0.46, 20: 0.48, 21: 0.50, 22: 0.51,
            23: 0.59, 24: 0.56, 25: 0.54, 26: 0.51, 27: 0.49, 28: 0.49,
            29: 0.48, 30: 0.47, 31: 0.47,
        }),
        abmx=[0.96, 0.97, 1.00, 0.97, 0.99],
    ),
    'athletic_toned': dict(
        label='修长紧致（宽肩细腰）',
        nominal_cm=165.0,
        body=_archetype_vector({
            0: 0.54, 1: 0.42, 6: 0.50, 9: 0.55,
            10: 0.47, 11: 0.48, 12: 0.56, 13: 0.51,
            14: 0.48, 15: 0.48, 16: 0.44, 17: 0.46,
            18: 0.50, 19: 0.40, 20: 0.44, 21: 0.43, 22: 0.45,
            23: 0.51, 24: 0.50, 25: 0.46, 26: 0.44, 27: 0.44, 28: 0.46,
            29: 0.48, 30: 0.44, 31: 0.45,
        }),
        abmx=[1.00, 1.01, 1.01, 1.00, 1.02],
    ),
}


def build_builtin_presets_live(out_path=BUILTIN_PRESETS_PATH):
    """Measure all built-in realistic archetypes live on bare HS2 body and save JSON library."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with body_maker.body_session('base', hide_clothes=True) as (_, _, b0, _):
        for name, cfg in ARCHETYPES.items():
            b_in = cfg['body'].copy()
            b_in[[7, 8, 32]] = b0[[7, 8, 32]]
            a_in = np.array(cfg['abmx'], dtype=np.float32)
            b_ex, meas = body_maker.solve_height(float(cfg['nominal_cm']), b_in, a_in)
            pf = body_maker.body_render(f'bpre_{name}', b_ex, a_in, yaw=0.0, delay=0.26)
            feat, _, meta, _ = analyze_front(image(pf))
            records.append(dict(
                name=name,
                label=cfg['label'],
                source='builtin',
                nominal_cm=float(cfg['nominal_cm']),
                body=[round(float(x), 5) for x in b_ex],
                abmx=[round(float(x), 5) for x in a_in],
                measure_3d=meas,
                feat_2d=[round(float(x), 5) for x in feat],
                skeletal=meta.get('skeletal_proportions', {}),
            ))
    payload = dict(version=1, presets=records)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf8')
    return out_path, records


def scan_local_presets(preset_dir=LOCAL_PRESET_DIR, cache_path=LOCAL_PRESETS_PATH, measure_live=False):
    """Extract safe body sliders (+ optional live skeletal fingerprints) from user cards in presets/body/."""
    preset_dir = Path(preset_dir)
    cache_path = Path(cache_path)
    if not preset_dir.exists():
        return [], []
    cards = sorted(preset_dir.glob('*.png'))
    if not cards:
        return [], []

    records, skipped = [], []
    valid_specs = []
    for cp in cards:
        try:
            _, blocks = read(cp)
            p = msgpack.unpackb(blocks['Parameter'], strict_map_key=False)
            bd = body(blocks)
            sv = np.asarray(bd['shapeValueBody'], dtype=np.float32)
            if int(p.get('sex', 1)) != 1 or sv.shape != (33,):
                skipped.append((cp.name, 'not_female_hs2_card'))
                continue
            # Reject extreme MOD / SliderUnlocker distortion cards outside safe human bounds
            if float(sv[1:32].min()) < -0.25 or float(sv[1:32].max()) > 1.30:
                skipped.append((cp.name, f'out_of_range({sv[1:32].min():.2f}..{sv[1:32].max():.2f})'))
                continue
            sv_clean = body_fit.clamp_body_sliders(sv, has_side=True)
            sha = hashlib.sha256(cp.read_bytes()).hexdigest()[:16]
            valid_specs.append((cp, sha, sv_clean))
        except Exception as e:
            skipped.append((cp.name, str(e)))

    if not valid_specs:
        return [], skipped

    if measure_live:
        with body_maker.body_session('base', hide_clothes=True) as (_, _, b0, a0):
            for cp, sha, sv_clean in valid_specs:
                sv_use = sv_clean.copy()
                sv_use[[7, 8, 32]] = b0[[7, 8, 32]]
                body_maker.body_abmx(a0)
                body_maker.body_apply(sv_use)
                meas = body_maker.body_measure()
                pf = body_maker.body_capture(f'bloc_{sha[:8]}', yaw=0.0)
                feat, _, meta, _ = analyze_front(image(pf))
                records.append(dict(
                    name=f'local_{cp.stem}',
                    label=f'本地样本 · {cp.stem}',
                    source='local',
                    file=cp.name,
                    sha=sha,
                    nominal_cm=float(meas.get('height_cm', 162.0)),
                    body=[round(float(x), 5) for x in sv_use],
                    abmx=[round(float(x), 5) for x in a0],
                    measure_3d=meas,
                    feat_2d=[round(float(x), 5) for x in feat],
                    skeletal=meta.get('skeletal_proportions', {}),
                ))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(dict(version=1, presets=records), ensure_ascii=False, indent=2), encoding='utf8')
    else:
        for cp, sha, sv_clean in valid_specs:
            records.append(dict(
                name=f'local_{cp.stem}',
                label=f'本地样本 · {cp.stem}',
                source='local',
                file=cp.name,
                sha=sha,
                nominal_cm=162.0,
                body=[round(float(x), 5) for x in sv_clean],
                abmx=[1.0, 1.0, 1.0, 1.0, 1.0],
                measure_3d={},
                feat_2d=[],
                skeletal={},
            ))
    return records, skipped


def load_all_presets(builtin_path=BUILTIN_PRESETS_PATH, local_cache_path=LOCAL_PRESETS_PATH, preset_dir=LOCAL_PRESET_DIR):
    """Load built-in measured presets plus any locally imported or scanned presets."""
    presets = []
    for p in (Path(builtin_path), Path(local_cache_path)):
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding='utf8'))
                presets.extend(data.get('presets', []))
            except Exception:
                pass
    if not any(pr.get('source') == 'builtin' for pr in presets):
        for name, cfg in ARCHETYPES.items():
            presets.append(dict(
                name=name, label=cfg['label'], source='builtin_fallback',
                nominal_cm=float(cfg['nominal_cm']),
                body=[round(float(x), 5) for x in cfg['body']],
                abmx=list(cfg['abmx']),
                measure_3d={}, feat_2d=[], skeletal={},
            ))
    cached_shas = {pr.get('sha') for pr in presets if pr.get('sha')}
    scanned, _ = scan_local_presets(preset_dir=preset_dir, cache_path=local_cache_path, measure_live=False)
    for pr in scanned:
        if pr.get('sha') not in cached_shas:
            presets.append(pr)
    return presets


def select_body_preset(
    target_feat,
    target_meta,
    target_cm,
    b0,
    a0,
    locks=(),
    builtin_path=BUILTIN_PRESETS_PATH,
    local_cache_path=LOCAL_PRESETS_PATH,
    preset_dir=LOCAL_PRESET_DIR,
):
    """Pick closest realistic body preset to target skeletal ratios + height while strictly preserving locked sliders."""
    b0_arr = np.asarray(b0, dtype=np.float32).copy()
    a0_arr = np.asarray(a0, dtype=np.float32).copy()
    presets = load_all_presets(builtin_path=builtin_path, local_cache_path=local_cache_path, preset_dir=preset_dir)
    if not presets:
        return b0_arr, a0_arr, 'template', {}

    t_feat = np.asarray(target_feat, dtype=np.float32)
    t_skel = (target_meta or {}).get('skeletal_proportions') or (target_meta or {}).get('proportions') or {}
    t_loose = bool((target_meta or {}).get('clothed_loose', False))

    # Clothing-invariant feature indices + waist/hip/thigh cues (discounted if loose clothes)
    feat_specs = [
        (0, 0.015, 1.40),   # sh_dist / S
        (9, 0.015, 1.35),   # hip_dist / S
        (5, 0.020, 0.45 if t_loose else 1.00),  # waist_w
        (8, 0.020, 0.55 if t_loose else 1.15),  # hip_out_w
        (10, 0.015, 0.50 if t_loose else 1.05), # thigh_up_w
        (12, 0.012, 0.85),  # calf_w
        (16, 0.030, 0.90),  # leg_torso
    ]
    skel_specs = [
        ('sh_bone_ratio', 0.020, 1.25),
        ('hip_bone_ratio', 0.018, 1.20),
        ('sh_to_hip_bone', 0.14, 1.10),
        ('upper_lower_ratio', 0.045, 0.95),
    ]

    best_pr = presets[0]
    best_cost = float('inf')
    for pr in presets:
        nom_h = float(pr.get('nominal_cm', 162.0))
        cost = (abs(nom_h - float(target_cm)) / 10.0) * 0.55
        w_sum = 0.55

        p_feat = pr.get('feat_2d') or []
        if len(p_feat) >= 18 and len(t_feat) >= 18:
            for idx, sc, wt in feat_specs:
                if float(t_feat[idx]) > 1e-4 and float(p_feat[idx]) > 1e-4:
                    cost += wt * (abs(float(p_feat[idx]) - float(t_feat[idx])) / sc)
                    w_sum += wt

        p_skel = pr.get('skeletal') or {}
        for key, sc, wt in skel_specs:
            tv = float(t_skel.get(key, 0.0) or 0.0)
            pv = float(p_skel.get(key, 0.0) or 0.0)
            if tv > 1e-4 and pv > 1e-4:
                cost += wt * (abs(pv - tv) / sc)
                w_sum += wt

        norm_cost = cost / max(w_sum, 1e-4)
        if norm_cost < best_cost:
            best_cost = norm_cost
            best_pr = pr

    b_out = np.asarray(best_pr['body'], dtype=np.float32).copy()
    b_out[[0, 7, 8, 32]] = b0_arr[[0, 7, 8, 32]]
    b_out = body_fit.inherit_body(b_out, b0_arr, locks)
    a_out = np.asarray(best_pr.get('abmx', a0_arr), dtype=np.float32).copy()
    if a_out.shape != (5,):
        a_out = a0_arr.copy()
    return b_out, a_out, str(best_pr.get('name', 'preset')), dict(
        preset=best_pr.get('name'),
        label=best_pr.get('label', ''),
        source=best_pr.get('source', ''),
        nominal_cm=best_pr.get('nominal_cm'),
        match_cost=round(float(best_cost), 4),
    )
