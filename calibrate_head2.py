"""Calibrate 54 native sliders + 12 key facial ABMX channels (40-dim dense features) for headId=1/2."""
import hashlib
import sys
import time
import numpy as np
from tools.client import ROOT, WORK, request
from tools.cards import read, face
from engine import maker
from engine.vision import image
from engine.fde import FDE_BONES, default_abmx
from engine.appearance import set_appear
from engine.face_metrics import DENSE_FEATURES, dense_features

ABMX_CHANNELS = [
    ('cf_J_Mouthup', None, 1, 0.14),
    ('cf_J_MouthLow', None, 1, 0.14),
    ('cf_J_Mouthup', None, 5, 0.025),
    ('cf_J_MouthLow', None, 5, 0.025),
    ('cf_J_CheekLow_L', 'cf_J_CheekLow_R', 0, 0.14),
    ('cf_J_CheekUp_L', 'cf_J_CheekUp_R', 0, 0.12),
    ('cf_J_ChinTip_s', None, 0, 0.14),
    ('cf_J_ChinTip_s', None, 1, 0.14),
    ('cf_J_Nose_tip', None, 0, 0.14),
    ('cf_J_Nose_tip', None, 1, 0.14),
    ('cf_J_Eye02_s_L', 'cf_J_Eye02_s_R', 5, 0.025),
    ('cf_J_Eye04_s_L', 'cf_J_Eye04_s_R', 5, 0.025),
]


def write_abmx(abmx):
    lines = [f"{k} {','.join(map(str, abmx[k].tolist()))}" for k in FDE_BONES]
    (WORK / 'cal_abmx.txt').write_text('\n'.join(lines), encoding='utf8')
    request('faceabmx', 'cal_abmx')


def calibrate_template(tpl_name, model_name):
    t0 = time.monotonic()
    tpl = WORK / f'{tpl_name}.png'
    assert tpl.exists(), f'Missing {tpl}'
    head_id = int(face(read(tpl)[1])['headId'])
    n_feat = len(DENSE_FEATURES)
    J_native = np.zeros((n_feat, 54), dtype=np.float32)
    J_abmx = np.zeros((n_feat, len(ABMX_CHANNELS)), dtype=np.float32)

    with maker.session(tpl_name) as x0:
        request('faceabmx', 'reset')
        set_appear(dict(hairFrontId=0, hairSideId=0))
        base_abmx = default_abmx()
        p_base = maker.render(f'cal_{model_name}_base', x0, 0.28)
        f_base = dense_features(image(p_base))

        # 1. Native sliders 0..53
        step = 0.18
        for i in range(54):
            pair = []
            for sgn in (-1, 1):
                y = x0.copy()
                y[i] = float(np.clip(y[i] + sgn * step, -0.30, 1.30))
                p = maker.render(f'cal_{model_name}_n_{i}_{sgn}', y, 0.22)
                pair.append((y[i] - x0[i], dense_features(image(p))))
                p.unlink(missing_ok=True)
            dx = pair[1][0] - pair[0][0]
            if abs(dx) > 0.05:
                diff = pair[1][1] - pair[0][1]
                noise = np.abs(0.5 * (pair[1][1] + pair[0][1]) - f_base)
                stable = np.abs(diff) > np.maximum(0.0012, noise * 2.0)
                J_native[:, i] = np.where(stable, diff / dx, 0.0)
            if i % 10 == 0:
                print(f'[{model_name}] Native {i}/54 done', flush=True)

        maker.apply(x0)
        # 2. Key sculpting ABMX channels
        for ci, (bone, twin, off, stp) in enumerate(ABMX_CHANNELS):
            pair = []
            for sgn in (-1, 1):
                ab = {k: v.copy() for k, v in base_abmx.items()}
                ab[bone][off] += sgn * stp
                if twin:
                    ab[twin][off] += sgn * stp
                write_abmx(ab)
                p = maker.render(f'cal_{model_name}_a_{ci}_{sgn}', x0, 0.24)
                pair.append((2.0 * stp if sgn == 1 else 0.0, dense_features(image(p))))
                p.unlink(missing_ok=True)
            diff = pair[1][1] - pair[0][1]
            noise = np.abs(0.5 * (pair[1][1] + pair[0][1]) - f_base)
            stable = np.abs(diff) > np.maximum(0.0012, noise * 2.0)
            J_abmx[:, ci] = np.where(stable, diff / (2.0 * stp), 0.0)
            print(f'[{model_name}] ABMX {ci} ({bone}[{off}]) done', flush=True)

        request('faceabmx', 'reset')
        p_end = maker.render(f'cal_{model_name}_end', x0, 0.24)
        f_end = dense_features(image(p_end))
        p_base.unlink(missing_ok=True)
        p_end.unlink(missing_ok=True)
        print(f'[{model_name}] Drift max:', float(np.max(np.abs(f_end - f_base))), flush=True)

    sha = hashlib.sha256(tpl.read_bytes()).hexdigest()
    dst = ROOT / 'models' / f'{model_name}.npz'
    dst.parent.mkdir(exist_ok=True)
    np.savez(
        dst,
        J_native=J_native,
        J_abmx=J_abmx,
        base=f_base,
        values=x0,
        sha=sha,
        head_id=head_id,
        version='0.6.0',
    )
    print(f'Saved {dst} (n_feat={n_feat}, head_id={head_id}) in {time.monotonic() - t0:.1f}s', flush=True)


def main():
    targets = sys.argv[1:] or ['head1', 'head2']
    for t in targets:
        if t == 'head1':
            calibrate_template('head1_base', 'head1')
        elif t == 'head2':
            calibrate_template('head2_base', 'head2')
        else:
            raise ValueError(f'Unknown target: {t}')


if __name__ == '__main__':
    main()
