"""Calibrate HS2 female body sliders & body ABMX against live renders."""
import hashlib
import time
import numpy as np
from tools.client import ROOT, WORK
from engine.vision import image
from engine.body_maker import body_session, body_render, body_capture, body_abmx, solve_height
from engine.body_vision import analyze_front, analyze_side, BODY_FEATURES, SIDE_FEATURES

# All shapeValueBody indices except 0 (ssHeight, solved via bodymeasure) and 7,8,32 (nipples)
FRONT_SLIDERS = [1, 4, 9, 10, 12, 14, 16, 18, 19, 21, 23, 25, 26, 27, 28, 29, 30, 31]
SIDE_SLIDERS = [1, 2, 3, 6, 11, 13, 15, 17, 20, 22, 23, 24, 25, 26, 27]
ACTIVE_SLIDERS = sorted(set(FRONT_SLIDERS) | set(SIDE_SLIDERS))


def main():
    t0 = time.monotonic()
    step = 0.22
    abmx_step = 0.08
    n_f = len(BODY_FEATURES)
    n_s = len(SIDE_FEATURES)
    J_front = np.zeros((n_f, 33), dtype=np.float32)
    J_side = np.zeros((n_s, 33), dtype=np.float32)
    J_abmx_f = np.zeros((n_f, 5), dtype=np.float32)
    J_abmx_s = np.zeros((n_s, 5), dtype=np.float32)

    with body_session('base', hide_clothes=True) as (_, _, b0, a0):
        b_base, meas = solve_height(165.0, b0, a0)
        print('Calibrate base measure:', meas, flush=True)
        body_render('bcal_base_f', b_base, a0, yaw=0.0, delay=0.25)
        body_capture('bcal_base_s', yaw=90.0)
        base_f, _, meta_f, _ = analyze_front(image(WORK / 'bcal_base_f.png'))
        base_s, _, _, _ = analyze_side(image(WORK / 'bcal_base_s.png'))
        print('Base front confidence:', meta_f['confidence'], flush=True)

        confs = [meta_f['confidence']]
        for idx in ACTIVE_SLIDERS:
            if idx in FRONT_SLIDERS:
                f_pair = []
                for sgn in (-1, 1):
                    y = b_base.copy()
                    y[idx] = float(np.clip(y[idx] + sgn * step, -0.35, 1.35))
                    p = body_render(f'bcal_f_{idx}_{sgn}', y, a0, yaw=0.0, delay=0.22)
                    feat, _, mf, _ = analyze_front(image(p))
                    confs.append(mf['confidence'])
                    f_pair.append((y[idx] - b_base[idx], feat))
                dx = f_pair[1][0] - f_pair[0][0]
                if abs(dx) > 0.05:
                    diff = f_pair[1][1] - f_pair[0][1]
                    noise = np.abs(0.5 * (f_pair[1][1] + f_pair[0][1]) - base_f)
                    stable = np.abs(diff) > np.maximum(0.0012, noise * 1.8)
                    J_front[:, idx] = np.where(stable, diff / dx, 0.0)

            if idx in SIDE_SLIDERS:
                s_pair = []
                for sgn in (-1, 1):
                    y = b_base.copy()
                    y[idx] = float(np.clip(y[idx] + sgn * step, -0.35, 1.35))
                    p = body_render(f'bcal_s_{idx}_{sgn}', y, a0, yaw=90.0, delay=0.22)
                    feat_s, _, _, _ = analyze_side(image(p))
                    s_pair.append((y[idx] - b_base[idx], feat_s))
                dx = s_pair[1][0] - s_pair[0][0]
                if abs(dx) > 0.05:
                    diff = s_pair[1][1] - s_pair[0][1]
                    noise = np.abs(0.5 * (s_pair[1][1] + s_pair[0][1]) - base_s)
                    stable = np.abs(diff) > np.maximum(0.0012, noise * 1.8)
                    J_side[:, idx] = np.where(stable, diff / dx, 0.0)
            print(f'Slider {idx:2d} done', flush=True)

        # Calibrate 5 body ABMX groups
        for gi in range(5):
            fp, sp = [], []
            for sgn in (-1, 1):
                aa = a0.copy()
                aa[gi] = float(np.clip(aa[gi] + sgn * abmx_step, 0.80, 1.20))
                pf = body_render(f'bcal_af_{gi}_{sgn}', b_base, aa, yaw=0.0, delay=0.24)
                ps = body_capture(f'bcal_as_{gi}_{sgn}', yaw=90.0)
                ff, _, mf, _ = analyze_front(image(pf))
                fs, _, _, _ = analyze_side(image(ps))
                confs.append(mf['confidence'])
                fp.append((aa[gi] - a0[gi], ff))
                sp.append((aa[gi] - a0[gi], fs))
            dx = fp[1][0] - fp[0][0]
            if abs(dx) > 0.02:
                df = fp[1][1] - fp[0][1]
                nf = np.abs(0.5 * (fp[1][1] + fp[0][1]) - base_f)
                J_abmx_f[:, gi] = np.where(np.abs(df) > np.maximum(0.0012, nf * 1.8), df / dx, 0.0)
                ds = sp[1][1] - sp[0][1]
                ns = np.abs(0.5 * (sp[1][1] + sp[0][1]) - base_s)
                J_abmx_s[:, gi] = np.where(np.abs(ds) > np.maximum(0.0012, ns * 1.8), ds / dx, 0.0)
            print(f'ABMX {gi} done', flush=True)

        body_render('bcal_end_f', b_base, a0, yaw=0.0, delay=0.22)
        end_f, _, _, _ = analyze_front(image(WORK / 'bcal_end_f.png'))
        print('Drift max:', float(np.max(np.abs(end_f - base_f))), 'min conf:', min(confs), flush=True)

    for name, row in zip(BODY_FEATURES, J_front):
        top = [(int(i), round(float(row[i]), 3)) for i in np.argsort(-np.abs(row))[:3] if row[i] != 0]
        print('F', name, top)
    for name, row in zip(SIDE_FEATURES, J_side):
        top = [(int(i), round(float(row[i]), 3)) for i in np.argsort(-np.abs(row))[:3] if row[i] != 0]
        print('S', name, top)

    sha = hashlib.sha256((WORK / 'base.png').read_bytes()).hexdigest()
    models = ROOT / 'models'
    models.mkdir(exist_ok=True)
    np.savez(
        models / 'body_base.npz',
        J_front=J_front,
        J_side=J_side,
        J_abmx_f=J_abmx_f,
        J_abmx_s=J_abmx_s,
        base_front=base_f,
        base_side=base_s,
        base_values=b_base,
        base_abmx=a0,
        sha=sha,
        version='0.5.0',
    )
    print(f'Saved models/body_base.npz in {time.monotonic() - t0:.1f}s')


if __name__ == '__main__':
    main()
