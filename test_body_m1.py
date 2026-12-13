"""M1 verification for HS2 BodyLab plugin commands and card preservation."""
import hashlib, shutil, time
import numpy as np
from PIL import Image
from tools.client import WORK, request
from tools.cards import read, face, body, custom_parts

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def parse_floats(text, n):
    arr = np.fromstring(text, dtype=np.float32, sep=',')
    if arr.shape != (n,) or not np.isfinite(arr).all():
        raise ValueError(f'Expected {n} floats, got {arr.shape}: {text[:120]}')
    return arr

def parse_measure(text):
    out = {}
    for part in text.split():
        k, v = part.split('=')
        out[k] = float(v)
    return out

def mae(p1, p2):
    a = np.asarray(Image.open(p1).convert('RGB'), dtype=np.float32)
    b = np.asarray(Image.open(p2).convert('RGB'), dtype=np.float32)
    return float(np.abs(a - b).mean())

def solve_height_cm(b_init, target_cm):
    b = b_init.copy()
    x0 = float(b[0])
    def meas(x):
        b[0] = x
        parse_floats(request('bodyapply', ','.join(map(str, b))), 33)
        time.sleep(0.18)
        return parse_measure(request('bodymeasure'))['height_cm']
    h0 = meas(x0)
    if abs(h0 - target_cm) <= 0.12:
        return b, h0
    x1 = float(np.clip(x0 + (target_cm - h0) * 0.04, -0.8, 1.8))
    h1 = meas(x1)
    for _ in range(5):
        if abs(h1 - target_cm) <= 0.12:
            break
        slope = (h1 - h0) / (x1 - x0) if abs(x1 - x0) > 1e-5 else 25.0
        if abs(slope) < 1e-3:
            slope = 25.0
        x2 = float(np.clip(x1 + (target_cm - h1) / slope, -0.8, 1.8))
        if abs(x2 - x1) < 1e-5:
            break
        x0, h0 = x1, h1
        x1, h1 = x2, meas(x2)
    return b, h1

def main():
    base_src = WORK / 'base.png'
    tpl = WORK / 'body_m1_tpl.png'
    shutil.copyfile(base_src, tpl)
    base_sha = sha(base_src)
    tpl_sha = sha(tpl)

    # Backup current Maker state
    bak_name = 'body_m1_backup'
    for f in [WORK / (bak_name + '.png'), WORK / (bak_name + '_preview.png'),
              WORK / 'body_m1_card.png', WORK / 'body_m1_control.png']:
        f.unlink(missing_ok=True)
    old_face = parse_floats(request('read'), 59)
    old_extra = parse_floats(request('extras'), 11)
    old_body = parse_floats(request('bodyread'), 33)
    old_abmx = parse_floats(request('bodyabmx'), 5)
    request('capture', bak_name + '_preview', 0, 0.5, 0, 19, 9)
    request('save', bak_name, bak_name + '_preview')

    try:
        # 1. Load unmodified template & save control card
        request('load', 'body_m1_tpl')
        time.sleep(1.4)
        request('capture', 'body_m1_ctrl_cov', 0, 0.5, 0, 19, 9)
        request('save', 'body_m1_control', 'body_m1_ctrl_cov')

        # 2. Lock pose, hide clothes, read baseline & capture A + side
        request('pose', 'lock')
        request('bodyclothes', 'hide')
        time.sleep(0.5)
        f0 = parse_floats(request('read'), 59)
        e0 = parse_floats(request('extras'), 11)
        b0 = parse_floats(request('bodyread'), 33)
        a0 = parse_floats(request('bodyabmx'), 5)
        m0 = parse_measure(request('bodymeasure'))
        print('Baseline measure:', m0)
        print('Baseline capture:', request('bodycapture', 'body_m1_A', 0, 22, 512, 768))
        request('bodycapture', 'body_m1_side', 90, 22, 512, 768)

        # 3. Solve height to 168.0 cm + perturb waist/hip/thigh + body ABMX
        b_test, h_after = solve_height_cm(b0, 168.0)
        b_test[19] = float(np.clip(b_test[19] - 0.35, -0.2, 1.2))  # ssWaistUpW
        b_test[21] = float(np.clip(b_test[21] - 0.30, -0.2, 1.2))  # ssWaistLowW
        b_test[23] = float(np.clip(b_test[23] + 0.35, -0.2, 1.2))  # ssHip
        b_test[25] = float(np.clip(b_test[25] - 0.30, -0.2, 1.2))  # ssThighUp
        b_applied = parse_floats(request('bodyapply', ','.join(map(str, b_test))), 33)
        a_test = a0.copy()
        a_test[0] = 1.06  # leg_up_len
        a_applied = parse_floats(request('bodyabmx', ','.join(map(str, a_test))), 5)
        time.sleep(0.45)
        m_b = parse_measure(request('bodymeasure'))
        print('Modified measure (before re-solve):', m_b)
        b_test, h_final = solve_height_cm(b_applied, 168.0)
        time.sleep(0.35)
        m_b2 = parse_measure(request('bodymeasure'))
        print('Modified measure (re-solved 168cm):', m_b2)
        request('bodycapture', 'body_m1_B', 0, 22, 512, 768)

        # 4. Restore original body & ABMX, capture A2
        parse_floats(request('bodyapply', ','.join(map(str, b0))), 33)
        parse_floats(request('bodyabmx', ','.join(map(str, a0))), 5)
        time.sleep(0.45)
        request('bodycapture', 'body_m1_A2', 0, 22, 512, 768)

        mae_ab = mae(WORK / 'body_m1_A.png', WORK / 'body_m1_B.png')
        mae_aa2 = mae(WORK / 'body_m1_A.png', WORK / 'body_m1_A2.png')
        print(f'MAE(A, B) = {mae_ab:.4f}, MAE(A, A2) = {mae_aa2:.4f}')
        assert mae_ab > 0.8, f'Expected visible change, got MAE(A,B)={mae_ab}'
        assert mae_aa2 < 0.5, f'Expected full restoration, got MAE(A,A2)={mae_aa2}'

        # 5. Re-apply B + ABMX, restore clothes, capture cover, save card
        parse_floats(request('bodyapply', ','.join(map(str, b_test))), 33)
        parse_floats(request('bodyabmx', ','.join(map(str, a_test))), 5)
        time.sleep(0.35)
        request('bodyclothes', 'restore')
        time.sleep(0.4)
        request('capture', 'body_m1_save_cov', 0, 0.5, 0, 19, 9)
        request('save', 'body_m1_card', 'body_m1_save_cov')

        # 6. Reload template, then reload saved card & verify everything
        request('load', 'body_m1_tpl')
        time.sleep(1.3)
        request('load', 'body_m1_card')
        time.sleep(1.4)
        request('pose', 'lock')
        request('bodyclothes', 'hide')
        time.sleep(0.5)

        f_rel = parse_floats(request('read'), 59)
        e_rel = parse_floats(request('extras'), 11)
        b_rel = parse_floats(request('bodyread'), 33)
        a_rel = parse_floats(request('bodyabmx'), 5)
        m_rel = parse_measure(request('bodymeasure'))
        request('bodycapture', 'body_m1_B2', 0, 22, 512, 768)
        mae_bb2 = mae(WORK / 'body_m1_B.png', WORK / 'body_m1_B2.png')
        print('Reloaded measure:', m_rel)
        print(f'MAE(B, B2) = {mae_bb2:.4f}')

        # Binary card checks
        _, ctrl_blocks = read(WORK / 'body_m1_control.png')
        n_end, card_blocks = read(WORK / 'body_m1_card.png')
        cf, cb, ch = custom_parts(ctrl_blocks)
        nf, nb, nh = custom_parts(card_blocks)
        assert sha(base_src) == base_sha and sha(tpl) == tpl_sha, 'Input card modified!'
        assert np.allclose(f_rel, f0, atol=1e-6, rtol=0), 'Face sliders changed!'
        assert np.allclose(e_rel, e0, atol=1e-6, rtol=0), 'Face extras changed!'
        assert cf == nf, 'Custom face bytes changed!'
        assert ch == nh, 'Custom hair bytes changed!'
        assert np.allclose(b_rel, b_test, atol=1e-6, rtol=0), 'Body sliders mismatch on reload!'
        assert np.allclose(a_rel, a_test, atol=1e-5, rtol=0), 'Body ABMX mismatch on reload!'
        assert np.allclose(body(card_blocks)['shapeValueBody'], b_test, atol=1e-6, rtol=0), 'Card binary body mismatch!'
        assert abs(m_rel['height_cm'] - 168.0) <= 0.2, f'Height mismatch: {m_rel["height_cm"]}'
        assert mae_bb2 < 0.5, f'Reload visual mismatch MAE(B,B2)={mae_bb2}'
        assert (WORK / 'body_m1_card.png').read_bytes()[:n_end] == (WORK / 'body_m1_save_cov.png').read_bytes(), 'Card cover not updated!'
        print('BODY M1 PASSED!')
    finally:
        request('pose', 'release')
        request('load', bak_name)
        time.sleep(1.5)
        assert np.allclose(old_face, parse_floats(request('read'), 59), atol=1e-5)
        assert np.allclose(old_extra, parse_floats(request('extras'), 11), atol=1e-5)
        assert np.allclose(old_body, parse_floats(request('bodyread'), 33), atol=1e-5)
        assert np.allclose(old_abmx, parse_floats(request('bodyabmx'), 5), atol=1e-5)
        print('Original Maker state restored.')

if __name__ == '__main__':
    main()
