"""M1 verification for HS2.FaceLab.dll 0.6.0: faceabmx, appearread/set, catalog, faceuv, faceoverlay."""
import struct
import time
import cv2
import numpy as np
from PIL import Image
from tools.client import WORK, request


def wait_maker_060():
    entered = False
    for _ in range(90):
        beat = WORK / 'heartbeat.txt'
        probe = WORK / 'probe.txt'
        if beat.exists() and time.time() - beat.stat().st_mtime < 6 and beat.read_text().strip() == '0.6.0':
            st = probe.read_text().splitlines() if probe.exists() else []
            if any(l.startswith('Maker ready') for l in st):
                time.sleep(1.0)
                return
            if 'title ready' in st and not entered:
                request('maker')
                entered = True
        time.sleep(1.0)
    raise RuntimeError('Timeout waiting for FaceLab 0.6.0 Maker ready')


def read_fuv(path):
    raw = path.read_bytes()
    assert raw[:4] == b'FUV1'
    nv, nt = struct.unpack_from('<ii', raw, 4)
    verts = np.frombuffer(raw, dtype='<f4', count=nv * 5, offset=12).reshape(nv, 5)
    tris = np.frombuffer(raw, dtype='<i4', count=nt * 3, offset=12 + nv * 20).reshape(nt, 3)
    return verts, tris


def parse_kv(text):
    out = {}
    for line in text.splitlines():
        if '=' in line:
            k, v = line.split('=', 1)
            out[k.strip()] = v.strip()
    return out


def parse_abmx(text):
    out = {}
    for line in text.splitlines():
        if ' ' in line:
            k, v = line.strip().split(' ', 1)
            out[k] = np.fromstring(v, dtype=np.float32, sep=',')
    return out


def main():
    wait_maker_060()
    bak = 'v2_m1_backup'
    for p in [WORK / (bak + '.png'), WORK / (bak + '_cov.png'), WORK / 'v2_m1_card.png']:
        p.unlink(missing_ok=True)
    old_face = request('read')
    request('capture', bak + '_cov', 0, 0.5, 0, 19, 9)
    request('save', bak, bak + '_cov')

    try:
        # 1. Load head2_base
        request('load', 'head2_base')
        time.sleep(1.4)
        request('pose', 'lock')
        time.sleep(0.5)

        # 2. Verify catalog enumeration
        for cat in (314, 315, 316, 317, 319, 320, 322, 300, 301, 302):
            fn = request('catalog', cat)
            lines = (WORK / fn).read_text(encoding='utf8').splitlines()
            print(f'Catalog {cat}: {len(lines)} items')
            assert len(lines) > 0, f'Empty catalog {cat}'

        # 3. Verify faceabmx write + readback
        fn = request('faceabmx')
        ab = parse_abmx((WORK / fn).read_text(encoding='utf8'))
        assert len(ab) == 30
        ab['cf_J_Mouthup'][1] = 1.18
        ab['cf_J_CheekLow_L'][0] = 1.07
        ab['cf_J_CheekLow_R'][0] = 1.07
        lines = [f"{k} {','.join(map(str, v.tolist()))}" for k, v in ab.items()]
        (WORK / 'v2_abmx_in.txt').write_text('\n'.join(lines), encoding='utf8')
        fn2 = request('faceabmx', 'v2_abmx_in')
        ab2 = parse_abmx((WORK / fn2).read_text(encoding='utf8'))
        assert np.allclose(ab2['cf_J_Mouthup'][1], 1.18, atol=1e-5)
        assert np.allclose(ab2['cf_J_CheekLow_L'][0], 1.07, atol=1e-5)

        # 4. Verify appearread + appearset live update
        ap_fn = request('appearread')
        ap = parse_kv((WORK / ap_fn).read_text(encoding='utf8'))
        assert int(ap['headId']) == 2, f"Expected headId=2, got {ap['headId']}"
        (WORK / 'v2_ap_in.txt').write_text('\n'.join([
            'moleId=0',
            'skinColor=0.96,0.85,0.78,1',
            'lipColor=0.78,0.42,0.44,0.65',
            'blackW=0.58',
            'blackH=0.58',
            'hlColor=1,1,1,0.92',
        ]), encoding='utf8')
        ap_fn2 = request('appearset', 'v2_ap_in')
        ap2 = parse_kv((WORK / ap_fn2).read_text(encoding='utf8'))
        assert int(ap2['moleId']) == 0
        assert np.isclose(float(ap2['blackW']), 0.58, atol=1e-5)

        # 5. Verify faceuv projection onto Capture()
        request('capture', 'v2_uv_shot', 0, 0.5, 0, 19, 9)
        uv_res = request('faceuv', 'v2_uv_shot', 0, 0.5, 0, 19, 9)
        print('faceuv:', uv_res)
        verts, tris = read_fuv(WORK / 'v2_uv_shot.fuv')
        img = cv2.imread(str(WORK / 'v2_uv_shot.png'))
        for u, v, sx, sy, facing in verts:
            if facing > 0.15 and 0 <= sx < 512 and 0 <= sy < 512:
                cv2.circle(img, (int(round(sx)), int(round(sy))), 1, (80, 235, 190), -1)
        cv2.imwrite(str(WORK / 'v2_uv_proj_check.png'), img)

        # 6. Verify faceoverlay injection + save + reload persistence
        ov = np.zeros((1024, 1024, 4), dtype=np.uint8)
        front_uv = verts[verts[:, 4] > 0.5]
        cu = int(np.clip(np.median(front_uv[:, 0]) * 1024, 60, 960))
        cv_y = int(np.clip((1.0 - np.median(front_uv[:, 1])) * 1024, 60, 960))
        ov[cv_y - 30:cv_y + 30, cu - 30:cu + 30] = [255, 40, 200, 220]
        Image.fromarray(ov, 'RGBA').save(WORK / 'v2_ov_test.png')
        print('faceoverlay apply:', request('faceoverlay', 'over', 'v2_ov_test'))
        time.sleep(0.3)
        request('capture', 'v2_ov_before_save', 0, 0.5, 0, 19, 9)
        request('save', 'v2_m1_card', 'v2_ov_before_save')

        # Reload base then reload v2_m1_card and verify ABMX + appear + overlay
        request('load', 'head2_base')
        time.sleep(1.3)
        request('load', 'v2_m1_card')
        time.sleep(1.4)
        request('pose', 'lock')
        time.sleep(0.5)
        request('capture', 'v2_ov_after_reload', 0, 0.5, 0, 19, 9)
        ab_rel = parse_abmx((WORK / request('faceabmx')).read_text(encoding='utf8'))
        ap_rel = parse_kv((WORK / request('appearread')).read_text(encoding='utf8'))
        assert np.allclose(ab_rel['cf_J_Mouthup'][1], 1.18, atol=1e-5)
        assert np.isclose(float(ap_rel['blackW']), 0.58, atol=1e-5)

        a_img = np.asarray(Image.open(WORK / 'v2_ov_before_save.png').convert('RGB'), dtype=np.float32)
        b_img = np.asarray(Image.open(WORK / 'v2_ov_after_reload.png').convert('RGB'), dtype=np.float32)
        u_img = np.asarray(Image.open(WORK / 'v2_uv_shot.png').convert('RGB'), dtype=np.float32)
        ov_diff = float(np.abs(a_img - u_img).mean())
        rel_diff = float(np.abs(a_img - b_img).mean())
        print(f'Overlay visual diff vs no-overlay={ov_diff:.3f}, reload MAE={rel_diff:.4f}')
        assert ov_diff > 0.15, 'Overlay did not appear in render!'
        assert rel_diff < 0.25, f'Overlay/ABMX reload mismatch MAE={rel_diff}'

        print('faceoverlay clear:', request('faceoverlay', 'over', 'clear'))
        print('V2 M1 VERIFICATION PASSED!')
    finally:
        request('pose', 'release')
        request('load', bak)
        time.sleep(1.5)
        assert request('read') == old_face
        print('Maker restored.')


if __name__ == '__main__':
    main()
