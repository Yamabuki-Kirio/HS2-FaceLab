"""End-to-end synthetic target body fitting & head-preservation verification."""
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
from tools.client import ROOT, WORK
from tools.cards import read, face, body, custom_parts, msgpack
from engine.body_maker import body_session, body_render, body_capture, solve_height
from engine.body_project import BodyProject, _strip_null_ext


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    tpl = WORK / 'base.png'
    tpl_sha = sha(tpl)
    front_goal = WORK / 'body_synth_front.png'
    side_goal = WORK / 'body_synth_side.png'
    out_card = WORK / 'body_synth_out.png'
    out_card.unlink(missing_ok=True)

    # 1. Create a distinct synthetic target body at 160.0 cm
    with body_session('base', hide_clothes=True) as (_, _, b0, a0):
        b_goal = b0.copy()
        b_goal[1] = float(np.clip(b0[1] + 0.18, 0.0, 1.0))   # fuller bust
        b_goal[16] = float(np.clip(b0[16] - 0.22, 0.0, 1.0)) # slimmer rib/waist
        b_goal[19] = float(np.clip(b0[19] - 0.25, 0.0, 1.0)) # slimmer waistUpW
        b_goal[21] = float(np.clip(b0[21] - 0.22, 0.0, 1.0)) # slimmer waistLowW
        b_goal[25] = float(np.clip(b0[25] - 0.22, 0.0, 1.0)) # slimmer thighUp
        b_goal[27] = float(np.clip(b0[27] - 0.20, 0.0, 1.0)) # slimmer calf
        b_goal, goal_meas = solve_height(160.0, b_goal, a0)
        print('Synthetic target measure:', goal_meas, flush=True)
        p_f = body_render('body_synth_front', b_goal, a0, yaw=0.0, delay=0.28)
        p_s = body_capture('body_synth_side', yaw=90.0)
        assert p_f == front_goal and p_s == side_goal

    # 2. Run CLI body_fit.py (front photo + height 160.0 cm)
    cmd = [
        sys.executable, '-X', 'utf8', str(ROOT / 'body_fit.py'),
        '--card', str(tpl),
        '--photo', str(front_goal),
        '--height', '160.0',
        '--out', str(out_card),
    ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    print(res.stdout, flush=True)
    if res.returncode:
        print('STDERR:', res.stderr, flush=True)
        res.check_returncode()

    # Find project folder from stdout
    proj_line = next(l for l in res.stdout.splitlines() if l.startswith('Project:'))
    proj_dir = Path(proj_line.split(':', 1)[1].strip())
    p = BodyProject(proj_dir)
    fit_hist = p.data['fit']
    print('Fit history errors:', [round(h['error'], 4) for h in fit_hist], flush=True)
    assert len(fit_hist) >= 2, 'Expected multiple closed-loop iterations'
    assert fit_hist[-1]['error'] < fit_hist[0]['error'], 'Closed-loop error did not decrease!'

    # 3. Verify exported card preserves head & hits target height
    _, tpl_blocks = read(tpl)
    _, out_blocks = read(out_card)
    assert sha(tpl) == tpl_sha, 'Input template modified!'
    assert np.allclose(face(out_blocks)['shapeValueFace'], face(tpl_blocks)['shapeValueFace'], atol=1e-6, rtol=0)
    assert np.isclose(body(out_blocks)['shapeValueBody'][9], body(tpl_blocks)['shapeValueBody'][9], atol=1e-6, rtol=0), 'HeadSize changed despite lock!'
    assert len(tpl_blocks['Custom']) > 0
    th = _strip_null_ext(msgpack.unpackb(custom_parts(tpl_blocks)[2], strict_map_key=False))
    oh = _strip_null_ext(msgpack.unpackb(custom_parts(out_blocks)[2], strict_map_key=False))
    assert th['kind'] == oh['kind'] and len(th['parts']) == len(oh['parts'])
    for tp, op in zip(th['parts'], oh['parts']):
        for k, v in tp.items():
            assert op[k] == v, f'Hair field {k} changed'

    exp = p.data['exports'][-1]
    assert exp['head_preserved'] is True
    assert abs(exp['measure']['height_cm'] - 160.0) <= 0.25
    print('Export verification:', exp, flush=True)

    # 4. Also test Round 2 multi-select advance on the same project
    r1_ids = p.current['ids']
    p.select([r1_ids[0], r1_ids[1]])
    p.advance(locks=('头身比',), abmx=False)
    assert p.current['depth'] == 2
    assert p.current['ids'][0] == r1_ids[0]
    print('Round 2 multi-select advance passed in', p.current['seconds'], 's', flush=True)
    print('ALL BODY FIT E2E TESTS PASSED!')


if __name__ == '__main__':
    main()
