"""Cycle 4: Multi-Angle 3D & UV Grazing Seam Verification (0°, +25°, -25°, +58°)."""
import shutil
import sys
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.client import WORK
from engine import maker, face_overlay

ANGLES = [
    ('0° Front', 0.0, 0.0),
    ('+25° 3/4', 25.0, 0.0),
    ('-25° 3/4', -25.0, 0.0),
    ('+58° Profile', 58.0, -3.0),
]


def _capture_card_angles(card_name, tpl_name, tag, out_dir):
    shutil.copyfile(WORK / f'{card_name}.png', WORK / f'c4_{tag}.png')
    imgs = []
    with maker.session(tpl_name):
        face_overlay.set_overlay(None, 'under')
        face_overlay.set_overlay(None, 'over')
        maker.load(f'c4_{tag}')
        for idx, (lbl, yaw, pitch) in enumerate(ANGLES):
            p = maker.capture_angle(f'c4_{tag}_{idx}', yaw=yaw, pitch=pitch)
            dst = out_dir / f'{tag}_{idx}.png'
            shutil.copyfile(p, dst)
            imgs.append((lbl, dst))
        face_overlay.set_overlay(None, 'under')
        face_overlay.set_overlay(None, 'over')
    return imgs


def main():
    out_dir = WORK / 'cycle4'
    out_dir.mkdir(parents=True, exist_ok=True)
    tpl_name = 'v2tpl_head1_base'
    shutil.copyfile(WORK / 'head1_base.png', WORK / (tpl_name + '.png'))

    rows = [
        ('Card A (Pure 3D)', _capture_card_angles('v2_cycle2_pure', tpl_name, 'card_a', out_dir)),
        ('Card B (Closed-Loop UV)', _capture_card_angles('v2_cycle3_overlay', tpl_name, 'card_b', out_dir)),
    ]

    tile = 384
    sheet = Image.new('RGB', (tile * len(ANGLES), (tile + 34) * len(rows)), (21, 24, 29))
    dr = ImageDraw.Draw(sheet)
    for r_idx, (r_title, imgs) in enumerate(rows):
        y0 = r_idx * (tile + 34)
        for c_idx, (a_lbl, p) in enumerate(imgs):
            im = Image.open(p).convert('RGB').resize((tile, tile), Image.BICUBIC)
            sheet.paste(im, (c_idx * tile, y0))
            dr.text((c_idx * tile + 10, y0 + tile + 8), f'{r_title} | {a_lbl}', fill=(227, 232, 237))
    out_png = out_dir / 'multi_angle_audit.png'
    sheet.save(out_png)
    print(f'[Cycle 4] Saved multi-angle sheet -> {out_png}', flush=True)


if __name__ == '__main__':
    main()
