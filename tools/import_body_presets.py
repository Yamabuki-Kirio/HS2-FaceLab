"""CLI to build built-in measured body presets and scan local presets/body/*.png cards."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.body_presets import build_builtin_presets_live, scan_local_presets
from body_fit import ensure_maker


def main():
    ap = argparse.ArgumentParser(description='构建 BodyLab 内置写实体型库或扫描本地 presets/body/ 人物卡')
    ap.add_argument('--build-builtins', action='store_true', help='连接 HS2 实测并生成内置写实模板 models/body_presets.json')
    ap.add_argument('--no-live', action='store_true', help='仅离线校验 presets/body/ 中的人物卡（不实测 3D 骨骼与 2D 轮廓）')
    args = ap.parse_args()

    if args.build_builtins or (not args.no_live):
        ensure_maker()

    if args.build_builtins:
        out_p, recs = build_builtin_presets_live()
        print(f'[Builtins] Saved {len(recs)} archetypes to {out_p}', flush=True)
        for r in recs:
            m = r['measure_3d']
            print(
                f"  - {r['name']:16s} | h={m.get('height_cm', -1):.1f}cm "
                f"w={m.get('waist_cm', -1):.1f} h={m.get('hip_cm', -1):.1f} b={m.get('bust_cm', -1):.1f} "
                f"head_r={m.get('head_h_ratio', -1):.4f} sh_r={m.get('sh_ratio', -1):.4f} ul={m.get('upper_lower_3d', -1):.3f}",
                flush=True,
            )

    local_recs, skipped = scan_local_presets(measure_live=not args.no_live)
    print(f'[Local presets/body/] imported={len(local_recs)}, skipped={len(skipped)}', flush=True)
    for fn, why in skipped:
        print(f'  [skipped] {fn}: {why}', flush=True)


if __name__ == '__main__':
    main()
