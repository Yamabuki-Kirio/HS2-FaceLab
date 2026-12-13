"""Headless CLI for HS2 BodyLab: fit body sliders from photo + target height (cm) while preserving head."""
import argparse
import shutil
import time
from pathlib import Path
from tools.client import WORK, ready, request
from engine.body_project import BodyProject


def ensure_maker():
    if not ready():
        raise RuntimeError('未连接 HS2，请先启动游戏并进入标题画面或女性编辑器。')
    entered = False
    for _ in range(90):
        st = (WORK / 'probe.txt').read_text().splitlines() if (WORK / 'probe.txt').exists() else []
        if any(l.startswith('Maker ready') for l in st):
            time.sleep(0.5)
            return
        if 'title ready' in st and not entered:
            request('maker')
            entered = True
        time.sleep(1.0)
    raise RuntimeError('未能进入女性角色编辑器')


def main():
    ap = argparse.ArgumentParser(description='根据真人照片与身高生成 HS2 身材数据（保留头部）')
    ap.add_argument('--card', required=True, help='输入 HS2 女性人物卡 PNG 路径')
    ap.add_argument('--photo', required=True, help='目标正面身材照片路径')
    ap.add_argument('--height', required=True, type=float, help='目标身高（厘米，例如 165.0）')
    ap.add_argument('--side', default=None, help='可选侧面身材照片路径')
    ap.add_argument('--out', default=None, help='导出人物卡目标路径（可选）')
    ap.add_argument('--unlock-head-size', action='store_true', help='允许调整身形中的头身比滑块（默认锁定以严格保留头部）')
    ap.add_argument('--abmx', action='store_true', help='启用腿长/脊柱/肩宽 ABMX 比例微调')
    ap.add_argument('--manual', action='store_true', help='跳过自动拟合，仅从原卡身材生成 9 宫格候选')
    args = ap.parse_args()

    if not (120.0 <= args.height <= 220.0):
        raise ValueError('身高应在 120–220 cm 范围内')

    ensure_maker()
    locks = () if args.unlock_head_size else ('头身比',)
    p = BodyProject.create(
        card=args.card,
        photo=args.photo,
        height_cm=args.height,
        side_photo=args.side,
        manual=args.manual,
    )
    p.report = lambda s: print('[BodyLab]', s, flush=True)
    p.advance(locks=locks, abmx=args.abmx)
    best_id = p.current['ids'][0]
    card_path = p.export(best_id)
    item = p.item(best_id)
    meas = item.get('measure', {})
    print('Project:', p.folder)
    print('Exported:', card_path)
    print('Measurements (cm):', meas)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(card_path, out)
        print('Copied to:', out)


if __name__ == '__main__':
    main()
