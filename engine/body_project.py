"""Persistent body-fitting candidate graph & reload-verified card export."""
import hashlib
import json
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
import numpy as np
from PIL import Image
from tools.cards import read, face, body, custom_parts, msgpack
from tools.client import WORK, request
from . import maker, body_maker, body_fit, body_presets
from .vision import image
from .body_vision import analyze_front, analyze_side

BODY_PROJECTS = WORK / 'body_projects'


def uid():
    return uuid.uuid4().hex[:16]


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def memory():
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
            creationflags=subprocess.CREATE_NO_WINDOW,
            timeout=2,
        )
        return int(out.splitlines()[0])
    except Exception:
        return None


def validate_card(path):
    _, b = read(path)
    f = face(b)
    bd = body(b)
    p = msgpack.unpackb(b['Parameter'], strict_map_key=False)
    if p['sex'] != 1 or len(f['shapeValueFace']) != 59 or len(bd['shapeValueBody']) != 33:
        raise ValueError('需要有效的 HS2 女性人物卡')


def _strip_null_ext(obj):
    if isinstance(obj, dict):
        return {k: _strip_null_ext(v) for k, v in obj.items() if not (k == 'ExtendedSaveData' and v is None)}
    if isinstance(obj, list):
        return [_strip_null_ext(v) for v in obj]
    return obj


def _apply_delta(base_b, delta_map, allowed, has_side=False, clothed_loose=False):
    y = base_b.copy()
    aset = set(allowed)
    for idx, d in delta_map.items():
        if idx in aset:
            y[idx] = float(y[idx] + d)
    clamped = body_fit.clamp_body_sliders(y, has_side=has_side, b_anchor=base_b, clothed_loose=clothed_loose)
    for idx in aset:
        y[idx] = clamped[idx]
    return y


class BodyProject:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.file = self.folder / 'project.json'
        self.data = json.loads(self.file.read_text(encoding='utf8'))
        if self.data.get('version') != 1:
            raise ValueError('项目格式不支持')
        if not all(re.fullmatch('[0-9a-f]{16}', i) for i in self.data['candidates']):
            raise ValueError('候选编号错误')
        for e in self.data['exports']:
            if not re.fullmatch(r'body_[0-9a-f]{16}\.png', e['file']):
                raise ValueError('导出记录错误')
        self.report = lambda s: None
        self.cancel = lambda: False

    @classmethod
    def create(cls, card, photo, height_cm, side_photo=None, manual=False):
        card = Path(card)
        validate_card(card)
        if not (120.0 <= float(height_cm) <= 220.0):
            raise ValueError('目标身高需在 120–220 cm 范围内')
        rgb = image(photo)
        folder = BODY_PROJECTS / (time.strftime('%Y%m%d-%H%M%S') + '-' + uid()[:5])
        folder.mkdir(parents=True)
        Image.fromarray(rgb).save(folder / 'target.png')
        has_side = False
        if side_photo:
            srgb = image(side_photo)
            Image.fromarray(srgb).save(folder / 'side_target.png')
            has_side = True
        shutil.copyfile(card, folder / 'template.png')
        data = dict(
            version=1,
            renderer='0.5.0',
            template=digest(folder / 'template.png'),
            target_height=float(height_cm),
            has_side=has_side,
            manual=bool(manual),
            rounds=[],
            cursor=-1,
            candidates={},
            exports=[],
        )
        (folder / 'project.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
        return cls(folder)

    def save(self):
        tmp = self.file.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
        tmp.replace(self.file)

    @property
    def current(self):
        return self.data['rounds'][self.data['cursor']] if self.data['cursor'] >= 0 else None

    def item(self, i):
        return self.data['candidates'][i]

    def preview(self, i, view='front'):
        c = self.item(i)
        if view == '3q' and c.get('hash_3q'):
            path = self.folder / (i + '_3q.png')
            if digest(path) != c['hash_3q']:
                raise ValueError('3/4 预览与记录不匹配')
            return path
        if view == 'side' and c.get('hash_side'):
            path = self.folder / (i + '_side.png')
            if digest(path) != c['hash_side']:
                raise ValueError('侧面预览与记录不匹配')
            return path
        if view == 'clothed' and c.get('hash_clothed'):
            path = self.folder / (i + '_clothed.png')
            if digest(path) != c['hash_clothed']:
                raise ValueError('穿衣预览与记录不匹配')
            return path
        path = self.folder / (i + '.png')
        if digest(path) != c['hash']:
            raise ValueError('候选预览与记录不匹配')
        return path

    def select(self, ids):
        if any(i not in self.current['ids'] for i in ids):
            raise ValueError('候选不在本轮')
        self.current['selected'] = list(ids)
        self.save()

    def back(self):
        if self.data['cursor'] > 0:
            self.data['cursor'] = self.current['previous']
            self.save()

    def check(self):
        if self.cancel():
            raise InterruptedError('已取消，保留上一轮')

    def template(self):
        p = self.folder / 'template.png'
        if digest(p) != self.data['template']:
            raise ValueError('模板校验失败')
        name = 'btpl_' + self.data['template'][:20]
        dst = WORK / (name + '.png')
        if not dst.exists():
            shutil.copyfile(p, dst)
        if digest(dst) != self.data['template']:
            raise ValueError('工作副本已变化')
        return name

    def _capture_candidate(self, b, abmx, parents, seed, label, capture_side=False, clothed=False, ext_abmx=None):
        self.check()
        i = uid()
        if ext_abmx:
            body_maker.apply_body_ext_abmx(ext_abmx)
        else:
            body_maker.reset_body_ext_abmx()
        b_exact, meas = body_maker.solve_height(self.data['target_height'], b, abmx)
        p_front = body_maker.body_render(i, b_exact, abmx, yaw=0.0, delay=0.25)
        dest_front = self.folder / (i + '.png')
        p_front.replace(dest_front)

        p_3q = body_maker.body_capture(i + '_3q', yaw=35.0)
        dest_3q = self.folder / (i + '_3q.png')
        p_3q.replace(dest_3q)

        hash_side = None
        if capture_side:
            p_side = body_maker.body_capture(i + '_side', yaw=90.0)
            dest_side = self.folder / (i + '_side.png')
            p_side.replace(dest_side)
            hash_side = digest(dest_side)

        hash_clothed = None
        if clothed:
            body_maker.body_clothes(False)
            time.sleep(0.25)
            p_cl = body_maker.body_capture(i + '_clothed', yaw=0.0)
            dest_cl = self.folder / (i + '_clothed.png')
            p_cl.replace(dest_cl)
            hash_clothed = digest(dest_cl)
            body_maker.body_clothes(True)
            time.sleep(0.22)

        score = None
        feats = None
        try:
            f_cur, _, mf, _ = analyze_front(image(dest_front))
            if mf['reliable']:
                feats = f_cur.tolist()
                if 'target' in self.data:
                    w_f = np.array(self.data['target_weights'], dtype=np.float32)
                    t_f = np.array(self.data['target'], dtype=np.float32)
                    score = body_fit.body_loss(f_cur, t_f, w_f)
        except ValueError:
            pass

        self.data['candidates'][i] = dict(
            id=i,
            parents=list(parents),
            body=b_exact.tolist(),
            abmx=np.asarray(abmx, dtype=np.float32).tolist(),
            hash=digest(dest_front),
            hash_3q=digest(dest_3q),
            hash_side=hash_side,
            hash_clothed=hash_clothed,
            seed=seed,
            template=self.data['template'],
            label=label,
            error=score,
            features=feats,
            measure=meas,
        )
        if ext_abmx:
            self.data['candidates'][i]['ext_abmx'] = ext_abmx
        return i

    def advance(self, explore=False, locks=('头身比',), abmx=False, clothed=False):
        if self.data.get('renderer') != '0.5.0':
            raise ValueError('项目版本不兼容')
        t0 = time.monotonic()
        prev = self.current
        selected = [] if not prev else prev['selected'].copy()
        locks = tuple(locks)
        if len(set(locks)) >= len(body_fit.BODY_GROUPS):
            raise ValueError('请至少保留一个可调整的身体区域')
        if prev and not selected and not explore:
            raise ValueError('请先选择一张或多张身材候选')

        seed = uuid.uuid4().int >> 96
        rng = np.random.default_rng(seed)
        previous = self.data['cursor']
        depth = 1 if not prev else prev['depth'] + 1
        target_cm = float(self.data['target_height'])
        allowed = body_fit.allowed_indices(locks)

        self.report('正在备份并加载角色卡')
        with body_maker.body_session(self.template(), hide_clothes=True) as (_, _, b0, a0):
            # Capture original template body baseline once at target height
            if 'orig_measure' not in self.data:
                b_orig, m_orig = body_maker.solve_height(target_cm, b0, a0)
                p_orig = body_maker.body_render('orig_' + uid(), b_orig, a0, yaw=0.0, delay=0.25)
                p_orig.replace(self.folder / 'orig_body.png')
                self.data['orig_measure'] = m_orig

            if not prev:
                if self.data['manual']:
                    best_b, best_meas = body_maker.solve_height(target_cm, b0, a0)
                    best_a = a0.copy()
                else:
                    self.report('正在分析目标身材照片')
                    f_goal, w_f, mf, ov_f = analyze_front(image(self.folder / 'target.png'))
                    Image.fromarray(ov_f).save(self.folder / 'target_overlay.png')
                    s_goal, w_s = None, None
                    if self.data.get('has_side') and (self.folder / 'side_target.png').exists():
                        s_goal, w_s, _, ov_s = analyze_side(image(self.folder / 'side_target.png'))
                        Image.fromarray(ov_s).save(self.folder / 'side_overlay.png')
                    self.data.update(
                        target=f_goal.tolist(),
                        target_weights=w_f.tolist(),
                        detection=mf,
                        side_target=s_goal.tolist() if s_goal is not None else None,
                        side_weights=w_s.tolist() if w_s is not None else None,
                    )
                    prof = body_fit.load_body_profile(self.folder / 'template.png')

                    def render_cb(step, b_cur, a_cur, need_side):
                        self.check()
                        self.report(f'正在测量第 {step + 1} 次身材拟合')
                        pf = body_maker.body_render(f'bfit_f_{uid()}', b_cur, a_cur, yaw=0.0, delay=0.22)
                        ps = body_maker.body_capture(f'bfit_s_{uid()}', yaw=90.0) if need_side else None
                        return pf, ps

                    clothed_loose = bool(mf.get('clothed_loose', False))
                    b_pre, a_pre, _, pre_meta = body_presets.select_body_preset(
                        f_goal, mf, target_cm, b0, a0, locks=locks,
                    )
                    best_b, best_a, best_meas, best_err, hist = body_fit.optimize_body(
                        b0, a0, target_cm, f_goal, w_f, prof, render_cb, body_maker.solve_height,
                        locks=locks, s_goal=s_goal, w_s=w_s, use_abmx=abmx, iterations=4,
                        clothed_loose=clothed_loose, b_warm=b_pre, a_warm=(a_pre if abmx else a0),
                    )
                    self.data.update(
                        fit=hist, best_error=best_err, calibrated=prof is not None,
                        clothed_loose=clothed_loose, preset_candidate=pre_meta,
                    )
                leader = None
            else:
                leader = selected[0] if selected and not explore else prev['best']
                src = self.item(leader)
                best_b = np.array(src['body'], dtype=np.float32)
                best_a = np.array(src['abmx'], dtype=np.float32)

            ids = []
            peak = []
            presets = [
                ('收腰丰臀', {19: -0.15, 21: -0.13, 23: 0.17, 25: 0.08}),
                ('纤细匀称', {12: -0.10, 14: -0.10, 19: -0.14, 21: -0.12, 25: -0.12, 27: -0.10, 30: -0.10}),
                ('丰满胸型', {1: 0.18, 2: 0.05, 6: 0.08}),
                ('精瘦胸部', {1: -0.18, 2: 0.05, 6: -0.06}),
                ('纤细腿型', {25: -0.16, 26: -0.14, 27: -0.12, 28: -0.08}),
                ('饱满腿臀', {23: 0.14, 25: 0.13, 26: 0.08, 27: 0.06}),
                ('窄肩柔肩', {12: -0.15, 13: -0.08, 29: -0.12, 10: -0.08}),
            ]

            for k in range(9):
                self.check()
                self.report(f'第 {depth} 轮 · 正在实拍 {k + 1} / 9')
                if k == 0 and leader:
                    self.preview(leader)
                    ids.append(leader)
                    continue

                if k == 0 and not prev:
                    cand_b = best_b.copy()
                    cand_a = best_a.copy()
                    label = '模板起始' if self.data['manual'] else '自动拟合'
                    parents = []
                elif not prev and k - 1 < len(presets):
                    label, dmap = presets[k - 1]
                    cand_b = _apply_delta(
                        best_b, dmap, allowed,
                        has_side=bool(self.data.get('has_side')),
                        clothed_loose=bool(self.data.get('clothed_loose', False)),
                    )
                    cand_a = best_a.copy()
                    parents = []
                else:
                    # Crossover or structured random perturbation
                    if prev and len(selected) >= 2 and k in (4, 5):
                        other = self.item(selected[1 + ((k - 4) % (len(selected) - 1))])
                        ob = np.array(other['body'], dtype=np.float32)
                        oa = np.array(other['abmx'], dtype=np.float32)
                        w = float(rng.uniform(0.30, 0.55))
                        cand_b = (1.0 - w) * best_b + w * ob
                        cand_a = (1.0 - w) * best_a + w * oa
                        label = '多选组合'
                        parents = [leader, other['id']]
                    else:
                        sigma = 0.20 if (explore or k == 8) else (0.07 if k <= 4 else 0.13)
                        cand_b = best_b.copy()
                        for idx in allowed:
                            cand_b[idx] = float(cand_b[idx] + rng.normal(0.0, sigma))
                        cand_b = body_fit.clamp_body_sliders(
                            cand_b,
                            has_side=bool(self.data.get('has_side')),
                            b_anchor=best_b,
                            clothed_loose=bool(self.data.get('clothed_loose', False)),
                        )
                        cand_a = best_a.copy()
                        if abmx:
                            for gi in range(5):
                                lo, hi = (0.85, 1.15) if gi < 2 else (0.90, 1.10)
                                cand_a[gi] = float(np.clip(cand_a[gi] + rng.normal(0.0, sigma * 0.25), lo, hi))
                        label = '大幅探索' if (explore or k == 8) else ('微调' if sigma <= 0.08 else '中幅变化')
                        parents = [leader] if leader else []

                    cand_b = body_fit.inherit_body(cand_b, best_b, locks)

                cid = self._capture_candidate(
                    cand_b, cand_a, parents, seed, label,
                    capture_side=bool(self.data.get('has_side')),
                    clothed=clothed,
                )
                ids.append(cid)
                peak.append(memory() or 0)

        first = ids[0] if not prev else (leader if prev['depth'] == 1 else prev['first'])
        self.data['rounds'].append(dict(
            locks=list(locks),
            abmx=bool(abmx),
            clothed=bool(clothed),
            seed=seed,
            ids=ids,
            selected=[],
            best=ids[0],
            first=first,
            depth=depth,
            previous=previous,
            seconds=round(time.monotonic() - t0, 2),
            peakMiB=max(peak or [0]),
            explore=bool(explore),
        ))
        self.data['cursor'] = len(self.data['rounds']) - 1
        self.save()

    def export(self, cid):
        if self.data.get('renderer') != '0.5.0':
            raise ValueError('旧版项目请重新生成后导出')
        c = self.item(cid)
        b_target = np.array(c['body'], dtype=np.float32)
        a_target = np.array(c['abmx'], dtype=np.float32)
        ext_target = c.get('ext_abmx') or {}
        target_cm = float(self.data['target_height'])
        name = 'body_' + uid()

        self.report('正在另存人物卡并核验头部保留')
        with body_maker.body_session(self.template(), hide_clothes=True) as (face0, extra0, _, _):
            # Save an unmodified control copy of the template through HS2 so ComplementWithVersion matches byte-for-byte
            ctrl_name = 'bctrl_' + uid()
            ctrl_cov = maker.capture(ctrl_name + '_cov')
            request('save', ctrl_name, ctrl_cov.stem)
            _, ctrl_blocks = read(WORK / (ctrl_name + '.png'))
            ctrl_face_raw, _, ctrl_hair_raw = custom_parts(ctrl_blocks)
            body_maker.body_clothes(True)
            time.sleep(0.25)

            if ext_target:
                body_maker.apply_body_ext_abmx(ext_target)
            else:
                body_maker.reset_body_ext_abmx()
            b_exact, meas_save = body_maker.solve_height(target_cm, b_target, a_target)
            bare_shot = body_maker.body_render(name + '_bare', b_exact, a_target, yaw=0.0, delay=0.30)

            # Restore original clothes before capturing cover & saving card
            body_maker.body_clothes(False)
            time.sleep(0.35)
            cover = maker.capture(name + '_cover')
            request('save', name, cover.stem)
            card = WORK / (name + '.png')

            n_end, blocks = read(card)
            card_face_raw, _, card_hair_raw = custom_parts(blocks)
            if card.read_bytes()[:n_end] != cover.read_bytes():
                raise ValueError('卡片内嵌封面未更新')
            if card_face_raw != ctrl_face_raw:
                raise ValueError('卡片面部二进制区块发生变化')
            if card_hair_raw != ctrl_hair_raw:
                raise ValueError('卡片发型二进制区块发生变化')
            if not np.allclose(body(blocks)['shapeValueBody'], b_exact, atol=1e-6, rtol=0):
                raise ValueError('卡片二进制身材参数不符')
            if not np.allclose(face(blocks)['shapeValueFace'], face0, atol=1e-6, rtol=0):
                raise ValueError('卡片面部参数发生变化')

            # Reload template, then reload saved card & verify full restoration
            self.report('正在重新加载人物卡核对身材与头部')
            body_maker.reset_body_ext_abmx()
            maker.load(self.template())
            face_rel = maker.load(name)
            extra_rel = maker.extras()
            body_rel = body_maker.body_read()
            abmx_rel = body_maker.body_abmx()

            if not np.allclose(face_rel, face0, atol=1e-6, rtol=0):
                raise ValueError('重载后头部滑块发生变化')
            if not np.allclose(extra_rel, extra0, atol=1e-6, rtol=0):
                raise ValueError('重载后眉毛或面部 ABMX 发生变化')
            if not np.allclose(body_rel, b_exact, atol=1e-6, rtol=0):
                raise ValueError('重载后身材滑块变化')
            if not np.allclose(abmx_rel, a_target, atol=1e-5, rtol=0):
                raise ValueError('重载后身材 ABMX 变化')
            if ext_target:
                ext_rel = body_maker.read_body_ext_abmx()
                if not ext_rel:
                    raise ValueError('重载后扩展骨骼 ABMX 未保留')

            body_maker.body_clothes(True)
            time.sleep(0.35)
            meas_rel = body_maker.body_measure()
            if abs(meas_rel['height_cm'] - target_cm) > 0.25:
                raise ValueError(f"重载后身高偏差过大: {meas_rel['height_cm']:.2f} vs {target_cm:.2f}")
            reload_shot = body_maker.body_capture(name + '_reload', yaw=0.0)
            a_img = np.asarray(Image.open(bare_shot).convert('RGB'), dtype=np.float32)
            b_img = np.asarray(Image.open(reload_shot).convert('RGB'), dtype=np.float32)
            err = float(np.abs(a_img - b_img).mean())
            if err > 1.0:
                raise ValueError(f'重载预览像素偏差过大: {err:.3f}')

        self.check()
        dest = self.folder / 'exports'
        dest.mkdir(exist_ok=True)
        shutil.copyfile(card, dest / card.name)
        shutil.copyfile(reload_shot, dest / reload_shot.name)
        first = self.current['first'] if self.current['depth'] > 1 else cid
        self.data['exports'].append(dict(
            id=cid,
            file=card.name,
            mae=err,
            hash=digest(dest / card.name),
            reload_hash=digest(dest / reload_shot.name),
            first=first,
            round=self.data['cursor'],
            measure=meas_rel,
            head_preserved=True,
        ))
        self.save()
        return dest / card.name
