"""Persistent candidate graph. All game calls run serially on a worker."""
from pathlib import Path
import hashlib,json,uuid,time,shutil,subprocess
import numpy as np
from PIL import Image
from tools.cards import read,face,msgpack
from . import maker,fit,regions
from .vision import image,analyze
from .maker import WORK
PROJECTS=WORK/'projects'

def uid():return uuid.uuid4().hex[:16]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def vals(c):return np.array(c['values'],dtype=np.float32)
def memory():
    try:return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],creationflags=subprocess.CREATE_NO_WINDOW,timeout=2).splitlines()[0])
    except Exception:return None

def validate(path):
    _,b=read(path)
    if len(face(b)['shapeValueFace'])!=59 or msgpack.unpackb(b['Parameter'],strict_map_key=False)['sex']!=1:
        raise ValueError('需要 HS2 女性人物卡')

class Project:
    def __init__(self,folder):
        self.folder=Path(folder).resolve()
        self.file=self.folder/'project.json'
        self.data=json.loads(self.file.read_text(encoding='utf8'))
        import re
        if self.data.get('version')!=1:raise ValueError('项目格式不支持')
        if not all(re.fullmatch('[0-9a-f]{16}',i) for i in self.data['candidates']):raise ValueError('候选编号错误')
        for e in self.data['exports']:
            if not re.fullmatch(r'face_[0-9a-f]{16}\.png',e['file']):raise ValueError('导出记录错误')
        self.report=lambda s:None
        self.cancel=lambda:False
    @classmethod
    def create(cls,photo,template,manual=False):
        template=Path(template)
        validate(template)
        rgb=image(photo)
        folder=PROJECTS/(time.strftime('%Y%m%d-%H%M%S')+'-'+uid()[:5])
        folder.mkdir(parents=True)
        Image.fromarray(rgb).save(folder/'target.png')
        shutil.copyfile(template,folder/'template.png')
        data=dict(version=1,renderer='0.6.0',template=digest(folder/'template.png'),
            head_id=int(face(read(folder/'template.png')[1])['headId']),
            manual=manual,rounds=[],cursor=-1,candidates={},exports=[])
        (folder/'project.json').write_text(json.dumps(data),encoding='utf8')
        return cls(folder)
    def save(self):
        tmp=self.file.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
        tmp.replace(self.file)
    @property
    def current(self):
        return self.data['rounds'][self.data['cursor']] if self.data['cursor']>=0 else None
    def item(self,i):return self.data['candidates'][i]
    def preview(self,i):
        c=self.item(i)
        path=self.folder/(i+'.png')
        if digest(path)!=c['hash']:raise ValueError('候选预览与记录不匹配')
        return path
    def select(self,ids):
        if any(i not in self.current['ids'] for i in ids):raise ValueError('候选不在本轮')
        self.current['selected']=list(ids)
        self.save()
    def back(self):
        if self.data['cursor']>0:
            self.data['cursor']=self.current['previous']
            self.save()
    def check(self):
        if self.cancel():raise InterruptedError('已取消，保留上一轮')
    def template(self):
        p=self.folder/'template.png'
        if digest(p)!=self.data['template']:raise ValueError('模板校验失败')
        name='tpl_'+self.data['template'][:20]
        dst=WORK/(name+'.png')
        if not dst.exists():shutil.copyfile(p,dst)
        if digest(dst)!=self.data['template']:raise ValueError('工作副本已变化')
        return name
    def capture(self,x,parents,seed,label,z,abmx30=None,appear=None,overlay=None,eye_under=None,brow_under=None,headscale=None,hair_abmx=None,eye_over=None,render_delay=None):
        self.check()
        i=uid()
        z_arr=np.asarray(z,dtype=np.float32)
        if abmx30 is not None:
            from .face_v2 import apply_face_abmx
            if appear is not None:
                from .appearance import set_appear
                ap_eff=dict(appear)
                ap_eff['eyebrowLayout']=[float(v) for v in z_arr[:4]]
                ap_eff['eyebrowTilt']=float(z_arr[4])
                set_appear(ap_eff)
                appear=ap_eff
            else:
                maker.extras(np.r_[z_arr[:5],np.ones(6,dtype=np.float32)])
            apply_face_abmx(abmx30)
        else:
            maker.extras(z_arr)
            if appear is not None:
                from .appearance import set_appear
                set_appear(appear)
        if headscale is not None:
            maker.request('headscale',f'{headscale[0]:.4f},{headscale[1]:.4f},{headscale[2]:.4f}')
        if hair_abmx is not None:
            from .hair_head import apply_hair_abmx, reset_hair_abmx
            if hair_abmx:
                apply_hair_abmx(hair_abmx,request_fn=maker.request)
            else:
                reset_hair_abmx(request_fn=maker.request)
        if overlay is not None or eye_under is not None or brow_under is not None or eye_over is not None:
            from .face_overlay import set_overlay
            maker.request('faceoverlay','clearall')
            if eye_under is not None:
                set_overlay(self.folder/eye_under['file'],mode='eyeunder')
            if eye_over is not None:
                set_overlay(self.folder/eye_over['file'],mode='eyeover')
            if brow_under is not None:
                set_overlay(self.folder/brow_under['file'],mode='eyebrow')
            if overlay is not None:
                set_overlay(self.folder/overlay['file'],mode=overlay['mode'])
        path=maker.render(i,x,.55 if render_delay is None else float(render_delay))
        dest=self.folder/path.name
        path.rename(dest)
        score=None
        features=None
        id_sim=None
        arc_sim=None
        sface_sim=None
        try:
            dest_rgb=image(dest)
            _,f,m=analyze(dest_rgb)
            if m['reliable']:features=f.tolist()
            if m['reliable'] and 'target' in self.data:score=fit.loss(f,self.data['target'])
            if (self.folder/'target.png').exists():
                from . import identity
                if identity.available():
                    if not hasattr(self,'_emb_t'):
                        self._emb_t=identity.dual_embedding(image(self.folder/'target.png'))
                    if self._emb_t is not None:
                        ds=identity.dual_similarity(identity.dual_embedding(dest_rgb),self._emb_t)
                        if ds is not None:
                            id_sim=ds['ensemble']
                            arc_sim=ds['arcface']
                            sface_sim=ds['sface']
        except ValueError:pass
        rec=dict(id=i,parents=parents,values=x.tolist(),extras=z_arr.tolist(),hash=digest(dest),seed=seed,
            template=self.data['template'],label=label,error=score,features=features)
        if id_sim is not None:
            rec['idSim']=round(float(id_sim),4)
            rec['arcSim']=round(float(arc_sim),4)
            rec['sfaceSim']=round(float(sface_sim),4)
        if abmx30 is not None:rec['abmx30']={k:np.asarray(v,dtype=np.float32).tolist() for k,v in abmx30.items()}
        if appear is not None:rec['appear']=appear
        if overlay is not None:rec['overlay']=overlay
        if eye_under is not None:rec['eye_under']=eye_under
        if eye_over is not None:rec['eye_over']=eye_over
        if brow_under is not None:rec['brow_under']=brow_under
        if headscale is not None:rec['headscale']=list(headscale)
        if hair_abmx:rec['hair_abmx']=hair_abmx
        self.data['candidates'][i]=rec
        if parents and 'iris' in self.item(parents[0]):self.item(i)['iris']=self.item(parents[0])['iris']
        return i
    def advance(self,explore=False,locks=(),abmx=False,auto_single=False):
        if self.data.get('renderer') not in ('0.4.0','0.5.0','0.6.0'):raise ValueError('此测试项目来自旧渲染版本，请以同一照片重新生成')
        t=time.monotonic()
        prev=self.current
        selected=[] if not prev else prev['selected'].copy()
        if len(set(locks))==len(regions.GROUPS):raise ValueError('请保留至少一个可以调整的区域')
        if prev and not selected and not explore:raise ValueError('请先选一张或多张')
        seed=uuid.uuid4().int>>96
        rng=np.random.default_rng(seed)
        initial=None
        previous=self.data['cursor']
        depth=1 if not prev else prev['depth']+1
        self.report('正在备份并加载模板')
        active=selected[0] if selected and not explore else prev['best'] if prev else None
        is_v2_head=(self.data.get('head_id') in (1,2))
        with maker.session(self.iris_template(self.iris(active))) as base:
            zbase=maker.extras()
            fitted=None
            abmx30_base=None
            appear_base=None
            loaded_template=self.iris_template(self.iris(active))
            if not prev:
                if self.data['manual']:
                    best=base.copy()
                elif is_v2_head:
                    from . import face_v2,appearance
                    hid=int(self.data.get('head_id'))
                    self.report(f'正在用写实头模 Head{hid} 执行 40 维 + 205 骨骼闭环拟合')
                    target_rgb=image(self.folder/'target.png')
                    prof2=face_v2.load_head_profile(hid,self.folder/'template.png')
                    hair_keys={'hairBackId','hairFrontId','hairSideId','hairColor'}
                    orig_ap=appearance.read_appear()
                    orig_hair={hk:orig_ap[hk] for hk in hair_keys}
                    appearance.set_appear({'hairFrontId':0,'hairSideId':0})
                    time.sleep(.55)
                    def s1_render(step,s,ab):
                        self.check()
                        self.report('正在测量第 %d 次骨相拟合'%(step+1))
                        face_v2.apply_face_abmx(ab)
                        return maker.render('measure2_'+uid(),s,.30)
                    best,abmx30_base,s1_info=face_v2.fit_bone_structure(target_rgb,base,prof2,s1_render,bone_strength=0.85,iterations=5)
                    Image.fromarray(s1_info['crop']).save(self.folder/'aligned.png')
                    np.save(self.folder/'prediction.npy',np.array(s1_info['target_fde'],dtype=np.float32))
                    _,target13,meta13=analyze(target_rgb)
                    self.data.update(target=target13.tolist(),detection=meta13,fit=s1_info['history'],calibrated=prof2 is not None,dense_target=s1_info['target_dense'],s0_init=s1_info['s0'])
                    initial=fit.native(np.array(s1_info['target_fde'],dtype=np.float32),base)
                    self.report('正在闭环校准肤色、唇色、眉位与虹膜')
                    face_v2.apply_face_abmx(abmx30_base)
                    appear_base,_=appearance.calibrate_appearance(target_rgb,lambda:maker.render('col_'+uid(),best,.25))
                    z_brow,_=face_v2.fit_eyebrow_layout(
                        target_rgb,
                        lambda zz:(appearance.set_appear({'eyebrowLayout':[float(v) for v in zz[:4]],'eyebrowTilt':float(zz[4])}),face_v2.apply_face_abmx(abmx30_base),maker.render('brow_'+uid(),best,.20))[2],
                        zbase,
                        steps=2,
                    )
                    zbase[:5]=z_brow[:5]
                    appear_base['eyebrowLayout']=[float(v) for v in zbase[:4]]
                    appear_base['eyebrowTilt']=float(zbase[4])
                    appear_base=appearance.set_appear({k:v for k,v in appear_base.items() if k not in hair_keys})
                    face_v2.apply_face_abmx(abmx30_base)
                    self.report('正在优选写实眉/睫/瞳孔/唇妆')
                    appear_base,_=appearance.optimize_appearance_assets(
                        target_rgb,appear_base,
                        lambda idx,upd:(self.check(),appearance.set_appear(upd),maker.render('ap_'+uid(),best,.18))[2],
                        fast=True,
                    )
                    self.report('正在执行 ArcFace/SFace 3D 身份深度闭环优化')
                    best,abmx30_base,z_opt,id_info=face_v2.optimize_identity_deep(
                        target_rgb,
                        best,
                        abmx30_base,
                        np.array(s1_info['s0'],dtype=np.float32),
                        lambda idx,s,ab:(self.check(),face_v2.apply_face_abmx(ab),maker.render('id2_'+uid(),s,.18))[2],
                        max_evals=36,
                    )
                    if z_opt is not None:zbase[:5]=z_opt[:5]
                    appear_base['eyebrowLayout']=[float(v) for v in zbase[:4]]
                    appear_base['eyebrowTilt']=float(zbase[4])
                    if id_info:self.data['id_opt']=id_info
                    appear_base=appearance.set_appear({**appear_base,**orig_hair})
                    time.sleep(.55)
                    face_v2.apply_face_abmx(abmx30_base)
                else:
                    initial,v,target,meta,crop=fit.target(self.folder/'target.png',base)
                    Image.fromarray(crop).save(self.folder/'aligned.png')
                    np.save(self.folder/'prediction.npy',v)
                    self.data.update(target=target.tolist(),detection=meta)
                    J=fit.profile(WORK/'base.png' if self.data.get('profile_source')==digest(WORK/'base.png') else self.folder/'template.png')
                    def test(k,x):
                        self.check()
                        self.report('正在测量第 %d 次拟合'%(k+1))
                        return maker.render('measure_'+uid(),x)
                    best,h=fit.optimize(initial,target,J,test)
                    self.data.update(fit=h,calibrated=J is not None)
                leader=None
            else:
                leader=selected[0] if selected and not explore else prev['best']
                best=vals(self.item(leader))
                abmx30_base=self.item(leader).get('abmx30')
                appear_base=self.item(leader).get('appear')
            def extra(i):
                return np.array(self.item(i).get('extras',zbase),dtype=np.float32) if i else zbase.copy()
            anchor=np.r_[best,extra(leader)]
            guard=[]
            if leader and locks:
                guard=sorted({q for name in locks for q in regions.MEASURES[name]})
                _,reference,quality=analyze(image(self.preview(leader)))
                if not quality['reliable']:raise ValueError('无法可靠核验锁定区域')
            ids=[]
            peak=[]
            n_cand=4 if (auto_single and not prev and not self.data['manual']) else 9
            for k in range(n_cand):
                self.check()
                self.report('第 %d 轮 · 正在渲染 %d / %d'%(depth,k+1,n_cand))
                if k==0 and leader:
                    self.preview(leader)
                    ids.append(leader)
                    continue
                x=best.copy()
                if k==0 and not prev and not self.data['manual'] and self.data.get('fit'):
                    from .eyes import eye_shape,seed_eye,eye_error
                    try:
                        target_eye=eye_shape(image(self.folder/'target.png'))
                        original_eye=eye_shape(image(maker.render('eye_'+uid(),x)))
                        proposed=seed_eye(x,target_eye,original_eye)
                        trial=maker.render('eye_'+uid(),proposed)
                        new_eye=eye_shape(image(trial))
                        old_err,new_err=eye_error(original_eye,target_eye),eye_error(new_eye,target_eye)
                        self.data['eye_fit']=[old_err,new_err]
                        if new_err<old_err:
                            x=proposed
                            best=x.copy()
                    except ValueError:pass
                if not prev and k==0 and not self.data['manual'] and not is_v2_head:
                    try:fitted=self.photo_details(best,zbase)
                    except ValueError as e:self.data['detailWarning']=str(e)
                    if fitted is not None:
                        best=x=fitted[:59].astype(np.float32)
                z=extra(leader)
                parents=[leader] if leader else []
                label='保留' if prev else ('模板' if self.data['manual'] else '自动拟合')
                ab30=({bn:np.array(bv,dtype=np.float32) for bn,bv in abmx30_base.items()} if abmx30_base else None)
                ap_cur=appear_base
                ov_cur=(self.item(leader).get('overlay') if leader else None)
                if k==1 and initial is not None and not np.array_equal(initial,best):
                    x=initial.copy()
                    label='FDE 基础'
                elif k:
                    if fitted is not None:z=fitted[59:70].astype(np.float32)
                    sigma=[0,.035,.045,.055,.085,.10,.06,.075,.15][k]
                    if not prev:sigma*=1.35
                    if explore:sigma*=2
                    else:sigma*=max(.55,.91**(depth-1))
                    label='探索' if explore or k==8 else ('微调' if sigma<.06 else '变化')
                    if k in (6,7) and len(selected)>1 and not explore:
                        parents=selected
                        pool=np.stack([vals(self.item(i)) for i in selected])
                        if k==6:
                            x=pool.mean(0)
                            z=np.mean([extra(i) for i in selected],axis=0)
                            if ab30 is not None and all(self.item(si).get('abmx30') for si in selected):
                                ab30={bn:np.mean([np.array(self.item(si)['abmx30'][bn],dtype=np.float32) for si in selected],axis=0) for bn in ab30}
                        else:
                            full=np.r_[x,z]
                            for group in regions.GROUPS.values():
                                key=rng.choice(selected)
                                full[group]=np.r_[vals(self.item(key)),extra(key)][group]
                            x,z=full[:59],full[59:]
                        label='组合'
                        sigma*=.35
                    delta=rng.normal(0,sigma,54)
                    delta[rng.random(54)<.38]=0
                    x[:54]=np.clip(x[:54]+delta,-.35,1.35)
                    z=regions.jitter(z,rng,sigma,abmx)
                    if not abmx:z[5:]=extra(leader)[5:]
                    full=regions.inherit(np.r_[x,z],anchor,locks)
                    x,z=full[:59],full[59:]
                if fitted is not None:
                    state=fitted[70:] if label!='FDE 基础' else self.iris(None)
                    if k==0:z=fitted[59:70].astype(np.float32)
                    name=self.iris_template(state)
                    if name!=loaded_template:
                        maker.load(name)
                        loaded_template=name
                for attempt in range(4):
                    key=self.capture(x,parents,seed,label,z,abmx30=ab30,appear=ap_cur,overlay=ov_cur)
                    if not guard:break
                    f=self.item(key)['features']
                    if f is not None:
                        drift=float(np.max(np.abs((f-reference)/fit.SCALE)[guard]))
                        self.item(key)['lockDrift']=drift
                        if drift<=.35:break
                    if attempt==3:raise ValueError('锁定区域波动过大，本轮未替换原最佳')
                    x=(best+x)*.5
                    z=(extra(leader)+z)*.5
                if fitted is not None:self.item(key)['iris']=state.tolist()
                ids.append(key)
                peak.append(memory() or 0)
            self.check()
        if not leader:leader=min(ids,key=lambda i:self.item(i)['error'] if self.item(i)['error'] is not None else float('inf'))
        first=prev['first'] if prev else leader
        if prev and prev['depth']==1 and selected and not explore:first=selected[0]
        self.data['rounds'].append(dict(locks=list(locks),abmx=abmx,seed=seed,ids=ids,selected=[],best=leader,first=first,depth=depth,previous=previous,
            seconds=round(time.monotonic()-t,2),peakMiB=max(peak or [0]),explore=explore))
        self.data['cursor']=len(self.data['rounds'])-1
        self.save()
    def export(self,i):
        if self.data.get('renderer') not in ('0.4.0','0.5.0','0.6.0'):raise ValueError('旧版预览请重新生成后导出')
        source=self.preview(i)
        c_item=self.item(i)
        x=vals(c_item)
        name='face_'+uid()
        self.report('正在另存人物卡')
        template=self.iris_template(self.iris(i))
        with maker.session(template):
            z=c_item.get('extras')
            z_arr=np.asarray(z,dtype=np.float32) if z is not None else None
            ab30=c_item.get('abmx30')
            ap=c_item.get('appear')
            if ab30 is not None:
                from .face_v2 import apply_face_abmx,read_face_abmx
                if ap is not None:
                    from .appearance import set_appear,read_appear
                    ap_eff=dict(ap)
                    if z_arr is not None:
                        ap_eff['eyebrowLayout']=[float(v) for v in z_arr[:4]]
                        ap_eff['eyebrowTilt']=float(z_arr[4])
                    set_appear(ap_eff)
                elif z_arr is not None:
                    maker.extras(np.r_[z_arr[:5],np.ones(6,dtype=np.float32)])
                apply_face_abmx({k:np.array(v,dtype=np.float32) for k,v in ab30.items()})
            else:
                if z_arr is not None:maker.extras(z_arr)
                if ap is not None:
                    from .appearance import set_appear,read_appear
                    set_appear(ap)
            ov=c_item.get('overlay')
            eu=c_item.get('eye_under')
            eo=c_item.get('eye_over')
            bu=c_item.get('brow_under')
            hs=c_item.get('headscale')
            h_ab=c_item.get('hair_abmx')
            from .face_overlay import set_overlay
            if ov is not None or eu is not None or eo is not None or bu is not None:
                maker.request('faceoverlay','clearall')
                if eu is not None:
                    set_overlay(self.folder/eu['file'],mode='eyeunder')
                if eo is not None:
                    set_overlay(self.folder/eo['file'],mode='eyeover')
                if bu is not None:
                    set_overlay(self.folder/bu['file'],mode='eyebrow')
                if ov is not None:
                    set_overlay(self.folder/ov['file'],mode=ov['mode'])
            elif hs is not None:
                maker.request('faceoverlay','clearall')
            else:
                set_overlay(None,'under');set_overlay(None,'over')
            if hs is not None:
                maker.request('headscale',f'{hs[0]:.4f},{hs[1]:.4f},{hs[2]:.4f}')
            if h_ab is not None:
                from .hair_head import apply_hair_abmx, read_hair_abmx, reset_hair_abmx
                apply_hair_abmx(h_ab,request_fn=maker.request)
            self.check()
            shot=maker.render(name+'_preview',x,.6)
            maker.request('save',name,shot.stem)
            card=WORK/(name+'.png')
            n,b=read(card)
            if card.read_bytes()[:n]!=shot.read_bytes() or not np.allclose(face(b)['shapeValueFace'],x,atol=1e-6,rtol=0):
                raise ValueError('卡片封面或参数与预览不符')
            if ap is None:
                from .periocular import iris_state
                if not np.allclose(iris_state(card),self.iris(i),atol=1e-5):raise ValueError('虹膜参数与预览不匹配')
            self.report('正在重新加载并检查正脸')
            if h_ab is not None:
                reset_hair_abmx(list(h_ab.keys()),request_fn=maker.request)
            if ov is not None or eu is not None or eo is not None or bu is not None or hs is not None:
                maker.request('faceoverlay','clearall')
                maker.request('headscale','reset')
            else:
                set_overlay(None,'under');set_overlay(None,'over')
            maker.load(template)
            loaded=maker.load(name)
            if hs is not None:
                hs_rel=[float(v) for v in maker.request('headscale').split(',')]
                if not np.allclose(hs_rel,hs,atol=1e-3,rtol=0):raise ValueError('重载后头型比例变化')
            if h_ab is not None:
                hab_rel=read_hair_abmx(list(h_ab.keys()),request_fn=maker.request)
                for hb_k,hb_v in h_ab.items():
                    rv=hab_rel.get(hb_k,{})
                    if not (
                        np.allclose(rv.get('pos',[0,0,0]),hb_v.get('pos',[0,0,0]),atol=1e-3,rtol=0)
                        and np.allclose(rv.get('scl',[1,1,1]),hb_v.get('scl',[1,1,1]),atol=1e-3,rtol=0)
                        and np.allclose(rv.get('rot',[0,0,0]),hb_v.get('rot',[0,0,0]),atol=5e-2,rtol=0)
                    ):
                        raise ValueError('重载后发际线骨骼 ABMX 变化: '+hb_k)
            if not np.allclose(loaded,x,atol=1e-6,rtol=0):raise ValueError('重载后参数变化')
            if ab30 is not None:
                if z_arr is not None and not np.allclose(maker.extras()[:5],z_arr[:5],rtol=0,atol=1e-5):raise ValueError('重载后眉毛位置发生变化')
                ab_rel=read_face_abmx()
                for bn,bv in ab30.items():
                    if not np.allclose(ab_rel[bn],bv,atol=1e-5,rtol=0):raise ValueError('重载后 30 骨骼 ABMX 变化: '+bn)
            else:
                if z_arr is not None and not np.allclose(maker.extras(),z_arr,rtol=0,atol=1e-5):raise ValueError('重载后眉毛或 ABMX 发生变化')
            if ap is not None:
                ap_rel=read_appear()
                if int(ap_rel['moleId'])!=int(ap['moleId']) or int(ap_rel['pupilId'])!=int(ap['pupilId']):raise ValueError('重载后妆容设置变化')
            check=maker.capture(name+'_reload')
            region=lambda p:image(p)[115:415,115:397].astype(float)
            err=float(np.abs(region(source)-region(check)).mean())
            if h_ab is not None:
                reset_hair_abmx(list(h_ab.keys()),request_fn=maker.request)
            if ov is not None or eu is not None or eo is not None or bu is not None or hs is not None:
                maker.request('faceoverlay','clearall')
                maker.request('headscale','reset')
            else:
                set_overlay(None,'under');set_overlay(None,'over')
            if err>3:raise ValueError('重载预览差异过大 %.2f，请检查外观插件'%err)
        self.check()
        dest=self.folder/'exports'
        dest.mkdir(exist_ok=True)
        shutil.copyfile(card,dest/card.name)
        shutil.copyfile(check,dest/check.name)
        first=self.current['first'] if self.current['depth']>1 else i
        self.data['exports'].append(dict(id=i,file=card.name,mae=err,hash=digest(card),
            first=first,round=self.data['cursor'],reload_hash=digest(dest/check.name)))
        self.save()
        return dest/card.name
    def reference(self,source):
        """Render an optional, locally supplied FDE result in the same camera."""
        validate(source)
        name='ref_'+uid()
        shutil.copyfile(source,WORK/(name+'.png'))
        self.report('正在重拍 FDE 对照卡')
        with maker.session(name):
            self.check()
            shot=maker.capture(name+'_shot')
        shutil.copyfile(shot,self.folder/'reference.png')
        self.data['reference']=digest(Path(source))
        self.save()
        return 'reference'
    def focus(self,part):
        from .eyes import proposals,eye_shape,eye_error
        if self.data.get('renderer') not in ('0.4.0','0.5.0','0.6.0'):raise ValueError('请先以当前版本重新生成')
        r=self.current
        if not r or len(r['selected'])!=1:raise ValueError('请选一张作为局部调整起点')
        if part in ('眉眼联调','眼睑','虹膜','眉毛'):return self.detail(part)
        parent=r['selected'][0]
        src=self.item(parent)
        x=vals(src)
        seed=uuid.uuid4().int>>96
        rng=np.random.default_rng(seed)
        start=time.monotonic()
        ids=[parent]
        peak=0
        self.report('正在准备'+part+'局部调整')
        if part=='眼睛':
            ref=eye_shape(image(self.preview(parent)))
            goal=eye_shape(image(self.folder/'target.png')) if not self.data['manual'] else ref
            repeat=src.get('eyeError') is not None
            choices=list(proposals(x,goal,ref,repeat))
        else:
            groups={'鼻子':[(35,39),(32,34),(36,37),(44,46)],'嘴唇':[(48,),(49,),(51,52),(53,47)]}
            choices=[]
            for group in groups[part]:
                for sign in [-1,1]:
                    y=x.copy()
                    y[list(group)]=np.clip(y[list(group)]+sign*rng.uniform(.07,.15),-.35,1.4)
                    choices.append((part+'微调',y))
        ab30=({k:np.array(v,dtype=np.float32) for k,v in src['abmx30'].items()} if src.get('abmx30') else None)
        ap_cur=src.get('appear')
        ov_cur=src.get('overlay')
        with maker.session(self.iris_template(self.iris(parent))):
            z=np.array(src.get('extras',maker.extras()),dtype=np.float32)
            for k,(label,y) in enumerate(choices):
                self.report('只调'+part+' · %d / 8'%(k+1))
                key=self.capture(y,[parent],seed,label,z,abmx30=ab30,appear=ap_cur,overlay=ov_cur)
                if part=='眼睛':
                    try:self.item(key)['eyeError']=eye_error(eye_shape(image(self.preview(key))),goal)
                    except ValueError:pass
                ids.append(key)
                peak=max(peak,memory() or 0)
            if ov_cur is not None:
                from .face_overlay import set_overlay
                set_overlay(None,'under');set_overlay(None,'over')
            self.check()
        self.data['rounds'].append(dict(ids=ids,selected=[],best=parent,first=parent if r['depth']==1 else r['first'],
            previous=self.data['cursor'],depth=r['depth']+1,seed=seed,locks=[k for k in regions.GROUPS if k!=part],
            abmx=False,focus=part,seconds=round(time.monotonic()-start,2),peakMiB=peak,explore=False))
        self.data['cursor']=len(self.data['rounds'])-1
        self.save()
    def iris(self,key):
        from .periocular import iris_state
        if key and 'iris' in self.item(key):return np.array(self.item(key)['iris'])
        return iris_state(self.folder/'template.png')
    def iris_template(self,state):
        from .periocular import variant
        base=self.template()
        return variant(self.folder/'template.png',WORK,state) or base
    def detail(self,part):
        from .periocular import features,variants,metrics,loss
        r=self.current
        parent=r['selected'][0]
        src=self.item(parent)
        original=features(image(self.preview(parent)))
        t=features(image(self.folder/'target.png')) if not self.data['manual'] else original
        seed=uuid.uuid4().int>>96
        ids=[parent]
        start=time.monotonic()
        peak=0
        ab30=({k:np.array(v,dtype=np.float32) for k,v in src['abmx30'].items()} if src.get('abmx30') else None)
        ap_cur=src.get('appear')
        ov_cur=src.get('overlay')
        current=self.iris_template(self.iris(parent))
        with maker.session(current):
            anchor=np.r_[vals(src),src.get('extras',maker.extras()),self.iris(parent)]
            for k,(label,y) in enumerate(variants(anchor,original,t,part)):
                self.check()
                self.report('%s · 游戏验证 %d / 8'%(part,k+1))
                name=self.iris_template(y[70:])
                if name!=current:
                    maker.load(name)
                    current=name
                ap_step=ap_cur
                if ap_cur is not None and part=='虹膜':
                    ap_step={ak:av for ak,av in ap_cur.items() if ak not in ('pupilY','pupilW','pupilH')}
                key=self.capture(y[:59].astype(np.float32),[parent],seed,label,y[59:70].astype(np.float32),abmx30=ab30,appear=ap_step,overlay=ov_cur)
                ids.append(key)
                self.item(key)['iris']=y[70:].tolist()
                try:
                    f=features(image(self.preview(key)))
                    self.item(key).update(measure=f.tolist(),detailError=metrics(f,t),detailScore=loss(f,t,part))
                except ValueError:pass
                peak=max(peak,memory() or 0)
            if ov_cur is not None:
                from .face_overlay import set_overlay
                set_overlay(None,'under');set_overlay(None,'over')
            self.check()
        winner=min(ids,key=lambda i:loss(original,t,part) if i==parent else self.item(i).get('detailScore',1e9))
        self.data['rounds'].append(dict(ids=ids,selected=[winner],best=winner,first=parent if r['depth']==1 else r['first'],
            previous=self.data['cursor'],depth=r['depth']+1,seed=seed,locks=[k for k in regions.GROUPS if k not in
            (['眼睛','眉毛'] if part=='眉眼联调' else ['眉毛'] if part=='眉毛' else ['眼睛'])],
            targetDetail=t.tolist(),before=metrics(original,t),abmx=False,focus=part,seconds=round(time.monotonic()-start,2),peakMiB=peak,explore=False))
        self.data['cursor']=len(self.data['rounds'])-1
        self.save()
    def photo_details(self,x,z):
        from .periocular import features,variants,metrics
        goal=features(image(self.folder/'target.png'))
        initial=self.iris(None)
        base=self.template()
        active=base
        current=np.r_[x,z,initial]
        ref=features(image(maker.render('before_'+uid(),x)))
        self.data['detailTrace']=[]
        try:
            for part in ['眉眼联调','眉毛']:
                self.check()
                self.report('正脸测量 · '+part)
                _,v=next(variants(current,ref,goal,part))
                try:name=self.iris_template(v[70:])
                except ValueError:
                    v[70:]=current[70:]
                    name=active
                if name!=active:
                    maker.load(name)
                    active=name
                maker.extras(v[59:70])
                observed=features(image(maker.render('after_'+uid(),v[:59],.5)))
                a,b=metrics(ref,goal),metrics(observed,goal)
                accept=sum(b)<sum(a) and b[0]<=a[0]+.15 and b[1]<=a[1]+.18
                self.data['detailTrace'].append(dict(part=part,before=a,after=b,accepted=accept))
                if accept:current,ref=v,observed
                elif name!=self.iris_template(current[70:]):
                    active=self.iris_template(current[70:])
                    maker.load(active)
            return current
        finally:
            if active!=base:maker.load(base)
            maker.extras(z)
    def advance_makeup(self):
        """Stage 1.5: Lock all bones & explore 8 realistic makeup/iris/brow/lash combinations."""
        from . import appearance,face_v2,face_overlay
        if self.data.get('renderer') not in ('0.4.0','0.5.0','0.6.0'):raise ValueError('请先以当前版本重新生成')
        r=self.current
        if not r or len(r['selected'])!=1:raise ValueError('请单选一张作为妆容优选起点')
        parent=r['selected'][0]
        src=self.item(parent)
        x=vals(src)
        z=np.array(src.get('extras',np.zeros(11,np.float32)),dtype=np.float32)
        ab30=({k:np.array(v,dtype=np.float32) for k,v in src['abmx30'].items()} if src.get('abmx30') else None)
        ov=src.get('overlay')
        seed=uuid.uuid4().int>>96
        rng=np.random.default_rng(seed)
        t0=time.monotonic()
        ids=[parent]
        peak=[]
        wl=appearance.load_whitelist()
        with maker.session(self.iris_template(self.iris(parent))):
            if not src.get('extras'):z=maker.extras()
            if ab30 is not None:face_v2.apply_face_abmx(ab30)
            cur_ap=src.get('appear') or appearance.read_appear()
            proposals=appearance.makeup_proposals(cur_ap,wl,rng)
            for k,(label,upd) in enumerate(proposals):
                self.check()
                self.report('妆容优选 · 正在实拍 %d / 8'%(k+1))
                ap_new=dict(cur_ap)
                ap_new.update(upd)
                key=self.capture(x,[parent],seed,label,z,abmx30=ab30,appear=ap_new,overlay=ov)
                ids.append(key)
                peak.append(memory() or 0)
            face_overlay.set_overlay(None,'under');face_overlay.set_overlay(None,'over')
        self.data['rounds'].append(dict(ids=ids,selected=[],best=parent,first=parent if r['depth']==1 else r['first'],
            previous=self.data['cursor'],depth=r['depth']+1,seed=seed,locks=list(regions.GROUPS),
            abmx=False,focus='妆容优选',seconds=round(time.monotonic()-t0,2),peakMiB=max(peak or [0]),explore=False))
        self.data['cursor']=len(self.data['rounds'])-1
        self.save()
    def advance_deep_refine(self,auto_single=False):
        """Deep 42-slider + 8-ABMX + 5-brow + verified vanilla asset optimization for maximum 3D likeness."""
        from . import appearance,face_v2,face_overlay
        if self.data.get('renderer') not in ('0.4.0','0.5.0','0.6.0'):raise ValueError('请先以当前版本重新生成')
        r=self.current
        if not r or len(r['selected'])!=1:raise ValueError('请单选一张作为深度精修起点')
        parent=r['selected'][0]
        src=self.item(parent)
        x=vals(src)
        z=np.array(src.get('extras',np.zeros(11,np.float32)),dtype=np.float32)
        ab30=({k:np.array(v,dtype=np.float32) for k,v in src['abmx30'].items()} if src.get('abmx30') else face_v2.default_abmx())
        ov=src.get('overlay')
        seed=uuid.uuid4().int>>96
        rng=np.random.default_rng(seed)
        t0=time.monotonic()
        target_rgb=image(self.folder/'target.png')
        s0_vec=np.array(self.data.get('s0_init',x),dtype=np.float32)
        hair_keys={'hairBackId','hairFrontId','hairSideId','hairColor'}
        ids=[parent]
        peak=[]
        self.preview(parent)
        with maker.session(self.iris_template(self.iris(parent))):
            if not src.get('extras'):z=maker.extras()
            face_overlay.set_overlay(None,'under');face_overlay.set_overlay(None,'over')
            ap_src=dict(src.get('appear') or appearance.read_appear())
            orig_hair={hk:ap_src[hk] for hk in hair_keys if hk in ap_src}
            ap_open=appearance.set_appear({**{k:v for k,v in ap_src.items() if k not in hair_keys},'hairFrontId':0,'hairSideId':0})
            time.sleep(.55)
            face_v2.apply_face_abmx(ab30)
            self.report('深度精修 · 写实素材协同搜索 (1/2)')
            ap_opt,_=appearance.optimize_appearance_assets(
                target_rgb,ap_open,
                lambda idx,upd:(self.check(),appearance.set_appear(upd),maker.render('dap_'+uid(),x,.18))[2],
                fast=False,
            )
            self.report('深度精修 · 42 滑块 + 8 骨骼 ArcFace/SFace 精修 (2/2)')
            best_s,best_ab,best_z,id_info=face_v2.optimize_identity_deep(
                target_rgb,x,ab30,s0_vec,
                lambda idx,s,ab:(self.check(),face_v2.apply_face_abmx(ab),maker.render('did_'+uid(),s,.18))[2],
                max_evals=110,
                brow_fn=lambda zc,s,ab:(appearance.set_appear({'eyebrowLayout':[float(v) for v in zc[:4]],'eyebrowTilt':float(zc[4])}),face_v2.apply_face_abmx(ab),maker.render('dbrow_'+uid(),s,.18))[2],
                z_init=z,
            )
            ap_opt['eyebrowLayout']=[float(v) for v in best_z[:4]]
            ap_opt['eyebrowTilt']=float(best_z[4])
            ap_final=appearance.set_appear({**ap_opt,**orig_hair})
            time.sleep(.55)
            face_v2.apply_face_abmx(best_ab)
            n_keep=2 if auto_single else 9
            for k in range(1,n_keep):
                self.check()
                self.report('深度精修 · 正在渲染候选 %d / %d'%(k,n_keep-1))
                if k==1:
                    sx,sz,sab,lbl=best_s,best_z,best_ab,'深度精修最优'
                else:
                    sig=[0,0,.025,.030,.035,.040,.045,.050,.055][k]
                    sx=best_s.copy()
                    dlt=rng.normal(0,sig,54)
                    dlt[rng.random(54)<.45]=0
                    sx[:54]=np.clip(sx[:54]+dlt,-.35,1.35)
                    sz=regions.jitter(best_z,rng,sig,abmx=True)
                    sab=best_ab
                    lbl='精修微调'
                key=self.capture(sx,[parent],seed,lbl,sz,abmx30=sab,appear=ap_final,overlay=ov)
                ids.append(key)
                peak.append(memory() or 0)
            face_overlay.set_overlay(None,'under');face_overlay.set_overlay(None,'over')
        best_id=max(ids,key=lambda ci:self.item(ci).get('idSim') or -1.0)
        self.data['rounds'].append(dict(ids=ids,selected=[best_id],best=best_id,first=parent if r['depth']==1 else r['first'],
            previous=self.data['cursor'],depth=r['depth']+1,seed=seed,locks=[],
            abmx=True,focus='深度精修',deep_info=id_info,seconds=round(time.monotonic()-t0,2),peakMiB=max(peak or [0]),explore=False))
        self.data['cursor']=len(self.data['rounds'])-1
        self.save()
    def advance_overlay(self):
        """Stage 2: Lock bones & makeup, bake Closed-Loop De-Lit UV overlays across modes & blend strengths."""
        from . import appearance,face_v2,face_overlay
        if self.data.get('renderer') not in ('0.4.0','0.5.0','0.6.0'):raise ValueError('请先以当前版本重新生成')
        r=self.current
        if not r or len(r['selected'])!=1:raise ValueError('请单选一张作为贴图融合起点')
        parent=r['selected'][0]
        src=self.item(parent)
        x=vals(src)
        z=np.array(src.get('extras',np.zeros(11,np.float32)),dtype=np.float32)
        ab30=({k:np.array(v,dtype=np.float32) for k,v in src['abmx30'].items()} if src.get('abmx30') else None)
        ap_base=src.get('appear')
        seed=uuid.uuid4().int>>96
        t0=time.monotonic()
        ids=[]
        peak=[]
        hair_keys={'hairBackId','hairFrontId','hairSideId','hairColor'}
        target_rgb=image(self.folder/'target.png')
        with maker.session(self.iris_template(self.iris(parent))):
            if not src.get('extras'):z=maker.extras()
            if ab30 is not None:
                if ap_base is not None:
                    ap_eff=dict(ap_base)
                    ap_eff['eyebrowLayout']=[float(v) for v in z[:4]]
                    ap_eff['eyebrowTilt']=float(z[4])
                    ap_base=appearance.set_appear(ap_eff)
                else:
                    maker.extras(np.r_[z[:5],np.ones(6,dtype=np.float32)])
                    ap_base=appearance.read_appear()
                face_v2.apply_face_abmx(ab30)
            else:
                maker.extras(z)
                if ap_base is not None:ap_base=appearance.set_appear(ap_base)
                else:ap_base=appearance.read_appear()
            orig_hair={hk:ap_base[hk] for hk in hair_keys}
            ap_open=appearance.set_appear({'hairFrontId':0,'hairSideId':0})
            time.sleep(.55)
            if ab30 is not None:face_v2.apply_face_abmx(ab30)
            face_overlay.set_overlay(None,'under');face_overlay.set_overlay(None,'over')
            base_shot=maker.render('ov_base_'+uid(),x,.35)
            maker.request('faceuv',base_shot.stem,0,.5,0,19,9)
            fuv_path=WORK/(base_shot.stem+'.fuv')
            hs2_rgb=image(base_shot)
            lut=face_overlay.build_uv_remap(fuv_path,h=512,w=512,tex_size=1024)
            options=[
                ('底层融合 70%','under',0.70,'core',False),
                ('底层融合 85%','under',0.85,'core',False),
                ('底层含眉 85%','under',0.85,'core',True),
                ('眼鼻融合 65%','over',0.65,'eye_nose',False),
                ('无眉精融 65%','over',0.65,'core',False),
                ('无眉精融 75%','over',0.75,'core',False),
                ('含眉精融 80%','over',0.80,'core',True),
                ('含眉精融 90%','over',0.90,'core',True),
            ]
            ov_results=[]
            for k,(label,mode,opac,mstyle,inc_b) in enumerate(options):
                self.check()
                self.report('闭环去高光贴图 · 正在烘培 %d / 8 (%s)'%(k+1,label))
                ap_ov_open={ak:av for ak,av in ap_open.items() if ak not in hair_keys}
                if mstyle=='core':
                    lc=list(ap_base['lipColor'])
                    ap_ov_open['lipColor']=[lc[0],lc[1],lc[2],lc[3]*(0.12 if inc_b else 0.22)]
                if inc_b:
                    bc=list(ap_base['eyebrowColor'])
                    ap_ov_open['eyebrowColor']=[bc[0],bc[1],bc[2],0.05]
                appearance.set_appear(ap_ov_open)
                if ab30 is not None:face_v2.apply_face_abmx(ab30)
                ov_name=f'uv_{uid()}.png'
                ov_path=self.folder/ov_name
                def cl_render(png_p,md):
                    face_overlay.set_overlay(None,'under');face_overlay.set_overlay(None,'over')
                    face_overlay.set_overlay(png_p,mode=md)
                    return maker.render('ov_cl_'+uid(),x,.20)
                face_overlay.bake_face_overlay_closed_loop(
                    target_rgb,hs2_rgb,fuv_path,ov_path,cl_render,
                    mode=mode,opacity=opac,mask_style=mstyle,include_brows=inc_b,
                    iters=2,tex_size=1024,skin_color=ap_base['skinColor'][:3],lut=lut,
                )
                ap_ov={**ap_base,**ap_ov_open}
                ov_rec=dict(mode=mode,file=ov_name,hash=digest(ov_path),opacity=opac,style=mstyle,include_brows=inc_b)
                ov_results.append((label,ap_ov,ov_rec))
            # Restore hair once and capture all 9 candidates cleanly
            face_overlay.set_overlay(None,'under');face_overlay.set_overlay(None,'over')
            appearance.set_appear(ap_base)
            time.sleep(.55)
            if ab30 is not None:face_v2.apply_face_abmx(ab30)
            self.report('闭环去高光贴图 · 正在带发实拍 0 / 8')
            k0=self.capture(x,[parent],seed,'0% 无贴图',z,abmx30=ab30,appear=ap_base,overlay=None)
            ids.append(k0)
            for k,(label,ap_ov,ov_rec) in enumerate(ov_results):
                self.check()
                self.report('闭环去高光贴图 · 正在带发实拍 %d / 8'%(k+1))
                key=self.capture(x,[parent],seed,label,z,abmx30=ab30,appear=ap_ov,overlay=ov_rec)
                ids.append(key)
                peak.append(memory() or 0)
            face_overlay.set_overlay(None,'under');face_overlay.set_overlay(None,'over')
        best_id=max(ids,key=lambda ci:self.item(ci).get('idSim') or -1.0)
        self.data['rounds'].append(dict(ids=ids,selected=[best_id],best=best_id,first=parent if r['depth']==1 else r['first'],
            previous=self.data['cursor'],depth=r['depth']+1,seed=seed,locks=list(regions.GROUPS),
            abmx=False,focus='贴图融合',seconds=round(time.monotonic()-t0,2),peakMiB=max(peak or [0]),explore=False))
        self.data['cursor']=len(self.data['rounds'])-1
        self.save()
    def v3_state(self):
        from . import v3_project
        return v3_project.load_v3_state(self.folder)
    def set_v3_toggles(self,toggles):
        from . import v3_project
        st=v3_project.load_v3_state(self.folder)
        st['toggles'].update(toggles)
        v3_project.save_v3_state(self.folder,st)
        return st
    def set_v3_weights(self,weights):
        from . import v3_project
        st=v3_project.load_v3_state(self.folder)
        st['weights'].update(weights)
        v3_project.save_v3_state(self.folder,st)
        return st
    def rollback_v3_stage(self,stage_name=None):
        from . import v3_project
        return v3_project.rollback_stage(self,stage_name=stage_name)
    def record_user_pick(self,stage,cid):
        from . import v3_project
        st=v3_project.load_v3_state(self.folder)
        st['user_picks'].append(dict(stage=stage,cid=cid,ts=round(time.time(),1)))
        v3_project.save_v3_state(self.folder,st)
        return st
    def advance_v3_eyes(self,freeze_bones=True):
        from . import v3_project
        return v3_project.run_eyes_stage(self,freeze_bones=freeze_bones)
    def advance_v3_hair(self):
        from . import v3_project
        return v3_project.run_hair_stage(self)
    def advance_v3_brows(self):
        from . import v3_project
        return v3_project.run_brows_stage(self)
    def advance_v3_regional_overlay(self,weights=None):
        from . import v3_project
        return v3_project.run_overlay_stage(self,weights=weights)
    def advance_v4_materials(self):
        from . import v4_materials
        return v4_materials.run_v4_materials_stage(self)
    def run_v3_auto(self,toggles=None,weights=None):
        from . import v3_project
        return v3_project.run_auto_pipeline(self,toggles=toggles,weights=weights)
    def capture_multi_angles(self,cid):
        from . import v3_project
        return v3_project.capture_angles(self,cid)
    def merge_body(self,cid,body_photo,height_cm,side_photo=None,abmx=False):
        from . import v3_project
        return v3_project.merge_body(self,cid,body_photo,height_cm,side_photo=side_photo,abmx=abmx)
