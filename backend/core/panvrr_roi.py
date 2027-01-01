"""V5 shared fold-specific CT-only localization. No test labels used to form any ROI."""
from pathlib import Path
import time, math, json
import numpy as np
import pandas as pd
from scipy import ndimage
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import panvrr_core as C
import panvrr_torch as T

# Fixed before any test evaluation. Change only under a new protocol/namespace.
SETTINGS = dict(shape=[80,128,128], base=8, epochs=50, iters=50, patience=10, val_every=2, lr=0.001, batch=2, seed=42,
                threshold=0.25, margin_mm=35., component_fraction=0.05,
                min_mean_coverage=0.99, min_case_coverage=0.95, max_mean_roi_fraction=0.50,
                max_fallback_fraction=0.05)

# Training spec stays identical to V5.2 so existing locator.pt remains reusable.
ROI_POLICY = dict(version='65mm-global-v1', margin_mm=65., threshold=0.25, component_fraction=0.05)
def inference_settings(settings):
    return {**settings, **{k:v for k,v in ROI_POLICY.items() if k!='version'}}
def roi_signature(training_signature):
    return C.fingerprint([training_signature, ROI_POLICY])

def fold_dir(ctx,fold): return ctx.paths.root / 'nb01b' / f'fold{int(fold)}'
def checkpoint(ctx,fold): return fold_dir(ctx,fold)/'locator.pt'
def spec(ctx): return {**SETTINGS,**{k:C.PROFILES[ctx.profile][k] for k in ('epochs','iters','patience','val_every')},'spacing_zyx':ctx.pre['target_spacing_zyx'],'fingerprints':ctx.fingerprints}
def atomic_torch(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp'); torch.save(obj,temp); temp.replace(path)

def conv(a,b):
    return nn.Sequential(nn.Conv3d(a,b,3,padding=1,bias=False),nn.InstanceNorm3d(b,affine=True),nn.LeakyReLU(.1,inplace=True),nn.Conv3d(b,b,3,padding=1,bias=False),nn.InstanceNorm3d(b,affine=True),nn.LeakyReLU(.1,inplace=True))
class Localizer(nn.Module):
    def __init__(self,base=8):
        super().__init__(); self.enc=nn.ModuleList([conv(1,base),conv(base,2*base),conv(2*base,4*base),conv(4*base,8*base)])
        self.dec=nn.ModuleList([conv(12*base,4*base),conv(6*base,2*base),conv(3*base,base)])
        self.out=nn.Conv3d(base,1,1)
    def forward(self,x):
        z=[]
        for i,e in enumerate(self.enc):
            x=e(x); z.append(x)
            if i<3: x=nn.functional.max_pool3d(x,2)
        for d,s in zip(self.dec,reversed(z[:-1])):
            x=d(torch.cat([nn.functional.interpolate(x,size=s.shape[2:],mode='trilinear',align_corners=False),s],1))
        return self.out(x)

def low_image(raw,settings=SETTINGS):
    # Resize clipped HU, not labels or a ground-truth ROI. Fixed CT transform.
    return C.resize_to(np.clip(np.asarray(raw,dtype=np.float32),-150,250),settings['shape'],1)/200.-.25

def low_label(lab,settings=SETTINGS):
    # Preserve tiny foreground structures during downsampling by conservative pooling.
    a=torch.from_numpy(np.asarray(lab>0,dtype=np.float32))[None,None]
    return nn.functional.adaptive_max_pool3d(a,settings['shape'])[0,0].numpy()

def low_data(ctx,case,settings):
    root=ctx.paths.tmp/('roi_low_'+C.fingerprint([ctx.split_sha,ctx.pre,settings['shape']]))
    root.mkdir(parents=True,exist_ok=True); p=root/f'{case}.npz'
    if not p.is_file():
        x=low_image(np.load(ctx.processed/f'{case}_img.npy',mmap_mode='r'),settings)
        y=low_label(np.load(ctx.processed/f'{case}_lab.npy',mmap_mode='r'),settings)
        tmp=p.with_suffix('.tmp.npz'); np.savez_compressed(tmp,x=x.astype(np.float16),y=y.astype(np.uint8)); tmp.replace(p)
    return p
class CoarseDataset(Dataset):
    def __init__(self,paths): self.paths=paths
    def __len__(self): return len(self.paths)
    def __getitem__(self,i):
        with np.load(self.paths[i]) as z: return torch.from_numpy(z['x'].astype(np.float32)[None]),torch.from_numpy(z['y'].astype(np.float32)[None])

def loss_fn(logit,y):
    z=logit.float(); p=z.sigmoid(); dims=tuple(range(1,p.ndim))
    b=nn.functional.binary_cross_entropy_with_logits(z,y,pos_weight=z.new_tensor(5.))
    dice=1-((2*(p*y).sum(dims)+1)/((p+y).sum(dims)+1)).mean()
    return .5*b+.5*dice

def box_from_prob(prob,shape,spacing,settings=SETTINGS):
    # Connected components are evaluated on the low-resolution grid only.
    if not np.isfinite(prob).all(): raise FloatingPointError('Non-finite localizer output')
    cc,n=ndimage.label(prob>=settings['threshold']); fallback=False
    if not n:
        return [[0,int(s)] for s in shape],True,np.zeros(prob.shape,bool)
    counts=np.bincount(cc.ravel()); counts[0]=0
    keep=np.flatnonzero(counts>=max(1,settings['component_fraction']*counts.max())); keep=keep[keep!=0]
    mask=np.isin(cc,keep); nz=np.where(mask); box=[]
    for i,(v,N,S) in enumerate(zip(nz,shape,spacing)):
        margin=int(math.ceil(settings['margin_mm']/S)); scale=N/prob.shape[i]
        a=max(0,int(math.floor(v.min()*scale))-margin); b=min(N,int(math.ceil((v.max()+1)*scale))+margin)
        if b<=a: raise RuntimeError('Empty ROI')
        box.append([a,b])
    return box,fallback,mask

def as_slices(box,shape):
    if len(box)!=3 or any(not 0<=int(a)<int(b)<=int(n) for (a,b),n in zip(box,shape)): raise ValueError(f'Invalid box {box}, shape {shape}')
    return tuple(slice(int(a),int(b)) for a,b in box)

@torch.no_grad()
def predict_box(model,raw,spacing,settings=SETTINGS):
    model.eval(); x=torch.from_numpy(low_image(raw,settings)[None,None]).to(T.DEVICE)
    with T.amp_context(T.DEVICE.type=='cuda'): p=model(x).float().sigmoid()[0,0].cpu().numpy()
    return box_from_prob(p,raw.shape,spacing,settings)

def coverage(mask,sl): return float(mask[sl].sum()/max(1,mask.sum()))
def audit_one(ctx,model,case,settings,partition):
    raw=np.load(ctx.processed/f'{case}_img.npy',mmap_mode='r')
    box,fallback,coarse=predict_box(model,raw,settings['spacing_zyx'],inference_settings(settings))
    sl=as_slices(box,raw.shape); lab=np.load(ctx.processed/f'{case}_lab.npy',mmap_mode='r')
    organ=lab>0; mass=lab==2; low=low_label(lab,settings)>0
    # Organ Dice computed at original preprocessed resolution (not the coarse proxy).
    # Upsample the conservative coarse binary mask to same grid as label.
    pred=C.resize_to(coarse.astype(np.uint8),lab.shape,0)>0
    return box,dict(case_id=case,partition=partition,organ_dice=float(2*(pred&organ).sum()/max(1,pred.sum()+organ.sum())),
                    coarse_grid_dice=float(2*(coarse&low).sum()/max(1,coarse.sum()+low.sum())),mass_coverage=coverage(mass,sl),
                    organ_coverage=coverage(organ,sl),roi_fraction=float(np.prod([b-a for a,b in box])/np.prod(raw.shape)),
                    fallback=bool(fallback),mass_voxels=int(mass.sum()),roi_mass_voxels=int(mass[sl].sum()),
                    roi_box=json.dumps(box))

def train_localizer(ctx,fold,deadline=None):
    rd=fold_dir(ctx,fold); rd.mkdir(parents=True,exist_ok=True); settings=spec(ctx)
    tr,va=ctx.fold_cases(fold); C.assert_cases_allowed(ctx.manifest,tr+va)
    sig=C.fingerprint([settings,fold,tr,va]); ck=checkpoint(ctx,fold); last=rd/'last.pt'
    if (rd/'DONE.json').is_file():
        old=C.load_json(rd/'DONE.json')
        if old.get('roi_policy')==ROI_POLICY:
            return verify_locator(ctx,fold,require_pass=False)
        # Only migrate the known original V5.2 policy. Never silently reuse fine model runs.
        assert ((old.get('roi_policy') is None and old['signature']==sig) or (old.get('roi_policy')==dict(version='55mm-global-v1', margin_mm=55., threshold=0.25, component_fraction=0.05) and old.get('training_signature')==sig)), 'Unexpected prior ROI protocol'
        assert ck.is_file() and C.sha256_file(ck)==old['checkpoint_sha256'], 'Original locator checkpoint missing or changed'
        assert C.sha256_file(rd/'roi_boxes.json')==old['boxes_sha256'], 'Original ROI boxes changed'
        if any((ctx.paths.root/'runs').rglob('*.pt')) or any((ctx.paths.root/'nnunet_results').rglob('*.pth')) or (ctx.paths.root/'nb04'/'test_lock_record.json').exists():
            raise RuntimeError('Detach downstream experiment outputs before ROI correction; old fine models cannot be reused.')
        C.save_json(rd/'original_35mm_summary.json',old)
        C.log(f'Fold {fold}: re-auditing existing checkpoint with global 65 mm ROI; no retraining')
        # Leave original DONE until successful audit; interrupted sessions can safely retry.

    T.seed_everything(settings['seed']+fold)
    model=Localizer(settings['base']).to(T.DEVICE); opt=torch.optim.AdamW(model.parameters(),lr=settings['lr'],weight_decay=1e-5)
    scaler=torch.amp.GradScaler('cuda',enabled=T.DEVICE.type=='cuda'); start=0; logs=[]; best=-1.; best_epoch=0
    if last.is_file():
        j=torch.load(last,map_location=T.DEVICE,weights_only=False); assert j['signature']==sig,'Localizer resume signature mismatch'
        model.load_state_dict(j['model']); opt.load_state_dict(j['opt']); scaler.load_state_dict(j['scaler']); start=j['epoch']; logs=j['logs']; best=j['best']; best_epoch=j['best_epoch']; del j
    if not ck.is_file():
        best_path=rd/'locator_best.pt'
        cache=[]
        for i,c in enumerate(tr):
            if deadline and time.time()>deadline: return {'status':'PAUSED_CACHE'}
            cache.append(low_data(ctx,c,settings))
            if (i+1)%30==0: C.log(f'Localizer fold {fold}: cached {i+1}/{len(tr)} training cases')
        ds=CoarseDataset(cache)
        val_cache=[low_data(ctx,c,settings) for c in va]
        vds=CoarseDataset(val_cache)
        for ep in range(start,settings['epochs']):
            if best_epoch and start>=best_epoch+settings['patience']: break
            if deadline and time.time()>deadline: return {'status':'PAUSED'}
            t0=time.time(); model.train(); T.seed_everything(settings['seed']+fold*1000+ep)
            sampler=torch.utils.data.RandomSampler(ds,replacement=True,num_samples=settings['iters']*settings['batch'])
            dl=DataLoader(ds,batch_size=settings['batch'],sampler=sampler,num_workers=2,pin_memory=T.DEVICE.type=='cuda'); vals=[]
            for x,y in dl:
                x=x.to(T.DEVICE); y=y.to(T.DEVICE)
                if np.random.rand()<.5: x=x.flip(-1); y=y.flip(-1)
                x=x+float(np.random.uniform(-.05,.05)); opt.zero_grad(set_to_none=True)
                with T.amp_context(T.DEVICE.type=='cuda'): z=model(x)
                loss=loss_fn(z,y)
                if not torch.isfinite(loss): raise FloatingPointError('Localizer non-finite loss')
                scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),12.); scaler.step(opt); scaler.update(); vals.append(loss.item())
            score=None
            if (ep+1)%settings['val_every']==0 or ep+1==settings['epochs']:
                model.eval(); scores=[]
                with torch.no_grad():
                    for x,y in DataLoader(vds,batch_size=settings['batch'],shuffle=False,num_workers=2):
                        x=x.to(T.DEVICE); y=y.to(T.DEVICE)>0
                        with T.amp_context(T.DEVICE.type=='cuda'): pred=model(x).float().sigmoid()>=settings['threshold']
                        dims=tuple(range(1,pred.ndim)); d=2*(pred&y).sum(dims)/(pred.sum(dims)+y.sum(dims)).clamp_min(1)
                        scores.extend(d.cpu().tolist())
                score=float(np.mean(scores))
                if score>best:
                    best,best_epoch=score,ep+1
                    atomic_torch(best_path,dict(signature=sig,model=model.state_dict(),epoch=best_epoch,best=best))
            logs.append(dict(epoch=ep+1,loss=float(np.mean(vals)),steps=len(vals),val_coarse_dice=score,seconds=time.time()-t0)); C.save_csv(pd.DataFrame(logs),rd/'training_log.csv')
            atomic_torch(last,dict(signature=sig,model=model.state_dict(),opt=opt.state_dict(),scaler=scaler.state_dict(),epoch=ep+1,logs=logs,best=best,best_epoch=best_epoch))
            start=ep+1
            C.log(f'Localizer fold {fold} epoch {ep+1}/{settings["epochs"]}: loss {np.mean(vals):.4f}, val {score}, {time.time()-t0:.1f}s')
            if best_epoch and start-best_epoch>=settings['patience']: break
        if not best_path.is_file(): raise RuntimeError('No localizer validation checkpoint')
        j=torch.load(best_path,map_location=T.DEVICE,weights_only=False); assert j['signature']==sig and j['epoch']==best_epoch
        model.load_state_dict(j['model']); del j
        atomic_torch(ck,dict(signature=sig,model=model.state_dict(),settings=settings,train_cases=tr,epoch=best_epoch,epochs_run=start,best=best))
    else:
        j=torch.load(ck,map_location=T.DEVICE,weights_only=False); assert j['signature']==sig and j['train_cases']==tr and j['settings']==settings, 'Original localizer checkpoint mismatch'; model.load_state_dict(j['model']); del j
        logs=C.read_csv(rd/'training_log.csv').to_dict('records')
    # Best development-validation checkpoint. No validation labels are used to form individual predicted boxes.
    boxes={}; rows=[]
    for partition,cases in [('training',tr),('validation',va)]:
        for i,c in enumerate(cases):
            if deadline and time.time()>deadline: return {'status':'PAUSED_AUDIT'}
            boxes[c],r=audit_one(ctx,model,c,settings,partition); rows.append(r)
            if (i+1)%20==0: C.log(f'Localizer fold {fold}: audit {partition} {i+1}/{len(cases)}')
    df=pd.DataFrame(rows); v=df[df.partition=='validation']; t=df[df.partition=='training']; assert len(v)==len(va)
    C.save_json(rd/'roi_boxes.json',boxes); C.save_csv(df,rd/'roi_case_metrics.csv')
    gate=bool(v.mass_coverage.mean()>=settings['min_mean_coverage'] and v.mass_coverage.min()>=settings['min_case_coverage'] and v.roi_fraction.mean()<=settings['max_mean_roi_fraction'] and v.fallback.mean()<=settings['max_fallback_fraction'])
    meta=torch.load(ck,map_location='cpu',weights_only=False); chosen_epoch=meta['epoch']; epochs_run=meta['epochs_run']; del meta
    summary=dict(best_epoch=chosen_epoch,epochs_run=epochs_run,status='PASSED' if gate else 'FAILED_REVIEW',passed=gate,fold=fold,n_train=len(tr),n_val=len(va),mean_organ_dice=float(v.organ_dice.mean()),mean_mass_coverage=float(v.mass_coverage.mean()),min_mass_coverage=float(v.mass_coverage.min()),mean_organ_coverage=float(v.organ_coverage.mean()),mean_roi_fraction=float(v.roi_fraction.mean()),fallback_fraction=float(v.fallback.mean()),train_mean_mass_coverage=float(t.mass_coverage.mean()),train_min_mass_coverage=float(t.mass_coverage.min()),train_hours=sum(r['seconds'] for r in logs)/3600,locked_test_used=False,settings=inference_settings(settings),training_signature=sig,roi_policy=ROI_POLICY,signature=roi_signature(sig),checkpoint_sha256=C.sha256_file(ck),boxes_sha256=C.sha256_file(rd/'roi_boxes.json'))
    C.save_json(rd/'DONE.json',summary); last.unlink(missing_ok=True); (rd/'locator_best.pt').unlink(missing_ok=True); print(summary,flush=True)
    del model,opt; torch.cuda.empty_cache(); return summary

def verify_locator(ctx,fold,require_pass=True):
    rd=fold_dir(ctx,fold); d=C.load_json(rd/'DONE.json'); tr,va=ctx.fold_cases(fold)
    training_sig=C.fingerprint([spec(ctx),fold,tr,va])
    assert d.get('roi_policy')==ROI_POLICY and d.get('training_signature')==training_sig and d['signature']==roi_signature(training_sig),'Localizer split/config or ROI policy mismatch; use corrected NB01B output'
    assert C.sha256_file(checkpoint(ctx,fold))==d['checkpoint_sha256'],'Localizer weights changed'
    assert C.sha256_file(rd/'roi_boxes.json')==d['boxes_sha256'],'ROI boxes changed'
    if require_pass and not d['passed']: raise RuntimeError(f'Fold {fold} localizer failed coverage/efficiency gate. Inspect NB01B before training.')
    return d

def roi_identity(ctx,fold):
    d=verify_locator(ctx,fold); return C.fingerprint([d['checkpoint_sha256'],d['boxes_sha256'],d['signature']])

def load_locator(ctx,fold):
    verify_locator(ctx,fold); j=torch.load(checkpoint(ctx,fold),map_location=T.DEVICE,weights_only=False)
    m=Localizer(j['settings']['base']).to(T.DEVICE); m.load_state_dict(j['model']); m.eval(); return m

def get_boxes(ctx,fold):
    verify_locator(ctx,fold); return C.load_json(fold_dir(ctx,fold)/'roi_boxes.json')

class ROIStore(T.Store):
    def __init__(self,ctx,stats,fold):
        super().__init__(ctx.processed,ctx.geometry,stats); self.boxes=get_boxes(ctx,fold); self._coords={}
    def slices(self,case): return as_slices(self.boxes[case],super().image(case).shape)
    def full_label(self,case): return super().label(case)
    def image(self,case): return super().image(case)[self.slices(case)]
    def label(self,case): return super().label(case)[self.slices(case)]
    def coords(self,case):
        if case not in self._coords:
            # Training coordinates derived only from labels INSIDE predicted ROI. No oracle crop expansion.
            sl=self.slices(case); lo=np.array([s.start for s in sl]); hi=np.array([s.stop for s in sl]); out=[]
            for p,cls in zip(super().coords(case),(2,1)):
                p=p[np.all((p>=lo)&(p<hi),axis=1)]-lo
                if not len(p):
                    lab=self.label(case); m=lab==2 if cls==2 else lab>0
                    p=np.argwhere(m)
                    if len(p)>50000: p=p[np.linspace(0,len(p)-1,50000,dtype=int)]
                out.append(p.astype(np.int32))
            self._coords[case]=tuple(out)
        return self._coords[case]
    def expand(self,case,p):
        shape=self.full_label(case).shape; sl=self.slices(case)
        out=np.zeros(p.shape[:-3]+shape,dtype=p.dtype); out[(...,)+sl]=p; return out

# Test ROIs are cached once AFTER the locked-test protocol and all model hashes are recorded.
# They are shared exactly by every fine model including native nnU-Net.
def test_boxes(ctx,fold):
    lock=ctx.paths.root/'nb04'/'test_lock_record.json'
    if not lock.is_file(): raise PermissionError('Locked test ROI generation requires frozen checkpoint lock')
    rec=C.load_json(lock); rd=ctx.paths.root/'nb04'/'test_roi'; rd.mkdir(parents=True,exist_ok=True)
    loc=verify_locator(ctx,fold); expected=C.fingerprint([rec['protocol_hash'],roi_identity(ctx,fold),ctx.test_cases()]); dest=rd/f'fold{fold}_boxes.json'
    if dest.is_file():
        j=C.load_json(dest); assert j['identity']==expected and set(j['boxes'])==set(ctx.test_cases()),'Test ROI cache mismatch'
        return j['boxes']
    model=load_locator(ctx,fold); boxes={}
    for c in ctx.test_cases():
        raw=np.load(ctx.processed/f'{c}_img.npy',mmap_mode='r'); boxes[c],_,_=predict_box(model,raw,ctx.pre['target_spacing_zyx'],inference_settings(spec(ctx)))
    C.save_json(dest,dict(identity=expected,boxes=boxes)); del model; torch.cuda.empty_cache(); return boxes

def audit_test_boxes(ctx):
    rows=[]
    for fold in range(5):
        for c,box in test_boxes(ctx,fold).items():
            lab=np.load(ctx.processed/f'{c}_lab.npy',mmap_mode='r'); sl=as_slices(box,lab.shape)
            rows.append(dict(fold=fold,case_id=c,mass_coverage=coverage(lab==2,sl),organ_coverage=coverage(lab>0,sl),roi_fraction=float(np.prod([b-a for a,b in box])/np.prod(lab.shape))))
    C.save_csv(pd.DataFrame(rows),ctx.paths.root/'nb04'/'locked_test_roi_coverage.csv')
