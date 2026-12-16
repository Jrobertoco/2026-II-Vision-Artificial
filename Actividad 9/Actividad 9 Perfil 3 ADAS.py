import os, random, time, json, platform
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from sklearn.metrics import confusion_matrix

# CONFIGURACION
ROOT = Path( r"C:\Users\Roberto.Cardenas\OneDrive - AUO Mobility Solutions Corporation\Documents\MCD\vision\Sesion 9\CamVid")
OUT = Path('resultados_actividad9')
SIZE = (352, 256)  # ancho, alto
EPOCHS = 10
BATCH = 2
LR = 1e-3
SEED = 42
NCLASS = 11
VOID = 11
DEVICE = 'cpu'
NAMES = ['Sky','Building','Pole','Road','Pavement','Tree','SignSymbol','Fence','Car','Pedestrian','Bicyclist']
MEAN = np.array([.485,.456,.406], dtype=np.float32)
STD = np.array([.229,.224,.225], dtype=np.float32)

def seed_all():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

def light(img, condition):
    if condition == 'dusk':
        return np.clip((img ** 1.35) * .65, 0, 1)
    if condition == 'night':
        rng = np.random.default_rng(123)
        return np.clip((img ** 1.7) * .23 + rng.normal(0,.025,img.shape), 0, 1)
    return img

class CamVid(Dataset):
    def __init__(self, split, condition='day'):
        self.condition = condition
        folder = ROOT / split
        masks = ROOT / (split + 'annot')
        self.pairs = []
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in ('.png','.jpg','.jpeg'): continue
            candidates = [masks / (p.stem + s) for s in ('.png','.jpg','.jpeg')]
            match = next((q for q in candidates if q.exists()), None)
            if match: self.pairs.append((p,match))
        if not self.pairs: raise RuntimeError(f'Sin pares imagen-mascara en {folder} y {masks}')
    def __len__(self): return len(self.pairs)
    def __getitem__(self, i):
        ip, mp = self.pairs[i]
        img = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
        if img is None or mask is None: raise RuntimeError(str(ip))
        if mask.ndim != 2: raise ValueError(f'Mascara no indexada: {mp}. Usa CamVid de SegNet.')
        img = cv2.cvtColor(cv2.resize(img, SIZE), cv2.COLOR_BGR2RGB).astype(np.float32)/255.
        mask = cv2.resize(mask, SIZE, interpolation=cv2.INTER_NEAREST).astype(np.int64)
        if np.any(mask > VOID): raise ValueError(f'Indices inesperados en {mp}: {np.unique(mask)}')
        img = light(img, self.condition)
        x = torch.from_numpy(((img-MEAN)/STD).transpose(2,0,1).copy()).float()
        return x, torch.from_numpy(mask.copy()).long(), str(ip)

def loader(split, condition='day', shuffle=False):
    dataset = CamVid(split, condition)
    if split == 'train' and BATCH < 2:
        raise ValueError('DeepLabV3Plus requiere BATCH >= 2 durante entrenamiento.')
    dl = DataLoader(dataset, batch_size=BATCH, shuffle=shuffle, num_workers=0,
                    drop_last=(split == 'train'))
    print(f'Dataset {split}: {len(dataset)} imagenes, {len(dl)} lotes, drop_last={split == "train"}')
    if len(dl) == 0:
        raise ValueError(f'No hay lotes para {split}; reduce BATCH o revisa el dataset.')
    return dl

def model_make(arch,encoder):
    return smp.create_model(arch, encoder_name=encoder, encoder_weights=None, in_channels=3, classes=NCLASS).to(DEVICE)

def loss_fn(logits,y,weights=None):
    return torch.nn.functional.cross_entropy(logits,y,weight=weights,ignore_index=VOID)

def class_weights(dl):
    counts = np.zeros(NCLASS,dtype=np.float64)
    for _,y,_ in dl:
        counts += np.bincount(y.numpy().ravel(),minlength=NCLASS+1)[:NCLASS]
    freq = counts / max(counts.sum(),1)
    weights = 1/np.sqrt(np.maximum(freq,1e-8))
    weights = np.minimum(weights,10)
    return torch.tensor(weights/weights.mean(),dtype=torch.float32)

def metrics(cm):
    tp=np.diag(cm).astype(float); fp=cm.sum(0)-tp; fn=cm.sum(1)-tp
    den=tp+fp+fn
    iou=np.divide(tp,den,out=np.full(NCLASS,np.nan),where=den>0)
    dice=np.divide(2*tp,2*tp+fp+fn,out=np.full(NCLASS,np.nan),where=(2*tp+fp+fn)>0)
    return dict(miou=float(np.nanmean(iou)),micro_iou=float(tp.sum()/max(tp.sum()+fp.sum()+fn.sum(),1)),
                pixel_acc=float(tp.sum()/max(cm.sum(),1)),mean_dice=float(np.nanmean(dice))),iou,dice

def evaluate(model,dl, collect=False):
    model.eval(); cm=np.zeros((NCLASS,NCLASS),dtype=np.int64); errors=[]
    with torch.inference_mode():
        for x,y,paths in dl:
            pred=model(x.to(DEVICE)).argmax(1).cpu().numpy()
            gt=y.numpy(); valid=(gt!=VOID)
            cm+=confusion_matrix(gt[valid],pred[valid],labels=np.arange(NCLASS))
            if collect:
                for j in range(len(paths)):
                    v=valid[j]; score=np.mean(pred[j][v]!=gt[j][v]) if v.any() else 0
                    errors.append((score,paths[j],gt[j].copy(),pred[j].copy()))
    summary,iou,dice=metrics(cm)
    return summary,iou,dice,cm,errors

def train_run(arch,encoder,tag,weighted=False):
    seed_all()
    tr=loader('train',shuffle=True); va=loader('val')
    model=model_make(arch,encoder)
    opt=torch.optim.Adam(model.parameters(),lr=LR)
    weights=class_weights(tr) if weighted else None
    history=[]; best=-1
    for epoch in range(1,EPOCHS+1):
        epoch_start=time.perf_counter()
        model.train(); total=0.; seen=0
        for x,y,_ in tr:
            opt.zero_grad(); logits=model(x); loss=loss_fn(logits,y,weights)
            loss.backward(); opt.step()
            total+=loss.item()*len(x); seen+=len(x)
        val,_,_,_,_=evaluate(model,va)
        history.append(dict(epoch=epoch,loss=total/seen,val_miou=val['miou'],epoch_minutes=(time.perf_counter()-epoch_start)/60))
        print(tag,epoch,history[-1],flush=True)
        if val['miou']>best:
            best=val['miou']; torch.save(model.state_dict(),OUT/f'{tag}.pt')
    pd.DataFrame(history).to_csv(OUT/f'{tag}_historia.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    ax[0].plot([r['epoch'] for r in history],[r['loss'] for r in history]); ax[0].set_title('Perdida entrenamiento')
    ax[1].plot([r['epoch'] for r in history],[r['val_miou'] for r in history]); ax[1].set_title('mIoU validacion')
    for a in ax:a.set_xlabel('Epoca')
    fig.tight_layout();fig.savefig(OUT/f'{tag}_curvas.png');plt.close(fig)
    return best

def load_best(arch,encoder,tag):
    model=model_make(arch,encoder)
    model.load_state_dict(torch.load(OUT/f'{tag}.pt',map_location='cpu',weights_only=True))
    model.eval();return model

def latency(model):
    x=torch.randn(1,3,SIZE[1],SIZE[0]); model.eval()
    with torch.inference_mode():
        for _ in range(5):model(x)
        times=[]
        for _ in range(50):
            start=time.perf_counter();model(x);times.append((time.perf_counter()-start)*1000)
    return float(np.mean(times))

def save_errors(errors,tag):
    errors=sorted(errors,key=lambda x:x[0],reverse=True)[:3]
    for i,(score,path,gt,pred) in enumerate(errors,1):
        img=cv2.imread(path);img=cv2.cvtColor(cv2.resize(img,SIZE),cv2.COLOR_BGR2RGB)
        fig,ax=plt.subplots(1,3,figsize=(12,3))
        ax[0].imshow(img);ax[0].set_title('Imagen')
        ax[1].imshow(gt,vmin=0,vmax=11,cmap='tab20');ax[1].set_title('Mascara real')
        ax[2].imshow(pred,vmin=0,vmax=11,cmap='tab20');ax[2].set_title(f'Prediccion; error {score:.2%}')
        for a in ax:a.axis('off')
        fig.tight_layout();fig.savefig(OUT/f'{tag}_error_{i}.png');plt.close(fig)

def test_run(arch,encoder,tag,condition='day',errors=False):
    model=load_best(arch,encoder,tag)
    summary,iou,dice,cm,examples=evaluate(model,loader('test',condition),errors)
    if errors:save_errors(examples,tag+'_'+condition)
    summary.update(model=tag,condition=condition,parameters=sum(p.numel() for p in model.parameters()),latency_ms=latency(model))
    rows=[dict(model=tag,condition=condition,clase=NAMES[i],iou=iou[i],dice=dice[i]) for i in range(NCLASS)]
    return summary,rows,cm

def verify_dataset():
    print('\nVerificacion del dataset:', ROOT)
    missing=[]
    for split in ('train','trainannot','val','valannot','test','testannot'):
        folder=ROOT/split
        if not folder.is_dir():
            missing.append(str(folder))
            print('[FALTA]',folder)
        else:
            count=sum(p.suffix.lower() in ('.png','.jpg','.jpeg') for p in folder.iterdir())
            print('[OK]',split,':',count,'archivos de imagen')
            if count==0:missing.append(str(folder)+' (vacia)')
    if missing:
        raise FileNotFoundError('Carpetas faltantes o vacias:\n'+'\n'.join(missing))


def train_or_reuse(arch, encoder, tag, weighted=False):
    weights_path=OUT/f'{tag}.pt'
    history_path=OUT/f'{tag}_historia.csv'
    if weights_path.exists() and history_path.exists():
        try:
            history=pd.read_csv(history_path)
            if (len(history)==EPOCHS and 'val_miou' in history.columns
                and history['val_miou'].notna().any()):
                print(f'[REUTILIZADO] {tag}: entrenamiento completo guardado')
                return float(history['val_miou'].max())
        except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
            print(f'No se puede reutilizar {tag}: {exc}')
    print(f'[ENTRENANDO] {tag} ({arch}, {encoder})')
    return train_run(arch,encoder,tag,weighted)


def main():
    OUT.mkdir(exist_ok=True)
    seed_all()
    print('PyTorch:',torch.__version__,'SMP:',smp.__version__,'CPU:',platform.processor())
    verify_dataset()
    config=dict(root=str(ROOT),size=SIZE,epochs=EPOCHS,batch=BATCH,lr=LR,
                seed=SEED,torch=torch.__version__,smp=smp.__version__,pretrained=False)
    config_path=OUT/'config.json'
    if config_path.exists():
        previous=json.loads(config_path.read_text(encoding='utf-8'))
        keys=('root','size','batch','lr','seed','pretrained')
        # Older configurations may not record pretrained. They are not safely reusable.
        if any(previous.get(k)!=config.get(k) for k in keys):
            print('AVISO: La configuracion guardada difiere de la actual.')
            print('Los checkpoints anteriores podrian no ser comparables.')
            print('Para entrenar desde cero, mueve o elimina resultados_actividad9.')
    config_path.write_text(json.dumps(config,indent=2),encoding='utf-8')
    configs=[('Unet','resnet18','A_unet'),
             ('UnetPlusPlus','resnet18','A_unetpp'),
             ('DeepLabV3Plus','resnet18','A_deeplab')]
    scores={}
    for a,e,t in configs:
        scores[t]=train_or_reuse(a,e,t)
    best_tag=max(scores,key=scores.get)
    best_arch=next(a for a,e,t in configs if t==best_tag)
    configs += [(best_arch,'mobilenet_v2','B_mobile'),
                (best_arch,'resnet34','B_resnet34')]
    for a,e,t in configs[3:]:
        scores[t]=train_or_reuse(a,e,t)
    base=next((a,e,t) for a,e,t in configs if t==best_tag)
    train_or_reuse(base[0],base[1],'C_weighted',weighted=True)
    configs.append((base[0],base[1],'C_weighted'))
    summaries=[];classrows=[]
    for a,e,t in configs:
        summary,rows,_=test_run(a,e,t,errors=(t==best_tag))
        summaries.append(summary);classrows+=rows
    a,e,t=base
    cms={}
    for cond in ('day','dusk','night'):
        summary,rows,cm=test_run(a,e,t,cond)
        summaries.append(dict(summary,model=t+'_iluminacion'))
        classrows+=rows;cms[cond]=cm
    pd.DataFrame(summaries).to_csv(OUT/'resumen.csv',index=False)
    pd.DataFrame(classrows).to_csv(OUT/'iou_dice_por_clase.csv',index=False)
    worst=min(cms,key=lambda c:metrics(cms[c])[0]['miou'])
    cm=cms[worst].astype(float)
    cm=cm/np.maximum(cm.sum(axis=1,keepdims=True),1)
    fig,ax=plt.subplots(figsize=(10,8));im=ax.imshow(cm,cmap='Blues',vmin=0,vmax=1)
    ax.set_xticks(range(NCLASS),NAMES,rotation=90)
    ax.set_yticks(range(NCLASS),NAMES)
    ax.set_xlabel('Prediccion');ax.set_ylabel('Real')
    ax.set_title('Confusion normalizada: '+worst)
    fig.colorbar(im,ax=ax);fig.tight_layout()
    fig.savefig(OUT/'confusion_peor_luz.png');plt.close(fig)
    print('Listo. Resultados:',OUT.resolve())

if __name__=='__main__':
    main()
