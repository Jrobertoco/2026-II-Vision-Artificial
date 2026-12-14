from importlib.metadata import files
from pathlib import Path
import csv, time, platform, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2, yaml, ultralytics, torch
from ultralytics import YOLO
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch

BASE = Path(r'C:\Users\Roberto.Cardenas\OneDrive - AUO Mobility Solutions Corporation\Documents\MCD')
SESION = BASE / 'vision' / 'Sesion 8'
DATA = SESION / 'african-wildlife.yaml'
RUNS = BASE / 'runs' / 'detect' / 'resultados_actividad8'
OUT = SESION / 'evaluacion_actividad8'
MODELOS = ('yolov8n', 'yolo11n', 'yolo26n')
IMGSZ, BATCH, DEVICE, SEED = 320, 16, 'cpu', 0
N_BENCH, WARMUP, IOU_TP = 227, 10, 0.50
CONF_MIN, CONF_MAX = 0.01, 0.95
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.025), 3)
MAX_EJEMPLOS = 8
EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def config_dataset():
    if not DATA.is_file():
        raise FileNotFoundError(f'No existe YAML: {DATA}')
    cfg = yaml.safe_load(DATA.read_text(encoding='utf-8'))
    root = Path(cfg.get('path', DATA.parent))
    if not root.is_absolute(): root = (DATA.parent / root).resolve()
    if 'test' not in cfg:
        raise ValueError('El YAML no define test. Crea una particion test independiente y agrega test: images/test; no uses val como test.')
    def imagenes(split):
        item = cfg[split]
        if isinstance(item, list): raise ValueError(f'{split}: usa una sola carpeta para este script')
        path = Path(item)
        if not path.is_absolute(): path = root / path
        if not path.is_dir(): raise FileNotFoundError(f'No existe {split}: {path}')
        files = sorted(x for x in path.rglob('*') if x.suffix.lower() in EXTS)
        if not files: raise ValueError(f'No hay imagenes en {path}')
        return path, files
    valdir, valfiles = imagenes('val')
    testdir, testfiles = imagenes('test')
    # Detectar solapamiento de archivos, incluso si existen copias con nombres iguales.
    if set(x.name for x in valfiles) & set(x.name for x in testfiles):
        raise ValueError('Hay nombres de imagen repetidos entre val y test. Verifica que los splits sean independientes.')
    names = cfg.get('names', {})
    if isinstance(names, list): names = dict(enumerate(names))
    names = {int(k): str(v) for k,v in names.items()}
    if len(names) != 4: raise ValueError('Se esperaban cuatro especies en el YAML')
    return names, valdir, valfiles, testdir, testfiles


def etiqueta_de_imagen(img):
    parts = list(img.parts)
    indexes = [i for i, p in enumerate(parts) if p == 'images']
    if not indexes: raise ValueError(f'No hay componente images en {img}')
    i = indexes[-1]
    parts[i] = 'labels'
    return Path(*parts).with_suffix('.txt')


def ground_truth(img, shape):
    h, w = shape[:2]
    label = etiqueta_de_imagen(img)
    if not label.exists():
        raise FileNotFoundError(f'Etiqueta ausente: {label}. Si es imagen de fondo, crea un TXT vacio.')
    rows = []
    for line in label.read_text(encoding='utf-8').splitlines():
        vals = [float(x) for x in line.split()]
        if len(vals) != 5: raise ValueError(f'Formato YOLO incorrecto en {label}: {line}')
        c,x,y,bw,bh = vals
        rows.append((int(c), np.array([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h], dtype=float)))
    return rows


def iou(a,b):
    x1,y1 = np.maximum(a[:2],b[:2]); x2,y2 = np.minimum(a[2:],b[2:])
    inter = max(0,x2-x1)*max(0,y2-y1)
    aa = max(0,a[2]-a[0])*max(0,a[3]-a[1]); bb=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/(aa+bb-inter+1e-9)


def predecir(model, files):
    """Una sola pasada por split, conf baja para barrer umbrales despues."""
    datos=[]
    for img in files:
        r=model.predict(source=str(img), imgsz=IMGSZ, device=DEVICE, conf=CONF_MIN, iou=0.7, verbose=False)[0]
        pred=[]
        if r.boxes is not None:
            for box,cl,co in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.cls.cpu().numpy(),r.boxes.conf.cpu().numpy()):
                pred.append((int(cl),float(co),box.astype(float)))
        gt=ground_truth(img,r.orig_shape)
        datos.append((img,gt,pred))
    return datos


def contar(datos, conf, guardar=None, modelo=None, names=None):
    """
    Emparejamiento greedy 1:1 por clase con IoU >= 0.50.
    Calcula TP, FP, FN, Precision, Recall y F1.
    """

    tp = 0
    fp = 0
    fn = 0

    ejemplos = {
        "FP": 0,
        "FN": 0,
        "LOCALIZACION": 0
    }

    for img, gt, pred0 in datos:

        pred = sorted(
            [p for p in pred0 if p[1] >= conf],
            key=lambda z: -z[1]
        )

        matched = set()
        eventos = []

        # Evaluar predicciones
        for c, score, box in pred:

            candidates = [
                (iou(box, gbox), j)
                for j, (gc, gbox) in enumerate(gt)
                if gc == c and j not in matched
            ]

            best = max(
                candidates,
                default=(0, -1)
            )

            if best[0] >= IOU_TP:

                tp += 1
                matched.add(best[1])

            else:

                fp += 1

                overlaps = [
                    (iou(box, gbox), gc)
                    for gc, gbox in gt
                ]

                overlap = max(
                    overlaps,
                    default=(0, -1)
                )

                tipo = (
                    "LOCALIZACION"
                    if overlap[1] == c
                    and 0.10 <= overlap[0] < IOU_TP
                    else "FP"
                )

                nombre_clase = (
                    names.get(c, f"Clase {c}")
                    if names is not None
                    else f"Clase {c}"
                )

                eventos.append((
                    tipo,
                    box,
                    f"{nombre_clase} {score:.2f} "
                    f"IoU {overlap[0]:.2f}"
                ))

        # Evaluar falsos negativos
        for j, (c, box) in enumerate(gt):

            if j not in matched:

                fn += 1

                nombre_clase = (
                    names.get(c, f"Clase {c}")
                    if names is not None
                    else f"Clase {c}"
                )

                eventos.append((
                    "FN",
                    box,
                    nombre_clase
                ))

        # Guardar ejemplos visuales
        if guardar is not None:

            seleccion = [
                e for e in eventos
                if ejemplos[e[0]] < MAX_EJEMPLOS
            ]

            if seleccion:

                frame = cv2.imread(str(img))

                if frame is None:
                    continue

                # Dibujar cajas reales
                for c, box in gt:

                    x1, y1, x2, y2 = map(int, box)

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 170, 0),
                        1
                    )

                # Dibujar errores
                for tipo, box, texto in seleccion:

                    x1, y1, x2, y2 = map(int, box)

                    color = (
                        (0, 140, 255)
                        if tipo == "FN"
                        else (0, 0, 255)
                    )

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2
                    )

                    cv2.putText(
                        frame,
                        tipo + " " + texto,
                        (max(0, x1), max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        color,
                        1
                    )

                    carpeta = guardar / tipo

                    carpeta.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    cv2.imwrite(
                        str(
                            carpeta /
                            f"{modelo}_{ejemplos[tipo]:02d}_{img.stem}.jpg"
                        ),
                        frame
                    )

                    ejemplos[tipo] += 1

    # Calcular metricas
    precision = tp / (tp + fp) if tp + fp else 0.0

    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }




def elegir_umbral(datos, names):

    rows = []

    for t in THRESHOLDS:

        resultado = contar(
            datos,
            float(t),
            names=names
        )

        rows.append({
            "conf": float(t),
            **resultado
        })

    df= pd.DataFrame(rows)

    best = df.sort_values(
        ["F1", "conf"],
        ascending=[False, True]
    ).iloc[0]

    return float(best["conf"]), df


def guardar_plot(path):
    plt.tight_layout();plt.savefig(path,dpi=180,bbox_inches='tight');plt.close()


def validar(model, nombre, split):
    return model.val(data=str(DATA),split=split,imgsz=IMGSZ,batch=BATCH,device=DEVICE,
                     conf=0.001,iou=0.7,plots=True,verbose=False,
                     project=str(OUT/'validaciones'),name=f'{nombre}_{split}',exist_ok=True)


def benchmark(model, files, nombre):
    """227 imagenes reales, con calentamiento; tiempos de pipeline predict reportados por Ultralytics."""
    if len(files) == 0:
         raise ValueError("No hay imagenes para benchmark")

# Seleccionar 227 mediciones
    seleccion = [
    files[i % len(files)]
    for i in range(N_BENCH)
        ]

    print(f"Imagenes unicas: {len(set(seleccion))}")
    print(f"Mediciones totales: {len(seleccion)}")
    for img in seleccion[:WARMUP]:
        model.predict(source=str(img),imgsz=IMGSZ,device=DEVICE,conf=.25,verbose=False)
    rows=[]
    for img in seleccion:
        inicio=time.perf_counter()
        res=model.predict(source=str(img),imgsz=IMGSZ,device=DEVICE,conf=.25,verbose=False)[0]
        wall=(time.perf_counter()-inicio)*1000
        speed=res.speed
        rows.append({'modelo':nombre,'imagen':img.name,'preprocess_ms':speed.get('preprocess',np.nan),
                     'inference_ms':speed.get('inference',np.nan),'postprocess_ms':speed.get('postprocess',np.nan),
                     'total_pipeline_ms':sum(speed.get(k,0) for k in ('preprocess','inference','postprocess')),
                     'wall_ms':wall})
    return pd.DataFrame(rows)


def reporte(resumen,bench,umbrales,graficas,notas):
    pdf=OUT/'reporte_actividad8.pdf'
    doc=SimpleDocTemplate(str(pdf),pagesize=(595,842),rightMargin=42,leftMargin=42,topMargin=42,bottomMargin=42)
    styles=getSampleStyleSheet();story=[]
    story.append(Paragraph('Actividad 8: comparacion YOLOv8n, YOLO11n y YOLO26n',styles['Title']))
    story.append(Paragraph('African Wildlife | Evaluacion en test | CPU | 320 px',styles['Heading2']))
    story.append(Paragraph('Metodologia: pesos best.pt, 30 epocas previas, mismo conjunto de prueba. El umbral F1 se selecciona exclusivamente en validacion. AP/mAP se calcula por Ultralytics con su protocolo de evaluacion; TP/FP/FN ilustrativos se emparejan por clase con IoU >= 0.50.',styles['BodyText']))
    story.append(Spacer(1,12))
    cols=['modelo','Precision','Recall','mAP50','mAP75','mAP50_95','umbral_F1']
    table=[cols]+[[str(row[c]) if c=='modelo' else f'{row[c]:.3f}' for c in cols] for _,row in resumen.iterrows()]
    t=Table(table,repeatRows=1,colWidths=[80,67,67,67,67,72,75]);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.lightgrey),('GRID',(0,0),(-1,-1),.3,colors.grey),('FONTSIZE',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8)]));story.append(t)
    story.append(Spacer(1,12))
    best=resumen.loc[resumen.mAP50_95.idxmax()]
    story.append(Paragraph(f"Mayor mAP50-95 en test: {best['modelo']} ({best['mAP50_95']:.3f}).",styles['BodyText']))
    story.append(Paragraph('Benchmark: 227 imagenes de test, 10 calentamientos, CPU, medicion por imagen. Se reportan estadisticos en benchmark_resumen.csv. Los tiempos wall incluyen sobrecarga de Python y lectura.',styles['BodyText']))
    for text in notas: story.append(Paragraph(text,styles['BodyText']))
    for title,path in graficas:
        if path.is_file():
            story.append(PageBreak());story.append(Paragraph(title,styles['Heading2']))
            from reportlab.lib.utils import ImageReader
            iw,ih=ImageReader(str(path)).getSize(); scale=min(500/iw,620/ih)
            story.append(Image(str(path),width=iw*scale,height=ih*scale))
    story.append(PageBreak());story.append(Paragraph('Limitaciones y fuentes',styles['Heading2']))
    story.append(Paragraph('Una sola semilla no permite estimar variabilidad entre ejecuciones. La comparacion de latencia es especifica de este equipo y entorno. Verificar anotaciones y ejemplos de error antes de concluir. Fuentes: Ultralytics, documentacion de validacion y metricas (docs.ultralytics.com); registros locales de entrenamiento. Reporte generado automaticamente; revisar e incorporar interpretacion cualitativa antes de entregar.',styles['BodyText']))
    doc.build(story)
    return pdf


def main():
    np.random.seed(SEED)
    OUT.mkdir(parents=True,exist_ok=True)
    names,valdir,valfiles,testdir,testfiles=config_dataset()
    print(f"Imagenes disponibles en test: {len(testfiles)}")
    if len(testfiles) < N_BENCH:

     print(
        f"AVISO: Se utilizaran {len(testfiles)} imagenes "
        f"y se repetiran algunas para completar "
        f"{N_BENCH} mediciones."
    )
    print('Test:',len(testfiles),'Val:',len(valfiles))
    registros=[]; aps={}; f1s={}; benchmarks=[]; detalles=[]
    for nombre in MODELOS:
        peso=RUNS/nombre/'weights'/'best.pt'
        if not peso.is_file(): raise FileNotFoundError(f'Faltan pesos: {peso}')
        print('\nEVALUANDO',nombre,flush=True)
        model=YOLO(str(peso))
        # Primero validacion para determinar confianza sin mirar test.
        valpred=predecir(model,valfiles)
        conf,curva=elegir_umbral(valpred,names)
        curva['modelo']=nombre; f1s[nombre]=curva
        print('Confianza optima validacion:',conf)
        # Evaluacion oficial en test, independiente del umbral F1.
        metricas=validar(model,nombre,'test')
        box=metricas.box
        aps[nombre]=np.asarray(box.all_ap,dtype=float)
        ids=np.asarray(box.ap_class_index,dtype=int)
        for j,c in enumerate(ids):
            detalles.append({'modelo':nombre,'clase':names[int(c)],'AP50':float(aps[nombre][j,0]),
                             'AP75':float(aps[nombre][j,5]),'AP50_95':float(aps[nombre][j].mean())})
        testpred=predecir(model,testfiles)
        errores=contar(testpred,conf,OUT/'errores'/nombre,nombre,names)
        registros.append({'modelo':nombre,'Precision':float(box.mp),'Recall':float(box.mr),
                          'mAP50':float(box.map50),'mAP75':float(box.map75),'mAP50_95':float(box.map),
                          'umbral_F1':conf,'TP':errores['TP'],'FP':errores['FP'],'FN':errores['FN'],'F1_operativo':errores['F1']})
        benchmarks.append(benchmark(model,testfiles,nombre))
        print('mAP50-95:',box.map,'mAP75:',box.map75)
    resumen=pd.DataFrame(registros);resumen.to_csv(OUT/'metricas_test.csv',index=False)
    pd.DataFrame(detalles).to_csv(OUT/'ap_por_clase.csv',index=False)
    pd.concat(f1s.values(),ignore_index=True).to_csv(OUT/'umbrales_f1.csv',index=False)
    b=pd.concat(benchmarks,ignore_index=True);b.to_csv(OUT/'benchmark.csv',index=False)
    br=b.groupby('modelo').agg(n=('inference_ms','size'),inferencia_mediana_ms=('inference_ms','median'),
                               inferencia_p95_ms=('inference_ms',lambda x:x.quantile(.95)),
                               pipeline_mediana_ms=('total_pipeline_ms','median'),
                               wall_mediana_ms=('wall_ms','median')).reset_index()
    br.to_csv(OUT/'benchmark_resumen.csv',index=False)
    graficas=[]
    plt.figure(figsize=(8,5))
    for n,a in aps.items():plt.plot(np.arange(.5,1,.05),a.mean(axis=0),marker='o',label=n)
    plt.xlabel('IoU');plt.ylabel('mAP');plt.title('mAP frente a IoU - test');plt.legend();plt.grid(alpha=.3)
    path=OUT/'map_vs_iou.png';guardar_plot(path);graficas.append(('mAP frente a IoU',path))
    apdf=pd.DataFrame(detalles)
    fig,ax=plt.subplots(figsize=(9,5));apdf.pivot(index='clase',columns='modelo',values='AP50_95').plot.bar(ax=ax)
    ax.set_ylabel('AP50-95');ax.set_title('AP por especie - test');ax.tick_params(axis='x',rotation=0)
    path=OUT/'ap_por_clase.png';guardar_plot(path);graficas.append(('AP por especie',path))
    plt.figure(figsize=(8,5))
    for n,df in f1s.items():plt.plot(df.conf,df.F1,label=n)
    plt.xlabel('Confianza');plt.ylabel('F1');plt.title('F1 en validacion');plt.legend();plt.grid(alpha=.3)
    path=OUT/'f1_validacion.png';guardar_plot(path);graficas.append(('F1 en validacion',path))
    plt.figure(figsize=(8,5))
    for _,r in resumen.iterrows():
        lat=br.loc[br.modelo==r.modelo,'inferencia_mediana_ms'].iloc[0]
        plt.scatter(lat,r.mAP50_95,s=100);plt.annotate(r.modelo,(lat,r.mAP50_95),xytext=(5,5),textcoords='offset points')
    plt.xlabel('Latencia mediana de inferencia (ms)');plt.ylabel('mAP50-95 test');plt.title('Precision vs latencia');plt.grid(alpha=.3)
    path=OUT/'precision_vs_latencia.png';guardar_plot(path);graficas.append(('Precision frente a latencia',path))
    fig,ax=plt.subplots(figsize=(9,5));found=False
    for n in MODELOS:
        csvpath=RUNS/n/'results.csv'
        if csvpath.is_file():
            df=pd.read_csv(csvpath);df.columns=df.columns.str.strip()
            key='metrics/mAP50-95(B)'
            if key in df:
                ax.plot(df['epoch']+1,df[key],label=n);found=True
    if found:
        ax.set_xlabel('Epoca');ax.set_ylabel('mAP50-95 validacion');ax.legend();ax.grid(alpha=.3)
        path=OUT/'curvas_entrenamiento.png';guardar_plot(path);graficas.append(('Curvas de entrenamiento',path))
    else: plt.close(fig);print('AVISO: no se encontraron results.csv para graficar entrenamiento')
    notas=[f'Entorno: Python {sys.version.split()[0]}, Ultralytics {ultralytics.__version__}, PyTorch {torch.__version__}, CPU {platform.processor()}.',
           'Matrices de confusion, curvas PR y graficas nativas se encuentran en validaciones/modelo_test.',
           'Los ejemplos FP/FN son una auditoria con IoU 0.50 y confianza optimizada en val; no equivalen al calculo integral de AP.']
    pdf=reporte(resumen,br,f1s,graficas,notas)
    (OUT/'configuracion.txt').write_text('\n'.join(notas+[f'DATA={DATA}',f'RUNS={RUNS}',f'TEST={testdir}',f'N_TEST={len(testfiles)}',f'N_BENCH={N_BENCH}']),encoding='utf-8')
    print('\nLISTO:',OUT,'\nREPORTE:',pdf,'\n',resumen.to_string(index=False))

if __name__=='__main__':
    main()
