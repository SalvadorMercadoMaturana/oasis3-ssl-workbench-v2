# Guía rápida del código: ¿dónde está cada cosa?

Para responder en un minuto una pregunta sobre el repositorio. La explicación con figuras
(~30 minutos de lectura) está en [`guia_repositorio.pdf`](guia_repositorio.pdf)
(fuente: `guia_repositorio.tex`). El recorrido paso a paso es [`PIPELINE.md`](PIPELINE.md).

## La pregunta del proyecto, en una línea

¿Un encoder entrenado **sin etiquetas** (SSL) sobre la MRI aprende algo que separe Alzheimer
(AD) de sanos (HC) **más allá de la edad**? Se entrena el encoder sin etiquetas, se congela, y
una regresión logística (la *sonda*) mide cuánto AD/HC hay en sus embeddings.

**Respuesta (prueba final, 2026-11-25):** el SSL aporta poco. En el test más grande (880
sujetos) sólo BYOL supera con certeza al encoder sin SSL: +0,031 de AUROC emparejado por edad
(IC 95 % [+0,004; +0,058]), bajo la meta de +0,05. Ninguno supera con certeza al supervisado
ni llega al volumen del hipocampo, y 200 épocas rinden lo mismo que 50.

**¿Es normal?** Sí. La literatura encuentra lo mismo: con 32 131 sujetos de preentrenamiento, los
volúmenes de FreeSurfer superan a todo SSL genérico (Reynolds et al. 2026, arXiv 2601.16467), y en
OASIS-3 el SSL queda cerca del supervisado sin superarlo (Fedorov et al. 2024). Los resultados
positivos usan edad o medidas de FreeSurfer en el preentrenamiento, o tests muy chicos. Detalle y
referencias: sección 10 de `docs/guia_repositorio.pdf`.

## El camino de los datos

```text
MRI T1 en MNI 2 mm (LMDB)  ->  2 cubos 32³ de hipocampo  ->  encoder ConvNeXt-T 3D  ->  vector 768
     data/dementia/             data/roi3d/hippo_s32          entrenado con SSL           sonda AD/HC
```

| Pregunta | Respuesta corta | Dónde |
|---|---|---|
| ¿De dónde salen las imágenes? | OASIS3, T1 registradas a MNI 2 mm, volumen 97×115×97, en un LMDB; una fila por sesión en el CSV. Nunca entran a Git. | `data/dementia/mni-dataset.{csv,lmdb}`, rutas en `src/t5_ssl/data/paths.py` |
| ¿Cómo se normaliza la intensidad? | Percentiles 1–99 de los vóxeles no nulos → [0, 1]; fondo = 0. | `normalize_volume` en `src/t5_ssl/data/normalization.py` |
| ¿Qué ve la red? | Dos cubos de 32³ vóxeles (64 mm) centrados en el centroide medio de cada hipocampo; el derecho espejado; entrada = 2 canales × 32³. El caché guarda 38³ para recortar y girar. | `build_cache` en `src/t5_ssl/data/cubes.py`; `scripts/1_data/build_roi_caches.py`, `extend_roi_caches.py` |
| ¿Dónde están los cubos ya cortados? | `data/roi3d/hippo_s32.npy` (float16, una fila por sesión) + `.json` (índice y posición de cada cubo). | `recipes.ROIS["32"]` |
| ¿Cómo se cargan? | `ROI3DDataModule`: lee el manifiesto del split (`src/t5_ssl/data/splits.py`); en entrenamiento, una sesión al azar por sujeto y época. | `src/t5_ssl/data/roi3d.py` |

## Splits (quién entrena, quién tiene etiqueta, quién es test)

| Pregunta | Respuesta corta | Dónde |
|---|---|---|
| ¿Qué es un split? | Un `manifest.csv`: una fila por sesión con `split` (train/val/test), `labeled` (1 = la sonda puede usar su etiqueta) y `primary` (la sesión evaluada). Siempre por **sujeto**: un sujeto nunca está en dos particiones. | `campaign_ssl3d_runpod/split_*/manifest.csv` |
| ¿Cuál es el split principal? | `split_deploy`: test de 178 sujetos con la prevalencia y edades reales (41 AD + 137 HC); sonda con 147 AD + 147 HC emparejados por edad; 743 sujetos para SSL. | `scripts/2_splits/make_split_deploy.py` |
| ¿Y la validación más precisa? | `split_outer5`: 5 pliegues externos, cada sujeto AD/HC es test una vez (880 sujetos, 203 AD). Pliegue 0 = `split_deploy`. | `scripts/2_splits/make_split_outer.py` |
| ¿Y el test más grande en un solo split? | `split_test40`: el mismo diseño con 81 AD + 270 HC de test (351). | `make_split_deploy.py --test-ad 81` |
| ¿El SSL ve etiquetas o el test? | No. El SSL entrena con `split=train` sin leer `group`; val y test no los ve nunca. Las etiquetas sólo entran a la sonda. | `t5_ssl.train`, `ROI3DDataModule` |
| ¿Por qué emparejar por edad? | En la población real la edad sola da AUROC 0,75 (los AD son mayores). La sonda se entrena con AD y HC de la misma edad para que no aprenda "edad". | `docs/informe_senal_compartida.pdf` |

## Arquitectura

| Pregunta | Respuesta corta | Dónde |
|---|---|---|
| ¿Qué encoder se usa? | ConvNeXt-Tiny de ImageNet-1k (torchvision) **inflado a 3D**: cada filtro 2D k×k se repite k veces en profundidad y se divide por k. Stem 4³ paso 4, 4 etapas (96, 192, 384, 768 canales; 3-3-9-3 bloques), promedio global → **vector de 768**. 31 M parámetros. El mismo para los 4 métodos. | `ConvNeXt3DBackbone` en `src/t5_ssl/models/backbones/convnext3d.py`, `inflate3d.py` |
| ¿Dónde se elige? | `--backbone convnext_tiny` → `recipes.BACKBONES` → `build_backbone`. Hay otros (ResNet-18 3D, ViT-S 3D, MedicalNet, 2D por cortes) que se probaron y quedaron atrás. | `src/t5_ssl/recipes.py`, `src/t5_ssl/models/backbones/factory.py` |
| ¿Cabezas (proyector, predictor)? | MLP con BN; DINOv2 con prototipos coseno. | `src/t5_ssl/models/heads/projector.py`, `dino_head.py` |
| ¿Cada método? | Un `LightningModule` por método sobre `SSLLightningModule`. | `src/t5_ssl/models/{vicreg,byol,dinov2,pretext}_module.py`, `ssl_module.py` |
| ¿Las pérdidas? | VICReg, BYOL, DINOv2 en `losses/`; la rotación usa entropía cruzada dentro de su módulo. | `src/t5_ssl/losses/` |

## Los 4 métodos tal como quedaron (recetas finales)

Todos: ConvNeXt-T 3D, entrada 2×32³, AdamW (lr 1e-4, warmup = épocas/5, coseno), bf16,
50 épocas (200 en la prueba final).

| Método | `--variant` | `--aug-recipe` | Batch | Lo esencial |
|---|---|---|---|---|
| VICReg | `campaign_augval` | `geo` | 16 | Proyector 768→2048→2048→2048; pérdida 25·invarianza + 25·varianza + 1·covarianza. |
| BYOL | `wide_dproj0.1` | `noise` | 16 | Rama online (proyector 4096, dropout 0,1, predictor 4096) predice la rama objetivo (media móvil EMA 0,996); pérdida coseno. |
| DINOv2 | `b64_k256` | `elastic_tio_gpu` | 64 | Alumno/profesor (EMA 0,99), 256 prototipos, Sinkhorn-Knopp, KoLeo; temperatura del profesor 0,01; sin iBOT (la CNN no tiene parches). |
| Rotación (pretexto) | `rot24_h2048` | `geo` | 16 | La vista se gira con una de las 24 rotaciones del cubo; la red predice cuál (cabeza 768→2048→24). |

## Augmentations (vistas)

| Pregunta | Respuesta corta | Dónde |
|---|---|---|
| ¿Qué recetas hay? | `recipes.AUG_RECIPES`: cada receta fija todos los campos de las vistas. | `src/t5_ssl/recipes.py` |
| `geo` | Recorte al azar de 32–35 vóxeles (de los 38 del caché) llevado a 32, giro ±5° con relleno de borde, intercambio izquierda/derecha (p 0,5). | `ROIView3DTransform` en `src/t5_ssl/data/views3d.py` |
| `noise` | Cubo central + ruido gaussiano de TorchIO (σ ≤ 0,22) + intercambio izq./der. | idem + `src/t5_ssl/data/torchio_artifacts.py` |
| `elastic_tio_gpu` | Deformación elástica de TorchIO (7³ puntos de control, ≤ 1,95 mm) calculada en la GPU. | `src/t5_ssl/data/gpu_augment.py` |
| ¿Por qué esas intensidades? | Calibradas para el mismo error (RMSE 0,080 contra el cubo limpio). | `campaign_roi3d/calibration_s32.json` |
| ¿Cómo se ven? | `campaign_ssl3d_runpod/figures/vistas_recetas.png`. | `scripts/5_reports/plot_views.py` |

## Entrenamiento

| Pregunta | Respuesta corta | Dónde |
|---|---|---|
| ¿Cómo entreno un modelo? | `python train.py --model byol --variant wide_dproj0.1 --aug-recipe noise --backbone convnext_tiny --roi 32 --epochs 50 --seed 1 --set data.manifest_path=campaign_ssl3d_runpod/split_deploy/manifest.csv` | `train.py` (raíz) |
| ¿Qué pasa adentro? | flags → `recipes.overrides` → configuración Hydra (`configs/train.yaml`) → `t5_ssl.train`: datos → encoder → módulo → `Trainer.fit` → evaluación → `result.json`. | `src/t5_ssl/train.py` |
| ¿Ver la configuración sin entrenar? | `python train.py --model byol --dry-run` | |
| ¿"Sin SSL"? | El mismo encoder ImageNet inflado, **congelado, sin entrenar**, con la misma sonda: `train.py --init-only`. | |
| ¿Supervisado? | El mismo encoder + capa lineal entrenados de punta a punta con las etiquetas (BCE balanceada, época elegida en val). | `scripts/3_train/train_supervised.py` |
| ¿En GPU? | RunPod: `cloud/runpod_pod.py` (crear/terminar), `cloud/queue_runner.py` (cola de trabajos). | `cloud/` |
| ¿Pesos guardados? | `--export-encoder` → `encoder.pt` (encoder evaluado, fp16); `--export-encoders` → `encoders.pt` (backbone + profesor/objetivo, fp32). | `<out-root>/<tag>/<corrida>/` |

## Evaluación (protocolo v2)

| Pregunta | Respuesta corta | Dónde |
|---|---|---|
| ¿Cómo se mide? | Encoder congelado → embedding del cubo central limpio de la sesión evaluada → estandarizar → regresión logística balanceada (C por log-loss en 3 pliegues internos), entrenada sólo con los sujetos etiquetados emparejados por edad. | `src/t5_ssl/evaluation/protocol_v2.py`, `run_scoring.py`, `embeddings.py` |
| CV | 5×5 repetida; `cv_rep` puntúa también a los sujetos sólo-SSL (población real), `cv_matched` sólo a los emparejados. | `protocol_v2.py` |
| Test | La sonda ajustada en todos los etiquetados puntúa el test una vez: AUROC, AUPR, F1-macro, sensibilidad, especificidad; y el **AUROC emparejado por edad** (cada AD con hasta 2 HC a ≤ 2,5 años), la métrica principal. | `protocol_v2.py`, `metrics.py` |
| ¿Contra qué se compara? | Sin SSL, supervisado (media de 3 semillas), volumen hipocampal (FreeSurfer, misma sonda). Δ con bootstrap pareado por sujetos. | `scripts/5_reports/report_epochs200_splits.py` |
| ¿Evaluar durante el entrenamiento? | `--probe-every 50` → `probe_epoch050.json`, ... | `src/t5_ssl/callbacks/periodic_probe.py` |

## Resultados y reportes

| Pregunta | Dónde |
|---|---|
| Prueba final (200 épocas, 3 splits): splits, curvas, métricas | `campaign_ssl3d_runpod/epochs200/final/` (`REPORT.md`, `splits.png`, `curves.png`, `deltas.png`; sólo la métrica principal: `curves_emparejado.png`, `deltas_emparejado.png`) |
| Pesos de los encoders finales | `campaign_ssl3d_runpod/epochs200/runs/<tag>/<corrida>/encoder.pt` (+ `encoders.pt`); tags `ep200_f0w`, `ep200_f1`…`f4`, `ep200_t40` |
| Qué produjo cada carpeta de resultados | [`CAMPANAS.md`](CAMPANAS.md) |
| Estilo común de las figuras | `src/t5_ssl/reporting.py` |
| Scripts de cada etapa | [`../scripts/README.md`](../scripts/README.md); los de campañas viejas en `scripts/legacy/` |
| Modelo desplegable P(AD) | `deploy/ad_mri_v2/` (`MODEL_CARD.md`), `scripts/6_deploy/predict_ad.py` |
| Dónde quedó cada archivo tras las reorganizaciones | [`MAPA_DEL_CODIGO.md`](MAPA_DEL_CODIGO.md) |
