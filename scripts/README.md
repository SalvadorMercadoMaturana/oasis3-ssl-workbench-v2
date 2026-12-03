# Scripts, por etapa del pipeline

Se ejecutan desde la raíz del repositorio (`python scripts/<etapa>/<script>.py ...`); cada
uno trae su uso en el docstring de arriba (`python scripts/<etapa>/<script>.py --help`
cuando tiene argumentos). El recorrido completo está en
[`docs/PIPELINE.md`](../docs/PIPELINE.md); el mapa de dónde está cada cosa, en
[`docs/mapa_repositorio.pdf`](../docs/mapa_repositorio.tex). Los scripts de una carpeta sólo
importan a sus vecinos de la misma carpeta o al paquete `t5_ssl` (lo comprueba
`tests/test_scripts_layout.py`).

## `1_data/`: cubos de la región de interés

| Script | Qué hace |
|---|---|
| `build_roi_caches.py` | Construye caches de cubos (`hippo_s64`, `multi3_s32`, `atrophy5_s32`, ...) en `data/roi3d/`. |
| `extend_roi_caches.py` | Añade sesiones a un cache con sus mismas posiciones de cubo, o crea el de otra cohorte (`--into adni_`). |
| `audit_oasis3_labels.py` | Disponibilidad de etiquetas y desbalance demográfico de OASIS3. |
| `build_brain2d_cache.py` | Cerebro completo para la ingesta 2D multiplano (`data/brain2d/brain_mni2`): caja mínima del tejido, z-score sobre el tejido. |
| `build_hemibrain_cache.py` | Cerebro completo en el formato de los cubos: un hemisferio por canal, 48³ (`data/roi3d/hemibrain_s48`, `--roi hemibrain48`). |
| `qc_hippo_cubes.py` | QC de la ingesta: ¿cada cubo muestra su hipocampo? Con el aseg propio, fracción del hipocampo dentro del cubo y desplazamiento del centroide; sin él, correlación con el cubo mediano; cerebro vs cerebro medio; caché = LMDB. PNG de las sesiones marcadas. |
| `build_brats_cache.py` | BraTS 2020 (369 gliomas, copia pública de Kaggle en `data/brats2020/brats20.zip`): T1 a 2 mm y RAS como OASIS-3, conteos de las etiquetas del tumor y pares de cubos `[izquierdo, espejo derecho]` en una grilla de 18 posiciones de todo el cerebro (`data/roi3d/brats_grid_s32`, `data/brats2020/pairs.csv`). Lo usa la parte BraTS de la pauta T4 (`split_simple40/t4_brats.py`). |
| `build_brats_hemi_cache.py` | BraTS 2020 como cerebro entero en el formato hemibrain48 (2026-12-02): T1, T1ce, T2 y FLAIR, cada una normalizada aparte y partida en `[hemisferio izquierdo, derecho espejado]` = 8 canales a 48³ (`data/roi3d/brats_hemi_s48`, `--roi brats_hemi48`): los 369 sujetos de training y los 125 de validation; más la fracción de tumor de cada vóxel (`data/brats2020/tumor_hemi_s48`). Lo usa la campaña SSL de BraTS (`campaign_ssl3d_runpod/brats_ssl`). |
| `build_wholebrain_ssl_cache.py` | Base SSL expandida (pauta T4: «subdividir en subcúbicos»): para cada sesión de entrenamiento de un manifiesto, los pares de cubos de una grilla de todo el cerebro (19 posiciones en OASIS-3), más el T1 de los 125 sujetos de *validación* de BraTS 2020 (sin segmentación, nunca evaluados), con el mismo preprocesamiento y `extract` 38 (`data/roi3d/wbssl40_s32`). Se activa con `++data.ssl_extra_cache=...`: solo cambia los ítems del entrenamiento SSL (cubo al azar entre el hipocampal y los de la grilla; los sujetos de BraTS como ítems extra); sondas, validación y monitor siguen con `data.cache_path`. |

## `2_splits/`: manifiestos de split (`campaign_ssl3d_runpod/split_*/`)

Las piezas comunes (asignación por mayor resto, terciles de edad y de volumen
hipocampal, sorteo estratificado, `write_split` con el manifiesto, la tabla `SPLIT.md` y los
controles de fuga) viven en `src/t5_ssl/data/splits.py`; ningún script importa a otro.

| Script | Qué hace |
|---|---|
| `make_split_361_63_84.py` | 361 / 63 / 84 sujetos estratificados por diagnóstico y edad. |
| `make_split_imbalanced.py` | Test 1:6 AD:HC y split emparejado por edad 55/45 (sobre el 361). |
| `make_split_deploy.py` | **Split actual**: test representativo, train/val emparejados por edad, sólo-SSL, ADNI externo. `--test-ad 81` da `split_test40` (test de 351 sujetos). |
| `make_split_outer.py` | Validación cruzada externa de 5 pliegues (fold 0 = `split_deploy`). |
| `make_split_extra_ssl.py` | Los 5 pliegues más todos los escaneos de ADNI, BRAINLAT y LIFESPAN como datos SSL sin etiqueta. |
| `make_split_qc.py` | Los 5 pliegues (`split_qc/fold<k>`) sin las 35 sesiones mal registradas que encontró `qc_hippo_cubes.py` (sin aseg y cubo con correlación < 0,85); test unido 858 (2026-11-26). |
| `make_split_simple.py` | **Split simple** (`split_simple`, 2026-11-27), como el 361/63/84: train/val etiquetados balanceados 1:1 AD:HC sin emparejar por edad (HC al azar por tercil de edad), test representativo desbalanceado (el del pliegue 0 de `split_qc`), train con todas sus sesiones para el SSL y el probe sobre la sesión primaria (`data.probe_primary_only=true`). `--test-ad 80 --out campaign_ssl3d_runpod/split_simple40` (`split_simple40`): test representativo propio más grande (80 AD + HC a la prevalencia de la cohorte) y CV 1:1 con el resto, ambos sorteados por tercil de edad × tercil de volumen hipocampal dentro de cada clase. |
| `make_split_brats.py` | Split de BraTS 2020 como `split_simple40` (2026-12-02): grado LGG (positivo) vs HGG, test con el 40 % de cada grado a la prevalencia de la cohorte (30 + 117), CV balanceada 46 + 46 (val 12 + 12), HGG sobrantes y los 125 sujetos de validation como solo-SSL; cada sorteo reparte por institución y volumen tumoral. Escribe el manifest, `subjects.csv` y el CSV clínico `data/brats2020/clinical_ssl.csv` (`study_name=BRATS`). |
| `make_split_qc_balanced.py` | `split_qc` con el pool del SSL balanceado por diagnóstico (`split_qc_bal/fold<k>`): los HC solo-SSL sobrantes llevan `ssl_skip=1` (fuera del entrenamiento SSL, dentro del pool de evaluación), como la composición del informe preliminar (2026-11-27). |

## `3_train/`: lo que acompaña a `train.py`

| Script | Qué hace |
|---|---|
| `train_supervised.py` | Baseline totalmente supervisado: el mismo encoder entrenado de punta a punta con las etiquetas. `--init-encoder` lo convierte en fine-tuning desde el `encoder.pt` de una corrida SSL; `--label-fractions` entrena un modelo por fracción de etiquetas (`protocol_v2.label_subset`, mismos sujetos que la sonda congelada) y los puntúa en el test. |
| `jobs_finetune.py` | Líneas de la campaña de fine-tuning y presupuestos de etiquetas (2026-12-03, `split_simple40`): SSL desde cero (`S_*`), fine-tuning de los 4 SSL (`F_*`) y de los SSL desde cero (`G_*`), supervisado desde cero (`R_sup`) y presupuestos 10/20/30/50/100 % (`B_*`). |
| `jobs_outer5.py` | Genera las líneas de trabajo de la campaña outer5 para `cloud/queue_runner.py`. |
| `jobs_ingest.py` | Líneas de trabajo del tuning de ingesta y backbone (2026-11-22): inicio congelado, los 4 métodos y el supervisado sobre cada forma de pasar el ROI al encoder (`--epochs`, `--tag`, `--extra` para otras campañas con las mismas recetas). |
| `bench_augment_cost.py` | Costo de CPU de las vistas de entrenamiento por receta y ROI. |

El entrenamiento SSL en sí es `train.py` (raíz); en GPU, `cloud/`.

## `4_evaluate/`: re-evaluar y comparar corridas ya entrenadas

| Script | Qué hace |
|---|---|
| `reeval_deploy.py` | Re-puntúa corridas de `split_deploy` con el protocolo v2 (`protocol_v2.json`). |
| `embed_all.py` | Embebe en CPU todas las sesiones de un caché de cubos (OASIS-3 + ADNI, BRAINLAT, LIFESPAN) con encoders congelados: `encoder.pt` exportados (con la cabeza y la calibración si es supervisado), `init:` (sin SSL) o `random:` (control). Lo usan los análisis de la pauta T4 (`split_simple40/t4_eval.py`). |
| `reeval_brain2d.py` | Re-puntúa corridas multiplano (`--roi brain2d`, con `encoder.pt`) con otro conjunto de cortes en el probe (`multislice_<nombre>.json`). |
| `compare_runs.py` | Comparaciones entre grupos de corridas con bootstrap pareado. |
| `label_budget_probes.py` | Presupuestos de etiquetas de la sonda congelada (CPU): 10/20/30/50/100 % de los 240 sujetos etiquetados de la CV, 10 sorteos por encoder (`emb_all/<nombre>.npz`), test de `split_simple40` → `label_budget_probes.json`. |
| `low_label_finetune.py` | Pocas etiquetas con fine-tuning (LP-FT) desde el `encoder.pt` de una corrida: n AD + n HC del pool, mismos sorteos que el probe congelado, BN con sus estadísticas; AUROC en el test (representativo, emparejado, por pares de edad). |
| `analyze_cv_vs_test.py` | Por qué el test superaba a la CV en `split_deploy`. |
| `tune_probe.py` | Variantes del probe lineal sobre la CV representativa (sólo CPU). |
| `trivial_baselines.py` | Líneas base sin aprendizaje de representación (estadísticas de intensidad del cubo, volúmenes FreeSurfer, ConvNeXt-T aleatorio, ImageNet recalculado) con el protocolo v2 en los 5 pliegues externos. |

La evaluación de cada corrida ocurre dentro de `train.py` (`src/t5_ssl/evaluation/`).

## `5_reports/`: tablas, figuras e informes

Sólo las campañas con el protocolo v2 (desde 2026-11-07). Las de octubre (protocolo v1) se
archivaron en `legacy/` el 2026-11-25. El estilo común de las figuras es `t5_ssl.reporting`.

| Script | Campaña (en `campaign_ssl3d_runpod/`) |
|---|---|
| `render_md_tables.py` | Convierte las tablas de un `.md` en PNG (lo llaman los demás). |
| `report_v2fix.py` | `v2fix/`: protocolo v2 y BYOL con cabezas BN (lo importan los demás `report_*`). |
| `report_dino_fix.py` | `dino_fix/`: por qué DINOv2 rendía menos. |
| `report_top3.py` | `top3/`: los tres mejores de cada método. |
| `report_outer5.py` | `outer5/`: validación externa de 5 pliegues. |
| `present_final.py` | Figuras finales → `docs/figures_final/`. |
| `report_shared_signal.py` | `outer5/baselines/`: por qué sin SSL y el supervisado siguen a los SSL → `docs/informe_senal_compartida.pdf`. |
| `report_ingest.py` | `ingest/`: tuning de ingesta y backbone. |
| `report_brain2d.py` | `brain2d/`: cerebro completo en 3 planos 2D (descartado). |
| `report_epochs.py`, `plot_epochs200.py` | `epochs200/`: los 4 métodos a 200 épocas, evaluados cada 50 (pliegue 0, sin pesos). |
| `report_epochs200_splits.py` | **Prueba final** `epochs200/final/`: 200 épocas en tres splits (simple, test 40 %, 5 tests unidos): splits, curvas, métricas y Δ con IC. |
| `plot_cube_inflation.py`, `plot_cube_faces.py`, `plot_views.py` | Figuras explicativas: el cubo de entrada, la inflación 2D → 3D del ConvNeXt-T y las vistas de entrenamiento de cada receta final. |
| `plot_dinov2_cube.py` | Figura explicativa `docs/figures_poster/dinov2_cubo_paso_a_paso.png`: un cubo de hipocampo paso a paso en DINOv2 (`A_geoph_s1`): RM → caché 2 × 38³, las dos vistas `geo_photo` con los sorteos reales (verifica que coinciden con `transform(cube)`), la arquitectura ConvNeXt-T 3D con el tensor real tras cada grupo de capas (stem, etapas, bajadas, promedio), un bloque ConvNeXt por dentro, el 768-d, el esquema de la cabeza y la pérdida, y la sonda logística real de la corrida (reajustada como protocolo v2 y verificada contra `protocol_v2_rep.json`, con sus pesos, el plan de CV 5 × 5 y las P(AD) fuera de pliegue y de test). Cubo = 3D, cuadrado = 2D, tira = 1D. Solo CPU. |
| `plot_tsne_methods.py` | t-SNE del espacio latente de cada método (pliegue 0). |
| `plot_el7006_compare.py` | F1-macro en barras, t-SNE y curvas de entrenamiento de las corridas de 200 épocas junto a los resultados del informe EL7006 (recortadas del PDF con `--pdf`; salida local en `epochs200/final/el7006/`). |
| `report_medicalnet.py` | `medicalnet/`: pesos médicos 3D nativos (MedicalNet-10, SFCN de edad cerebral, 3D-Neuro-SimCLR) frente a ConvNeXt-T ImageNet, los 4 métodos a 50 épocas sobre `split_qc` (test unido 858, emparejado por edad). |
| `plot_final_project.py` | Figuras finales del proyecto (`docs/figures_final/final_*.png`): split de `split_simple40` con los dos entrenamientos SSL (original y base expandida), métricas AD vs HC y externas (ADNI, BrainLat, BraTS) de ambos, curvas SSL con la sonda a las épocas 0/50/100 y la grilla de checkpoints; escribe `split_simple40/CHECKPOINTS.md` y `checkpoints.json` (rutas, tamaño, SHA-256). |
| `plot_poster_oasis.py` | Figuras del póster A0 `docs/poster_oasis.tex` (`docs/figures_poster/`, a tamaño de impresión): cubos de hipocampo sobre la RM, vistas `geo_photo`, curvas de entrenamiento de los 4 SSL (pérdida de entrenamiento y validación por época, de cada `metrics.csv`), métricas AD vs HC (CV y test), ADNI y BrainLat con la sonda de OASIS-3, t-SNE por diagnóstico y cohorte, y franja de oclusión. Requiere los mapas de `t4_occlusion.py` (incluido `A_geoph_s1`). Compilar el póster con `pdflatex` dos veces desde `docs/`. |
| `plot_split_simple40.py` | Figura del split del campeón final (`docs/figures_final/split_simple40.png`): una barra de bloques de sujetos disjuntos (test, pool de CV, val, train etiquetado, sólo-SSL, fuera del SSL) y qué bloques usa cada paso (SSL, sonda final, CV, test). Sólo conteos y edades agregadas. |
| `plot_epochs200_metrics.py` | AUROC, AUPR y F1-macro de la prueba final a 200 épocas (test real, test emparejado por edad, CV real y CV emparejado) en barras junto a sin SSL y supervisado, más las Δ de test con IC 95 % (`epochs200/final/metricas/`). |

## `6_deploy/`: el modelo desplegable

| Script | Qué hace |
|---|---|
| `build_deploy_model.py` | Selecciona, ajusta y valida el modelo AD-vs-HC (→ `deploy/ad_mri_v2/`). |
| `predict_ad.py` | P(AD) para MRIs nuevas con un modelo de `deploy/`. |

## `legacy/`: campañas anteriores

Las anteriores a `train.py` y los reportes de octubre (protocolo v1). Archivadas sin borrar nada; ver [`legacy/README.md`](legacy/README.md).

## `verify_local.sh`

Lint, tests, descubrimiento del dataset y una lectura del LMDB (no entrena nada).
