# Mapa del código: dónde quedó cada cosa (reorganización del 2026-11-16)

La reorganización movió **sólo código y documentación**; los datos y las carpetas de
resultados (`campaign_*`, `deploy/`, `runs/`, `logs/`, CSV/JSON de la raíz) siguen donde
estaban. Ningún resultado cambió (ver [Cómo se verificó](#cómo-se-verificó)).

## La estructura nueva

```text
oasis3-ssl-workbench/
├── train.py                 entrenar + evaluar un modelo SSL (el punto de entrada de las campañas)
├── src/t5_ssl/              el paquete (pip install -e .)
│   ├── recipes.py           método/variante/vistas/backbone/ROI → overrides de Hydra (sin torch)
│   ├── train.py             el pipeline de entrenamiento, en 9 pasos con nombre
│   ├── data/                un módulo por tema: clínico, splits, LMDB, normalización, cubos, vistas
│   ├── models/              backbones 2D/3D, cabezas, un LightningModule por método
│   ├── losses/              VICReg, BYOL, DINOv2, MAE
│   ├── callbacks/           salud de la representación (2D) y monitor de colapso (3D)
│   ├── evaluation/          NUEVO: embeddings, probes v1 y v2, métricas, identidad, QC de entrada
│   └── utils/               logging, runtime rápido (bf16, compile...), métricas de representación
├── configs/                 configuración Hydra (ver configs/README.md)
├── scripts/                 un subdirectorio por etapa (ver scripts/README.md)
│   ├── 1_data/  2_splits/  3_train/  4_evaluate/  5_reports/  6_deploy/
│   └── legacy/              campañas anteriores a train.py, archivadas (ver su README.md)
├── cloud/                   todo lo que corre en el pod de GPU (RunPod)
├── tests/                   pytest
├── tools/dataset_oasis3/    visualizadores y notebook del dataset (sin cambios)
└── docs/                    PIPELINE.md, CAMPANAS.md, este mapa, informes LaTeX/PDF, historia/
```

## Reorganización del 2026-12-02: `data/` y backbones por tema

`src/t5_ssl/data/` tenía tres módulos que hacían de todo (`roi3d.py` cortaba los cubos, armaba
las vistas y cargaba los datos; `normalize_volume` vivía en el datamodule de NIfTI y
`select_rows` en el de LMDB). Ahora cada tema tiene su archivo, en el orden del pipeline. El
mapa visual está en [`docs/mapa_repositorio.pdf`](mapa_repositorio.tex).

| Qué | Antes | Ahora |
|---|---|---|
| CSV clínico: `clinical_rows`, `SINGLE_SESSION_STUDIES`, regex de sujetos, `session_day`, etiqueta AD/HC por sujeto | `oasis3_lmdb_datamodule.py`, `roi3d.py`, repetido en 3 datamodules | `data/clinical.py` (`subject_groups`, `diagnosis_labels`) |
| Leer/validar un manifiesto (`select_rows`), split aleatorio por estrato | `oasis3_lmdb_datamodule.py` (y una copia en `oasis3_datamodule.py`) | `data/splits.py` (`select_rows`, `random_subject_split`) |
| Piezas para *dibujar* splits: `allocate`, terciles, `stratified_draw`, `write` (manifest + `SPLIT.md`), `FIELDS`, `day`, `SUBJECT` | `scripts/2_splits/make_split_361_63_84.py` y `make_split_imbalanced.py`, importados por los otros scripts | `data/splits.py` (`allocate`, `tertile_strata`, `age_volume_strata`, `stratified_draw`, `write_split`, `MANIFEST_FIELDS`, `visit_day`, `OASIS_SUBJECT`) |
| Abrir el LMDB y leer una sesión | repetido en cada módulo | `data/lmdb_store.py` (`open_lmdb`, `shared_lmdb`, `read_payload`) |
| `normalize_volume`, `BRAIN_THRESHOLD`, medias/desv. de ImageNet | `oasis3_datamodule.py`, `roi3d.py`, `ingest.py` y `vit3d.py`; 3 copias en `scripts/1_data/` | `data/normalization.py` (sin torch: los scripts lo importan) |
| Ingesta: `build_cache`, `build_region_cache`, `crop_cubes`, `REGIONS`, `extract_size`, `cube_start`, `LR_AXIS` | `roi3d.py` | `data/cubes.py` (+ `load_cube_cache`) |
| Vistas 3D (augmentations) y entrada del probe: `ROIView3DTransform`, `ROIEval3D`, `swap_hemispheres`, `build_roi3d_transforms`, `probe_transform`, `finish_deferred_views` | `roi3d.py` | `data/views3d.py` |
| Artefactos TorchIO (`build_torchio_transform`, bias field rápido) | `augmentations.py` | `data/torchio_artifacts.py` |
| Vistas 2D (`SSLViewTransform`, `EvalTransform`, `DINOv2ViewTransform`, `DeterministicSSLViews`) | `augmentations.py` | `data/views2d.py` |
| Dataset/datamodule de cortes 2D | `oasis3_lmdb_datamodule.py`, `oasis3_datamodule.py` | `data/slices_lmdb.py`, `data/slices_nifti.py` |
| Dataset/datamodule de cubos, `load_external` | `roi3d.py` | `roi3d.py` (sólo eso) |
| `ConvNeXt3DBackbone` | `models/backbones/resnet3d.py` (junto al ResNet 3D) | `models/backbones/convnext3d.py` |
| Elección del encoder por `variant` | cadena de `if` en `build_encoder` | `models/backbones/factory.py`: una función por familia y la tabla `ENCODERS` |

Además: todo `src/`, `tests/`, `scripts/` (salvo `legacy/`), `cloud/` y `train.py` pasaron por
`ruff format` y `ruff check --fix` (orden de imports, imports sin usar); `pyproject.toml`
excluye `scripts/legacy/` y `tools/dataset_oasis3/` (código del curso). `t5_ssl.data` ya no
importa nada al cargarse (antes cargaba torch), por eso los módulos sin torch sirven en
scripts livianos. Las claves de los `state_dict` no cambiaron: los checkpoints y `encoder.pt`
viejos cargan igual.

Verificación (código original vs. nuevo, CPU, semillas fijas, cada caso repetido para
confirmar que es determinista):

| Qué | Resultado |
|---|---|
| 71 huellas: `normalize_volume` en 3 volúmenes, `crop_cubes` (= caché), `clinical_rows`, `select_rows` (manifest y aleatorio), los dos datamodules 2D, `build_cache` y `build_region_cache` en un manifest chico, vistas de los 4 métodos y de las 22 recetas (también `analysis_views`), ítems de los datamodules (`32`, `multi3`, `split_simple40` con `probe_primary_only`), ADNI externo, vistas 2D, TorchIO 3D, deformación elástica GPU y 26 backbones (pesos, claves y salida) | idénticas bit a bit |
| los 11 scripts de `scripts/2_splits/` (incluidos `split_simple40` y `split_qc`) | todos los archivos idénticos byte a byte |
| 10 `train.py --dry-run` | idénticos (sólo cambia el número de línea de un traceback esperado) |
| entrenamiento mínimo en CPU, código viejo vs. nuevo (`train.py --model byol --cpu --epochs 1`, 3 batches de 4, con los probes v1 y v2) | `metrics.csv` idéntico byte a byte; `result.json` igual salvo tiempos y la carpeta de salida (mismas métricas: CV v2 AUROC 0.869, test 0.835) |
| `pytest` (todo `tests/`) | 1136 pasan, 1 omitido |

Única diferencia de comportamiento, a propósito: `build_brats_hemi_cache.py`,
`build_hemibrain_cache.py` y `qc_hippo_cubes.py` tenían su propia copia de
`normalize_volume` que devolvía float64; ahora usan la del paquete (float32, como todo el
resto). Cambia el redondeo en el orden de 1e-7 si se regeneran esos cachés o la tabla de QC;
no afecta a ningún caché ni manifiesto usado por los resultados.

## Scripts: ruta vieja → ruta nueva

Todos estaban en `scripts/`. Se ejecutan igual que antes, desde la raíz del repo, con la
ruta nueva (`python scripts/5_reports/report_outer5.py ...`); cada script sigue
encontrando la raíz del proyecto por sí mismo.

| Antes (`scripts/...`) | Ahora | Etapa |
|---|---|---|
| `analyze_byol_fix.py` | `scripts/legacy/analyze_byol_fix.py` | diagnóstico BYOL 2026-10-01 |
| `analyze_byol_sensitivity.py` | `scripts/legacy/analyze_byol_sensitivity.py` | diagnóstico BYOL 2026-10-01 |
| `analyze_cv_vs_test.py` | `scripts/4_evaluate/analyze_cv_vs_test.py` | evaluación |
| `analyze_latent_split361.py` | `scripts/5_reports/analyze_latent_split361.py` | reportes |
| `analyze_ssl3d_encoders.py` | `scripts/legacy/analyze_ssl3d_encoders.py` | diagnóstico BYOL 2026-10-01 |
| `audit_oasis3_labels.py` | `scripts/1_data/audit_oasis3_labels.py` | datos |
| `bench_augment_cost.py` | `scripts/3_train/bench_augment_cost.py` | entrenamiento |
| `build_deploy_model.py` | `scripts/6_deploy/build_deploy_model.py` | despliegue |
| `build_report_metodologia.py` | `scripts/5_reports/build_report_metodologia.py` | reportes |
| `build_report_split361.py` | `scripts/5_reports/build_report_split361.py` | reportes |
| `build_report_ssl3d_v2.py` | `scripts/legacy/build_report_ssl3d_v2.py` | campaña 3D v2 |
| `build_roi_caches.py` | `scripts/1_data/build_roi_caches.py` | datos |
| `calibrate_spike_elastic.py` | `scripts/legacy/calibrate_spike_elastic.py` | calibración 3D |
| `cherry_pick_checkpoint.py` | `scripts/legacy/cherry_pick_checkpoint.py` | 2D |
| `compare_probe_runs.py` | `scripts/legacy/compare_probe_runs.py` | 2D |
| `compare_runs.py` | `scripts/4_evaluate/compare_runs.py` | evaluación |
| `evaluate_frozen_probe.py` | `scripts/legacy/evaluate_frozen_probe.py` | probe 2D (sus funciones compartidas → `t5_ssl.evaluation`) |
| `extend_heldout_test.py` | `scripts/legacy/extend_heldout_test.py` | piloto 2D |
| `extend_roi_caches.py` | `scripts/1_data/extend_roi_caches.py` | datos |
| `finalize_*.py` (8) | `scripts/legacy/finalize_*.py` | campañas 2D |
| `jobs_outer5.py` | `scripts/3_train/jobs_outer5.py` | entrenamiento |
| `make_split_361_63_84.py`, `make_split_deploy.py`, `make_split_imbalanced.py`, `make_split_outer.py` | `scripts/2_splits/` | splits |
| `measure_view_agreement.py` | `scripts/legacy/measure_view_agreement.py` | 2.5D |
| `plot_architectures_split361.py`, `plot_byol_diagnosis.py`, `plot_byol_gn.py`, `plot_byol_pair.py`, `plot_champions.py`, `plot_latent_split361.py`, `plot_split_balance.py`, `plot_ssl3d_runpod.py`, `plot_tsne_deploy.py` | `scripts/5_reports/` | reportes |
| `plot_experiments.py`, `plot_mri_views.py`, `plot_probe_label_loss.py` | `scripts/legacy/` | 2D |
| `predict_ad.py` | `scripts/6_deploy/predict_ad.py` | despliegue |
| `present_final.py` | `scripts/5_reports/present_final.py` | reportes |
| `probe_protocol.py` | **`src/t5_ssl/evaluation/protocol_v2.py`** (entró al paquete) | evaluación |
| `reeval_deploy.py` | `scripts/4_evaluate/reeval_deploy.py` | evaluación |
| `refit_pretext.py`, `tune_pretext.py`, `tune_ssl.py`, `report_pretext_tuning.py` | `scripts/legacy/` | tuning 2D |
| `render_md_tables.py` | `scripts/5_reports/render_md_tables.py` | reportes |
| `report_atrophy.py` | `scripts/legacy/report_atrophy.py` | **roto desde antes** (ver `scripts/legacy/README.md`) |
| `report_aug_recipes3d.py`, `report_bb50.py`, `report_byol_tuning.py`, `report_deploy.py`, `report_dino_fix.py`, `report_outer5.py`, `report_roi3d.py`, `report_split361_100.py`, `report_top3.py`, `report_v2fix.py` | `scripts/5_reports/` | reportes |
| `report_aug_screen.py`, `screen_augmentations.py`, `screen_aug_equal.py` | `scripts/legacy/` | screens de augmentations 2D |
| `run_roi3d.py`, `run_ssl3d.py`, `run_ssl3d_v2.py` | `scripts/legacy/` | primeras campañas 3D |
| `run_*.sh` (8) | `scripts/legacy/run_*.sh` | lanzadores de campañas 2D/locales |
| `select_representative_subjects.py` | `scripts/legacy/select_representative_subjects.py` | piloto 2D |
| `smoke_2p5d.py`, `smoke_oasis3.py` | `scripts/legacy/` | pruebas de humo 2D |
| `train_supervised.py` | `scripts/3_train/train_supervised.py` | entrenamiento |
| `tune_probe.py` | `scripts/4_evaluate/tune_probe.py` | evaluación |
| `verify_local.sh` | `scripts/verify_local.sh` (sin cambios) | verificación local |

## Archivos de la raíz

| Antes | Ahora |
|---|---|
| `train.py` | `train.py` (igual de uso; la evaluación salió a `t5_ssl.evaluation`) |
| `run_all.py`, `bench.py`, `preflight.py`, `setup.sh`, `bootstrap_runpod.sh` | `cloud/` (en el pod: `bash cloud/bootstrap_runpod.sh ...`, `python cloud/run_all.py ...`) |
| `Dockerfile` | igual (copia `cloud/setup.sh`, arranca `cloud/bootstrap_runpod.sh`) |
| `README.md` (contenía la historia de las campañas 2D) | `README.md` nuevo; el anterior en `docs/historia/README_campanas_2D.md` |
| `LEEME_Y_PROMPT.md`, `MAPA_DE_PORTABILIDAD.md`, `SESSION_HANDOFF.md` | `docs/historia/` |
| `docs/limpieza_2026-11-08.md`, `docs/runpod_byol_fix_2026-10-01.md` | `docs/historia/` |
| — | nuevos: `docs/PIPELINE.md`, `docs/CAMPANAS.md`, este mapa, `configs/README.md`, `scripts/README.md`, `scripts/legacy/README.md` |

Las rutas de scripts citadas en los docstrings, comentarios de configuración, informes
LaTeX (`docs/*.tex`), `artifacts/README.md` y `docs/ARCHITECTURE.md` se actualizaron a su
lugar nuevo; los números de los informes no cambian.

## Pruebas nuevas

| Archivo | Qué comprueba |
|---|---|
| `tests/evaluation/test_eval_metrics.py` | AUROC/AUPR rápidos (numpy) = sklearn, con empates; `mean3`; métricas a un umbral (v1 = v2); umbral F1; `auc_age`; rango efectivo; pseudo-tests reproducibles. |
| `tests/evaluation/test_input_qc.py` | Estadístico de intensidad (canal 0, cubo central) y rango aceptado (sólo sesiones OASIS3, con margen). |
| `tests/data/test_crop_cubes.py` | `crop_cubes`: orden de canales, espejo del cubo derecho, error si el cubo sale del volumen. |
| `tests/test_scripts_layout.py` | Carpetas de `scripts/`, ningún import entre etapas, nombres únicos, cada script listado en su README. |

## Funciones que estaban repetidas o escondidas en scripts de campaña

La evaluación que usa `train.py` vivía repartida entre scripts de campañas viejas
(`train.py` importaba `run_ssl3d_v2`, que importaba `screen_aug_equal`, `run_roi3d` y
`evaluate_frozen_probe`). Ahora está en el paquete, copiada sin cambios de lógica; los
scripts viejos importan desde ahí (no hay dos copias de nada).

| Función | Antes | Ahora |
|---|---|---|
| `embed` (train+val por sujeto) | `screen_aug_equal.py` | `t5_ssl.evaluation.embeddings.train_val_embeddings` |
| `split_embeddings` | `run_roi3d.py` | `t5_ssl.evaluation.embeddings.split_embeddings` |
| `external_embeddings` | `run_ssl3d_v2.py` | `t5_ssl.evaluation.embeddings.external_embeddings` |
| `concat_splits` | `evaluate_frozen_probe.py` | `t5_ssl.evaluation.embeddings.concat_splits` |
| `cv_probe` (CV 5×5) | `screen_aug_equal.py` | `t5_ssl.evaluation.probe_v1.cv_probe` |
| `evaluate` (probe train → val → test) | `evaluate_frozen_probe.py` | `t5_ssl.evaluation.probe_v1.evaluate` |
| `score` (cv + test + rango efectivo) | `run_ssl3d_v2.py` | `t5_ssl.evaluation.probe_v1.score` |
| todo el protocolo v2 | `probe_protocol.py` | `t5_ssl.evaluation.protocol_v2` (mismo contenido) |
| `pseudo_tests` | `analyze_cv_vs_test.py` | `t5_ssl.evaluation.protocol_v2.pseudo_tests` |
| `scores`, `mean3`, `fast_mean3` | `report_aug_screen.py` | `t5_ssl.evaluation.metrics` |
| `fast_auc`, `fast_ap` | `report_bb50.py` | `t5_ssl.evaluation.metrics` |
| `threshold_metrics`, `held_out_metrics` | `evaluate_frozen_probe.py` | `t5_ssl.evaluation.metrics` |
| `effective_rank` (valores singulares) | `run_ssl3d_v2.py` | `t5_ssl.evaluation.metrics.effective_rank` |
| `embed`, `views`, `scores`, `linear_cka`, `effective_rank` (varianza) | `analyze_ssl3d_encoders.py` | `t5_ssl.evaluation.identity` |
| `identity_scores` | `train.py` | `t5_ssl.evaluation.identity.identity_scores` |
| `evaluate` (todos los encoders de una corrida) | `train.py` | `t5_ssl.evaluation.run_scoring.evaluate_encoders` |
| `protocol_v2` | `train.py` | `t5_ssl.evaluation.run_scoring.score_protocol_v2` |
| `spatial_encoder`, `mean3_cv`, `mean3_test` | `train.py` | `t5_ssl.evaluation.run_scoring` |
| `epoch_metrics` | `run_ssl3d_v2.py` | `t5_ssl.evaluation.curves.epoch_metrics` |
| `QC_MARGIN`, `qc_intensity` | `predict_ad.py` | `t5_ssl.evaluation.input_qc` |
| `qc_range`, `cache_intensity` | `build_deploy_model.py` | `t5_ssl.evaluation.input_qc` |
| `crop` (cortar los cubos de un MRI) | `extend_roi_caches.py` | `t5_ssl.data.cubes.crop_cubes` |

Ojo con los dos `effective_rank`: el de `metrics` (el que reportan los probes, sobre los
valores singulares) y el de `identity` (sobre la varianza, el de los análisis de colapso)
dan números distintos; ambos se conservaron tal cual porque cada uno ya está en reportes.

## `src/t5_ssl/train.py` por dentro

La función `train()` tenía ~360 líneas seguidas. Ahora cada etapa es una función con
nombre, llamada en el mismo orden (así los números aleatorios se consumen igual y una
semilla reproduce la misma corrida que antes):

| Paso | Función |
|---|---|
| 1 | `make_experiment_dir` |
| 2 | `build_transforms` |
| 3 | `build_datamodule` |
| 4 | `build_backbone` (desde 2026-11-23 vive en `t5_ssl.models.backbones.factory`; `t5_ssl.train` la re-exporta) |
| 5 | `build_ssl_module` (usa `build_projector`, `build_loss`) |
| 6 | `build_callbacks` |
| 7 | `dm.setup` + `write_split_records` |
| 8 | `build_trainer` |
| 9 | `trainer.fit` + `last.ckpt` |

## Lo que se agregó después: ingesta y backbone (2026-11-22/23)

Módulos nuevos y dónde se enchufan a lo anterior. Ningún valor por defecto cambió: sin
`--backbone` ni `--roi brain2d`, una corrida es la misma de antes.

| Qué | Dónde | Se usa desde |
|---|---|---|
| Construcción del encoder (antes en `t5_ssl/train.py`) | `models/backbones/factory.py`: `build_backbone`, `build_encoder` | paso 4 de `t5_ssl.train`, `train.py --init-only`, scripts de evaluación y despliegue |
| Forma de pasar la ROI al encoder (normalización, hemisferios, remuestreo, cortes 2D) | `models/backbones/ingest.py` (`IngestBackbone`) | `model.backbone.ingest`, nombres `cnx3d_*`, `cnx2d_*`... de `recipes.BACKBONES` |
| MedicalNet (ResNet 3D con preentrenamiento médico) | `models/backbones/medicalnet.py` | `mednet*` |
| ConvNeXt con pesos ImageNet-22k (checkpoints originales renombrados a torchvision) | `models/backbones/convnext_weights.py`; `ConvNeXt3DBackbone(pretrained="in22k")` en `convnext3d.py` | `convnext_tiny_in22k`, `convnext_tiny_in22k_ft1k` |
| Cerebro completo en 3 planos (descartado) | `data/brain2d.py` (cache, planos, vistas), `models/backbones/triplane.py`, `configs/data/oasis3_brain2d.yaml`, `recipes.ROIS["brain2d"]` | `--roi brain2d --backbone tri2d_*`; `CACHE_SOURCES` de `t5_ssl.train`; `roi3d.probe_transform` |
| Otra entrada del probe sobre el mismo encoder | `evaluation/run_scoring.py`: `score_probe_input`, `score_tta` (`evaluation/tta.py`, `++eval_tta_shift`), `score_multislice` (`++eval_slice_offsets`) | `result.json` → `main.tta`, `main.multislice` |
| Evaluación del encoder cada N épocas durante el entrenamiento | `callbacks/periodic_probe.py` (`PeriodicProbe`) | `train.py --probe-every N` → `probe_epoch<NNN>.json` |
| Rotación en el plano para vistas 2D | `models/pretext_module.py`: `rotate_planes` | pretexto `rot4_h2048` con `--roi brain2d` |
| Colas e informes | `scripts/3_train/jobs_ingest.py`, `scripts/5_reports/report_ingest.py`, `report_brain2d.py`, `scripts/4_evaluate/reeval_brain2d.py`, `scripts/1_data/build_brain2d_cache.py` | `campaign_ssl3d_runpod/ingest/`, `brain2d/` |

Pruebas: `tests/models/test_ingest.py`, `tests/models/test_convnext_weights.py`,
`tests/callbacks/test_periodic_probe.py`, `tests/data/test_brain2d.py`, `tests/evaluation/test_tta.py`.

## Lo que se agregó después: ¿el SSL aporta? (2026-11-24/25)

Tampoco cambia ningún valor por defecto: `make_split_deploy.py` sin `--test-ad` reproduce
`split_deploy` byte a byte, y un manifiesto sin filas de otros estudios se lee igual que antes.

| Qué | Dónde | Se usa desde |
|---|---|---|
| Cerebro completo como par de cubos (un hemisferio por canal; peor que el hipocampo) | `scripts/1_data/build_hemibrain_cache.py`, `recipes.ROIS["hemibrain48"]` | `--roi hemibrain48` |
| Scans de ADNI, BRAINLAT y LIFESPAN como datos SSL sin etiqueta | `data/clinical.py`: `SINGLE_SESSION_STUDIES`, `clinical_rows`; `scripts/2_splits/make_split_extra_ssl.py` | `campaign_ssl3d_runpod/split_extra_ssl/fold<k>/` |
| BraTS 2020 cerebro entero, 4 secuencias × 2 hemisferios = 8 canales (campaña SSL de gliomas) | `scripts/1_data/build_brats_hemi_cache.py`, `recipes.ROIS["brats_hemi48"]`, `SINGLE_SESSION_STUDIES` (`BRATS`), `scripts/2_splits/make_split_brats.py`; evaluación `campaign_ssl3d_runpod/brats_ssl/eval_brats.py` | `--roi brats_hemi48`, `campaign_ssl3d_runpod/brats_ssl/` |
| El split simple con un test más grande (misma prevalencia y diseño) | `scripts/2_splits/make_split_deploy.py --test-ad N` (41 por defecto = `split_deploy`) | `split_test40` (`--test-ad 81`, test 351) |
| Figuras explicativas y de las corridas de 200 épocas | `scripts/5_reports/plot_cube_inflation.py`, `plot_cube_faces.py`, `plot_epochs200.py`, `plot_tsne_methods.py` | `campaign_ssl3d_runpod/figures/` |
| Prueba final: los 4 métodos a 200 épocas en tres splits (simple, test 40 %, 5 tests unidos) | `scripts/5_reports/report_epochs200_splits.py` | `campaign_ssl3d_runpod/epochs200/final/` |
| Comparación gruesa con el informe EL7006 (2025): F1-macro en barras, t-SNE y curvas de entrenamiento a 200 épocas junto a sus figuras | `scripts/5_reports/plot_el7006_compare.py --pdf <informe>` | `campaign_ssl3d_runpod/epochs200/final/el7006/` |

## Reorganización de los reportes (2026-11-25)

`scripts/5_reports/plot_ssl3d_runpod.py` dibujaba las figuras de una campaña de octubre y a
la vez era la biblioteca de estilo de 13 scripts. El estilo (paleta, ejes, `bar`, `load_dir`,
`metric`, `series`) pasó al paquete: **`t5_ssl.reporting`** (prueba: `tests/test_reporting.py`).
Los 18 reportes de las campañas de octubre (protocolo v1) pasaron a `scripts/legacy/`; sólo
se importan entre sí, y `legacy/plot_ssl3d_runpod.py` reexporta el estilo, así que corren
igual que antes. En `scripts/5_reports/` quedaron 16 scripts, todos del protocolo v2.

| Ruta vieja | Ruta nueva |
|---|---|
| estilo de `5_reports/plot_ssl3d_runpod.py` | `src/t5_ssl/reporting.py` |
| `5_reports/plot_ssl3d_runpod.py`, `report_aug_recipes3d.py`, `report_roi3d.py`, `plot_champions.py` | `scripts/legacy/` |
| `5_reports/plot_byol_diagnosis.py`, `plot_byol_gn.py`, `plot_byol_pair.py`, `report_byol_tuning.py` | `scripts/legacy/` |
| `5_reports/build_report_split361.py`, `build_report_metodologia.py`, `plot_architectures_split361.py`, `plot_split_balance.py`, `analyze_latent_split361.py`, `plot_latent_split361.py`, `report_split361_100.py` | `scripts/legacy/` |
| `5_reports/report_bb50.py`, `report_deploy.py`, `plot_tsne_deploy.py` | `scripts/legacy/` |

## Cómo se verificó

Antes de mover nada se guardaron las salidas del código original y después se
compararon con las del código nuevo, en CPU y con semillas fijas (cada caso se
repitió para confirmar que es determinista). En las comparaciones se ignoran los tiempos
de ejecución y la carpeta de salida:

| Qué | Resultado |
|---|---|
| 14 `train.py --dry-run` (los cuatro métodos, variantes, recetas, ROI, backbones, `--init-only`) | configuración idéntica, byte a byte |
| 6 entrenamientos mínimos 3D (VICReg, BYOL ×2 —una con multi3—, DINOv2 ×2, pretexto) | `metrics.csv`, splits y `result.json` idénticos |
| 3 entrenamientos 2D por Hydra (`python -m t5_ssl.train`) | los 18 archivos de salida idénticos |
| baseline supervisado (`train_supervised.py`, 2 folds) | `result.json` idéntico |
| 44 comandos de reportes, splits y despliegue | mismas salidas, figuras PNG byte a byte; sólo cambian las rutas de scripts que citan |
| una corrida completa de BYOL con todas las evaluaciones (`--identity --spatial-probe --external adni --save-embeddings --export-encoder --collapse-every 1`) | probes v1 y v2, probe espacial, ADNI, curvas, colapso, embeddings y pesos idénticos |

Única diferencia: las métricas de identidad (`--identity`) en el 7.º dígito significativo
(p. ej. `between_over_within` 2.5272996 → 2.5273005). Los embeddings de los que salen
son idénticos bit a bit; lo que cambia es el redondeo float32 de las operaciones
posteriores (normalización, producto de matrices, SVD), que depende del momento en que se
importa el módulo: el código original, con sólo adelantar ese import, da exactamente los
números nuevos. No hay cambio de lógica.
