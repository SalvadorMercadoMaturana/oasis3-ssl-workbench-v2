# Ficha del modelo: AD vs HC desde MRI (BYOL · ConvNeXt-T · cabezas BN)

Selección (fijada antes de ver el test): ensamble de las semillas con mayor **compuesto = (AUROC + AUPR + F1-macro) / 3** en la CV representativa: los probes de cada fold (entrenados con AD/HC emparejados por edad, 50/50) puntúan fuera de fold a esos sujetos y a los AD/HC de train que solo vio el SSL; 702 sujetos con la prevalencia (23 % AD) y las edades reales de OASIS3, como el test. F1-macro con umbral elegido fuera de fold. Compuesto (AUROC / AUPR / F1-macro):

- BYOL · ConvNeXt-T · cabezas BN: **0.732** (0.855 / 0.605 / 0.736; 3 semillas)
- BYOL · ResNet-18: **0.727** (0.847 / 0.594 / 0.740; 3 semillas)
- VICReg · ConvNeXt-T: **0.722** (0.842 / 0.600 / 0.725; 3 semillas)
- BYOL · ConvNeXt-T · cabezas GN (v1, colapsado): **0.720** (0.849 / 0.588 / 0.724; 3 semillas)
- Sin SSL · ConvNeXt-T: **0.711** (0.828 / 0.565 / 0.740; 1 semillas)
- Sin SSL · ResNet-18: **0.697** (0.830 / 0.549 / 0.712; 1 semillas)
- DINOv2 · ViT-S (3 regiones): **0.692** (0.817 / 0.533 / 0.725; 3 semillas)
- Sin SSL · ViT-S (3 regiones): **0.576** (0.708 / 0.396 / 0.624; 1 semillas)

Elegido: **BYOL · ConvNeXt-T · cabezas BN**

Probe: estandarización + regresión logística balanceada por semilla (C por log-loss en CV interna), ajustada con todos los sujetos con etiqueta de train+val (emparejados por edad, 50/50); salida = media de las semillas. Umbrales elegidos en la CV representativa fuera de fold: F1-macro máximo 0.560 (decisión por defecto), Youden 0.433, sensibilidad ≥ 0.80 0.442.

La fila de la CV representativa usa los umbrales elegidos en esos mismos datos (F1 optimista); con el umbral elegido fuera de fold, como en la selección: AUROC 0.855, AUPR 0.605, F1-macro 0.736.

| Conjunto | Sujetos | AUROC [IC 95 %] | AUPR [IC 95 %] | F1-macro | Umbral F1: sens / espec / PPV / NPV | Sens ≥ 0.80: sens / espec / PPV |
|---|---|---|---|---|---|---|
| CV representativa fuera de fold (prevalencia y edades reales) | 702 (162 AD) | 0.859 [0.829, 0.887] | 0.614 [0.549, 0.695] (azar 0.23) | 0.756 | 0.63 / 0.89 / 0.62 / 0.89 | 0.80 / 0.76 / 0.50 |
| Solo edad, CV representativa | 702 (162 AD) | 0.752 [0.710, 0.790] | 0.444 [0.390, 0.515] (azar 0.23) | — | — | — |
| CV emparejada por edad (50/50) | 294 (147 AD) | 0.725 [0.667, 0.780] | 0.683 [0.621, 0.759] (azar 0.50) | 0.665 | 0.61 / 0.73 / 0.69 / 0.65 | 0.78 / 0.54 / 0.63 |
| Test OASIS3 representativo | 178 (41 AD) | 0.861 [0.807, 0.911] | 0.622 [0.509, 0.769] (azar 0.23) | 0.688 | 0.49 / 0.88 / 0.54 / 0.85 | 0.78 / 0.78 / 0.52 |
| Test OASIS3 emparejado por edad | 108 (41 AD) | 0.764 [0.675, 0.843] | 0.651 [0.538, 0.791] (azar 0.38) | 0.635 | 0.49 / 0.78 / 0.57 / 0.71 | 0.78 / 0.63 / 0.56 |
| Solo edad, test OASIS3 | 178 (41 AD) | 0.758 [0.676, 0.831] | 0.410 [0.332, 0.543] (azar 0.23) | — | — | — |
| Solo edad, test emparejado | 108 (41 AD) | 0.574 [0.462, 0.685] | 0.438 [0.365, 0.570] (azar 0.38) | — | — | — |

Tasa de alertas fuera de distribución (Mahalanobis > p99 de entrenamiento): oasis3_test 4.5%

## Uso y límites

- Entrada: una MRI T1 en la grilla MNI de 2 mm del dataset (mismo preprocesamiento que mni-dataset.lmdb); `scripts/predict_ad.py` recorta los cubos (hipocampo, o 3 regiones) en posiciones fijas y devuelve P(AD), la decisión en el umbral elegido y una alerta fuera de distribución.
- QC de entrada obligatorio: una MRI fuera del rango de intensidad de OASIS3 se rechaza (`qc_rechazada`) y no se puntúa; hay que revisar su preprocesamiento.
- Centro nuevo: no validado con este modelo (ADNI no se evaluó en v2; ver deploy/ad_mri_v1 para el efecto del QC y la calibración por sitio).
- Entrenado solo con OASIS3 (AD y HC 'puros'); no distingue AD de otras demencias (LBD, FTD, vascular), que nunca vio con etiqueta.
- Las probabilidades suponen prevalencia 50/50 (probe balanceado); el umbral F1 está elegido para la prevalencia de OASIS3 (23 % AD); el PPV real depende de la prevalencia del lugar donde se use (ver tabla).
- Validación retrospectiva en dos cohortes de investigación; no es un dispositivo médico validado ni reemplaza el diagnóstico clínico.
